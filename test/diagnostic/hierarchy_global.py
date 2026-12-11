"""Offline whole-floor proposal scans with exact selection and guarded ownership changes."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from itertools import combinations
import time

import numpy as np
import torch
from torch.distributions import Normal

from hierarchy_generator import (
    GeneratedTransition,
    GeneratorEpisode,
    HierarchyGenerator,
    placement_observation,
)
from placer.learning.hierarchy_data import Candidate, mean_pool, partition_keys, sample_field
from hierarchy_rl import api_candidate_legal
from placer.learning.hierarchy_transformer import AttentionBucket, GraphAttentionBlock
from utils import constants as const


def complete_net_weights(graph, group, count):
    """Routing context includes every fanout; structural hierarchy edges stay unchanged."""
    weights = np.zeros((count, count), dtype=np.float32)
    cache = graph.wl_cache
    for net, start in enumerate(cache["net_starts"]):
        length = int(cache["net_lengths"][net])
        endpoints = {
            graph.module_to_placement[int(ref)]
            for ref in cache["ref_idx"][int(start) : int(start) + length]
            if int(ref) in graph.module_to_placement
        }
        owners = np.unique(group[list(endpoints)]) if endpoints else np.array([], dtype=int)
        weight = float(cache["net_weights"][net])
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("invalid complete-net routing weight")
        if len(owners) > 1:
            weights[np.ix_(owners, owners)] += weight / (len(owners) - 1)
    np.fill_diagonal(weights, 0)
    return weights


@dataclass
class GlobalObservation:
    local: object
    weights: torch.Tensor
    cross_units: torch.Tensor
    cross_partners: torch.Tensor
    cross_bounds: torch.Tensor
    cross_spatial: torch.Tensor


@dataclass
class Proposal:
    candidate: Candidate
    assignments: dict
    destination_regions: dict


class GlobalGenerator(HierarchyGenerator):
    def __init__(self, checkpoint):
        state = checkpoint["policy"]
        encoder = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
        super().__init__(encoder, state["stop_logit"])
        if checkpoint.get("schema") == 4:
            self.load_state_dict(state, strict=True)
        elif checkpoint.get("schema") != 5:
            raise ValueError("a schema-4 generator or schema-5 global generator is required")
        self.global_block = GraphAttentionBlock(const.HIER_GNN_WIDTH, const.HIER_TRANSFORMER_HEADS)
        self.cross_head = deepcopy(self.coordinate_head)
        # Preserve the parent until training supplies evidence for global coordination.
        torch.nn.init.zeros_(self.global_block.output.weight)
        torch.nn.init.zeros_(self.global_block.output.bias)
        torch.nn.init.zeros_(self.global_block.feedforward[-1].weight)
        torch.nn.init.zeros_(self.global_block.feedforward[-1].bias)
        torch.nn.init.zeros_(self.cross_head[-1].weight)
        torch.nn.init.zeros_(self.cross_head[-1].bias)
        if checkpoint.get("schema") == 5:
            self.load_state_dict(state, strict=True)
        if not all(torch.isfinite(v).all() for v in self.state_dict().values()):
            raise ValueError("nonfinite global-generator weights")

    def bind(self, batch):
        if self.template is not None and (
            self.template.num_groups != batch.num_groups
            or any(
                not torch.equal(getattr(self.template, key).cpu(), getattr(batch, key).cpu())
                for key in ("group", "edge_index", "edge_weight")
            )
        ):
            self.clear_layout()
        return super().bind(batch)

    def forward(self, observation):
        obs = observation.local
        batch = self.bind(obs.batch)
        h = self.model.encode(batch)
        count = batch.num_groups
        if count * count > const.HIER_TRANSFORMER_PAIR_LIMIT:
            raise ValueError("global hierarchy attention exceeds the pair quota")
        groups = mean_pool(h, batch.group, count)
        xy = mean_pool(batch.x[:, :2], batch.group, count)
        weights = observation.weights.to(h.device)
        hops = (weights > 0).long() * 2
        hops.fill_diagonal_(1)
        bucket = AttentionBucket(
            torch.arange(count, device=h.device)[None],
            torch.ones((1, count), dtype=torch.bool, device=h.device),
            hops[None],
            weights[None],
        )
        delta = xy[None, :, :] - xy[:, None, :]
        relations = torch.cat([delta, delta.abs(), weights.log1p()[..., None]], dim=-1)
        coordinated = self.global_block(groups[None], relations[None], bucket)[0]
        h = h + (coordinated - groups)[batch.group]
        _, coordinates, value = self.decode(obs, h)
        unit_group = obs.unit_group.to(h.device)
        unit_h = mean_pool(
            h[obs.members.to(h.device)], obs.member_unit.to(h.device), len(obs.units)
        )
        source = observation.cross_units.to(h.device)
        partner = observation.cross_partners.to(h.device)
        cross = self.cross_head(
            torch.cat(
                [
                    unit_h[source],
                    coordinated[unit_group[source]],
                    coordinated[unit_group[partner]],
                    observation.cross_bounds.to(h.device, dtype=h.dtype),
                    observation.cross_spatial.to(h.device),
                    obs.context.to(h.device).expand(len(source), -1),
                ],
                dim=1,
            )
        )
        means = torch.cat([coordinates.loc, cross])
        return Normal(means, self.log_std.clamp(-5.0, 0.0).exp().expand_as(means)), value

    def action_statistics(self, observation, action, raw, prediction=None):
        coordinates, value = self(observation) if prediction is None else prediction
        raw = raw.to(value.device)
        if raw.shape != coordinates.loc.shape or not torch.isfinite(raw).all():
            raise ValueError("a complete finite joint latent action is required")
        obs = observation.local
        bounds = torch.cat([obs.bounds, observation.cross_bounds]).to(value.device)
        axes = bounds[:, 2:] > bounds[:, :2]
        # Selection/repair are deterministic consequences of the entire sampled action.
        logp = coordinates.log_prob(raw)[axes].sum()
        entropy = coordinates.entropy()[axes].mean() if axes.any() else value * 0
        return logp, entropy, value


class GlobalEpisode(GeneratorEpisode):
    def __init__(self, inputs, name, *, cross=True):
        if const.HIER_RL_GLOBAL_DESTINATIONS < 1 or not 0 < const.HIER_RL_GLOBAL_TRANSFER_GAIN < 1:
            raise ValueError(
                "positive destination allowance and a relative gain in (0, 1) are required"
            )
        super().__init__(inputs, name)
        from replay_cluster_tiles import contract_for

        self.cross = cross
        self.original_hierarchy = deepcopy(self.data["hierarchy"])
        self.original_regions = self.regions.copy()
        original = dict(self.data, hierarchy=deepcopy(self.original_hierarchy))
        self.original_allowed = contract_for(original, self.benchmark)

    def refresh_partition(self):
        from placer.local_search.cluster_tile_rearrange import _leaf_units
        from replay_cluster_tiles import contract_for

        self.units = _leaf_units(self.data["hierarchy"], ~self.fixed, self.n, min_units=1)
        self.unit_for = {
            int(index): set(map(int, unit))
            for units in self.units.values()
            for unit in units
            for index in unit
        }
        self.groups = partition_keys(self.data["hierarchy"], len(self.initial), self.n)
        self.allowed = contract_for(self.data, self.benchmark)

    def reset(self):
        self.data["hierarchy"] = deepcopy(self.original_hierarchy)
        self.regions = self.original_regions.copy()
        self.refresh_partition()
        super().reset()
        self.best_hierarchy = deepcopy(self.data["hierarchy"])
        self.best_regions = self.regions.copy()
        self.transfers = []
        self.counts.update(
            scan_proposals=0,
            scan_legal=0,
            transfer_proposals=0,
            transfer_legal=0,
            transfer_threshold_rejects=0,
            transfer_accepts=0,
            scan_accepts=0,
            commit_scores=0,
        )
        self._weight_group = None

    def transferable(self, index, destination):
        h = self.data["hierarchy"]
        graph = h.location_graph
        node = graph.macros[int(index)]
        if (
            h.cluster_source == "hierarchy_path_tags"
            or self.fixed[index]
            or index not in self.unit_for
        ):
            return False
        if len(self.unit_for[index]) != 1 or node.cluster_id < 0 or destination == node.cluster_id:
            return False
        protected = {
            int(i) + self.n
            for rows in (h.soft_bundles, h.active_soft_bundles)
            for bundle in rows
            if bundle.source == "path"
            for i in bundle.members
        }
        if index in protected or destination not in graph.clusters:
            return False
        dest = graph.clusters[destination].hard_members
        return bool(dest) and all(
            graph.macros[int(i)].subcluster_id == node.subcluster_id
            and graph.macros[int(i)].parent_id == node.parent_id
            for i in dest
        )

    def observe(self, rng):
        from placer.local_search.cluster_tile_rearrange import _tail_view
        from placer.scoring.incremental import IncrementalScorer

        if self.done:
            raise ValueError("the placement episode has finished")
        synchronized = self.score(self.positions, "synchronization_scores")
        if abs(synchronized - self.current_score) > 1e-9:
            raise ValueError("global scoring state changed unexpectedly")
        field = _tail_view(IncrementalScorer(self.plc, self.benchmark, self.positions))["field"]
        self.counts["field_rebuilds"] += 1
        local_rng, cross_rng = [np.random.default_rng(int(rng.integers(2**32))) for _ in range(2)]
        local = placement_observation(self, field, local_rng)
        group = local.batch.group.numpy()
        if self._weight_group is None or not np.array_equal(self._weight_group, group):
            self._weights = complete_net_weights(
                self.data["hierarchy"].location_graph, group, local.batch.num_groups
            )
            self._weight_group = group.copy()
        source, partner, bounds, spatial = [], [], [], []
        canvas = np.array([self.benchmark.canvas_width, self.benchmark.canvas_height])
        sizes = self.benchmark.macro_sizes.numpy()
        by_group = {
            int(g): np.flatnonzero(local.unit_group.numpy() == g)
            for g in torch.unique(local.unit_group)
        }
        if self.cross:
            for gid, unit_ids in sorted(by_group.items()):
                eligible = []
                for uid in unit_ids:
                    unit = local.units[int(uid)].numpy()
                    if len(unit) != 1:
                        continue
                    index = int(unit[0])
                    destinations = []
                    for other, other_ids in sorted(by_group.items()):
                        if other == gid or self._weights[gid, other] <= 0:
                            continue
                        partners = [
                            int(p)
                            for p in other_ids
                            if len(local.units[int(p)]) == 1
                            and self.transferable(
                                index, self.groups[int(local.units[int(p)][0])][0]
                            )
                        ]
                        if partners:
                            destinations.append((other, partners))
                    if destinations:
                        eligible.append((int(uid), destinations))
                if not eligible:
                    continue
                uid, destinations = eligible[int(cross_rng.integers(len(eligible)))]
                destinations.sort(key=lambda row: (-self._weights[gid, row[0]], row[0]))
                chosen = destinations[:1]
                if len(destinations) > 1:
                    extra = min(len(destinations) - 1, const.HIER_RL_GLOBAL_DESTINATIONS - 1)
                    chosen += [
                        destinations[int(i) + 1]
                        for i in sorted(
                            cross_rng.choice(len(destinations) - 1, extra, replace=False)
                        )
                    ]
                for other, partner_ids in chosen:
                    pid = int(cross_rng.choice(partner_ids))
                    index = int(local.units[uid][0])
                    members = np.flatnonzero(group == other)
                    lo = np.maximum(self.regions[members, :2].min(0), sizes[index] / 2)
                    hi = np.minimum(self.regions[members, 2:].max(0), canvas - sizes[index] / 2)
                    if not np.all(hi > lo):
                        continue
                    source.append(uid)
                    partner.append(pid)
                    bounds.append(np.concatenate([lo, hi]) / np.tile(canvas, 2))
                    axis = np.linspace(0, 1, const.HIER_RL_GEN_GRID)
                    xx, yy = np.meshgrid(axis, axis)
                    xy = lo + np.column_stack([xx.ravel(), yy.ravel()]) * (hi - lo)
                    spatial.append(np.log1p(np.maximum(sample_field(field, xy, canvas), 0)))
        self.latest = GlobalObservation(
            local,
            torch.from_numpy(self._weights.copy()),
            torch.tensor(source, dtype=torch.long),
            torch.tensor(partner, dtype=torch.long),
            torch.tensor(np.asarray(bounds).reshape(-1, 4), dtype=torch.float64),
            torch.tensor(
                np.asarray(spatial).reshape(-1, const.HIER_RL_GEN_GRID**2), dtype=torch.float32
            ),
        )
        self.counts["decoded_groups"] += len(by_group)
        self.counts["decoded_units"] += len(local.units)
        return self.latest

    def proposals(self, observation, raw):
        obs = observation.local
        raw = raw.numpy()
        for group in sorted(set(obs.unit_group.tolist())):
            selected = np.flatnonzero(obs.unit_group.numpy() == group)
            for scale in const.HIER_RL_GEN_REPAIR:
                candidate = self.generated_candidate(obs, group, raw[selected], scale)
                self.counts["repair_trials"] += 1
                if self.is_legal(candidate):
                    self.counts["repaired"] += scale != 1
                    yield Proposal(candidate, {}, {})
                    break
            for left, right in combinations(selected, 2):
                units = [obs.units[int(left)].numpy(), obs.units[int(right)].numpy()]
                centers = [self.positions[u].mean(0) for u in units]
                indices = np.concatenate(units)
                targets = np.vstack(
                    [
                        self.positions[units[0]] + centers[1] - centers[0],
                        self.positions[units[1]] + centers[0] - centers[1],
                    ]
                )
                yield Proposal(
                    Candidate(indices, targets.astype(np.float32).astype(float), "swap_local", 0),
                    {},
                    {},
                )
        canvas = np.array([self.benchmark.canvas_width, self.benchmark.canvas_height])
        for i, (uid, pid) in enumerate(zip(observation.cross_units, observation.cross_partners)):
            index = int(obs.units[int(uid)][0])
            other = int(obs.units[int(pid)][0])
            destination = self.groups[other][0]
            bound = observation.cross_bounds[i].numpy() * np.tile(canvas, 2)
            target = bound[:2] + (np.tanh(raw[len(obs.units) + i]) + 1) * 0.5 * (
                bound[2:] - bound[:2]
            )
            yield Proposal(
                Candidate(
                    np.array([index]),
                    target[None].astype(np.float32).astype(float),
                    "relocation_external",
                    0,
                ),
                {},
                {},
            )
            yield Proposal(
                Candidate(
                    np.array([index, other]),
                    self.positions[[other, index]].astype(np.float32).astype(float),
                    "swap_external",
                    0,
                ),
                {},
                {},
            )
            yield Proposal(
                Candidate(
                    np.array([index]),
                    target[None].astype(np.float32).astype(float),
                    "relocation_transfer",
                    0,
                ),
                {index: destination},
                {index: bound},
            )
            if self.transferable(other, self.groups[index][0]):
                yield Proposal(
                    Candidate(
                        np.array([index, other]),
                        self.positions[[other, index]].astype(np.float32).astype(float),
                        "swap_transfer",
                        0,
                    ),
                    {index: destination, other: self.groups[index][0]},
                    {index: bound, other: self.regions[index].copy()},
                )

    def proposal_legal(self, proposal):
        from placer.local_search.adjacent_cluster_transfer import (
            _restore_hierarchy,
            _snapshot_hierarchy,
            _transfer_ownership,
        )

        c = proposal.candidate
        if not proposal.assignments:
            if not super().is_legal(c, within_group=False):
                return False
            by_index = {int(i): target for i, target in zip(c.indices, c.targets)}
            for unit in {tuple(sorted(self.unit_for[int(i)])) for i in c.indices}:
                targets = np.array([by_index[i] for i in unit])
                delta = targets - self.positions[list(unit)]
                tolerance = 2 * np.spacing(np.abs(targets).astype(np.float32)).astype(float)
                if np.any(np.abs(delta - delta[0]) > tolerance + tolerance[0]):
                    return False
            return True
        indices = c.indices
        if (
            not len(indices)
            or len(np.unique(indices)) != len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or c.targets.shape != (len(indices), 2)
            or not np.isfinite(c.targets).all()
            or np.any(indices < 0)
            or np.any(indices >= len(self.positions))
            or set(map(int, indices)) != set(proposal.assignments)
            or not np.array_equal(c.targets, c.targets.astype(np.float32).astype(float))
        ):
            return False
        if any(
            not self.transferable(int(i), int(dest)) for i, dest in proposal.assignments.items()
        ):
            return False
        if any(
            not np.all(
                (target >= proposal.destination_regions[int(i)][:2])
                & (target <= proposal.destination_regions[int(i)][2:])
            )
            for i, target in zip(indices, c.targets)
        ):
            return False
        trial = self.positions.copy()
        trial[indices] = c.targets
        if not api_candidate_legal(trial, self.benchmark, indices[indices < self.n]):
            return False
        if not np.array_equal(trial[self.fixed], self.initial[self.fixed]):
            return False
        h = self.data["hierarchy"]
        remaining = {cid: len(members) for cid, members in h.clusters.items()}
        for i, dest in proposal.assignments.items():
            if i < self.n:
                remaining[int(h.labels[i])] -= 1
                remaining[int(dest)] += 1
        if any(count < 1 for count in remaining.values()):
            return False
        snapshot = _snapshot_hierarchy(h)
        graph = h.location_graph
        revision, analysis = graph.revision, graph.analysis_revision
        try:
            _transfer_ownership(h, proposal.assignments, self.n)
            return self.allowed(trial[: self.n], trial[self.n :])
        finally:
            _restore_hierarchy(
                h,
                snapshot,
                self.positions[: self.n],
                self.positions[self.n :],
                proposal.assignments,
            )
            graph.revision, graph.analysis_revision = revision, analysis

    def scan_step(self, observation, raw):
        from placer.local_search.adjacent_cluster_transfer import _transfer_ownership

        if self.done or observation is not self.latest or observation.local.version != self.version:
            raise ValueError("stale or finished global observation")
        if (
            raw.shape != (len(observation.local.units) + len(observation.cross_units), 2)
            or not torch.isfinite(raw).all()
        ):
            raise ValueError("invalid joint placement action")
        before = self.current_score
        details = dict(
            before=before,
            indices=[],
            targets=[],
            proposals=[],
            state_sha256=hashlib.sha256(self.positions.astype(np.float32).tobytes()).hexdigest(),
        )
        best, seen = None, set()
        for proposal in self.proposals(observation, raw):
            c = proposal.candidate
            self.counts["scan_proposals"] += 1
            self.counts["transfer_proposals"] += bool(proposal.assignments)
            key = (
                tuple(map(int, c.indices)),
                c.targets.tobytes(),
                tuple(sorted(proposal.assignments.items())),
            )
            if key in seen or np.array_equal(self.positions[c.indices], c.targets):
                continue
            seen.add(key)
            if not self.proposal_legal(proposal):
                continue
            self.counts["scan_legal"] += 1
            self.counts["transfer_legal"] += bool(proposal.assignments)
            trial = self.positions.copy()
            trial[c.indices] = c.targets
            score = self.score(trial, "candidate_scores")
            gain = before - score
            admitted = gain > const.HIER_RL_TRIAL_MIN_GAIN and (
                not proposal.assignments or gain >= const.HIER_RL_GLOBAL_TRANSFER_GAIN * before
            )
            self.counts["transfer_threshold_rejects"] += bool(proposal.assignments) and not admitted
            details["proposals"].append(
                dict(
                    kind=c.kind,
                    indices=c.indices.tolist(),
                    score=score,
                    admitted=admitted,
                    assignments=proposal.assignments,
                )
            )
            if admitted and (best is None or score < best[0] - 1e-12):
                best = (score, proposal, trial, len(details["proposals"]) - 1)
        action = -1
        if best is None:
            self.done = True
        else:
            score, proposal, trial, action = best
            checked = self.score(trial, "commit_scores")
            if abs(checked - score) > 1e-9:
                raise ValueError("fresh global winner score changed")
            if proposal.assignments:
                _transfer_ownership(self.data["hierarchy"], proposal.assignments, self.n)
                for i, region in proposal.destination_regions.items():
                    self.regions[int(i)] = region
                self.refresh_partition()
                self._weight_group = None
                self.counts["transfer_accepts"] += 1
                self.transfers.append(
                    dict(before=before, after=score, assignments=proposal.assignments)
                )
            self.positions = self.best = trial.copy()
            self.current_score = self.best_score = score
            self.best_hierarchy = deepcopy(self.data["hierarchy"])
            self.best_regions = self.regions.copy()
            self.counts["scan_accepts"] += 1
            details.update(
                indices=proposal.candidate.indices.tolist(),
                targets=proposal.candidate.targets.tolist(),
                kind=proposal.candidate.kind,
                assignments=proposal.assignments,
            )
        self.data["hierarchy"].location_graph.synchronize(
            self.positions[: self.n], self.positions[self.n :]
        )
        self.version += 1
        details.update(after=self.current_score, best=self.best_score, stopped=self.done)
        return (
            const.HIER_RL_REWARD_SCALE * (before - self.current_score),
            self.done,
            details,
            action,
        )

    def finish(self):
        self.data["hierarchy"] = deepcopy(self.best_hierarchy)
        self.data["hierarchy"].location_graph.synchronize(self.best[: self.n], self.best[self.n :])
        self.regions = self.best_regions.copy()
        self.refresh_partition()
        return super().finish()


def global_rollout(env, policy, rng, *, explore):
    started = time.perf_counter()
    env.reset()
    policy.clear_layout()
    policy.eval()
    history, phases = [], dict(observe_s=0.0, inference_s=0.0, repair_and_score_s=0.0)
    device = policy.stop_logit.device
    try:
        for _ in range(const.HIER_RL_STEPS):
            tick = time.perf_counter()
            observation = env.observe(rng)
            phases["observe_s"] += time.perf_counter() - tick
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tick = time.perf_counter()
            with torch.no_grad():
                prediction = policy(observation)
                coordinates, value = prediction
                means, std = coordinates.loc.cpu().numpy(), coordinates.scale.cpu().numpy()
                raw = torch.from_numpy(
                    (rng.normal(means, std) if explore else means).astype(np.float32)
                )
                logp, _, value = policy.action_statistics(observation, -1, raw, prediction)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            phases["inference_s"] += time.perf_counter() - tick
            tick = time.perf_counter()
            reward, done, details, action = env.scan_step(observation, raw)
            phases["repair_and_score_s"] += time.perf_counter() - tick
            history.append(
                GeneratedTransition(
                    observation, action, raw, reward, float(logp), float(value), details
                )
            )
            if details.get("assignments"):
                policy.clear_layout()
            if done:
                break
    finally:
        env.finish()
    if (
        abs(
            sum(t.reward for t in history)
            - const.HIER_RL_REWARD_SCALE * (env.initial_score - env.best_score)
        )
        > 1e-7
    ):
        raise ValueError("global rewards disagree with retained gain")
    phases["total_s"] = time.perf_counter() - started
    return history, phases
