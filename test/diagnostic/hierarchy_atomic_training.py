"""Exact counterfactual regression and mode-conditioned positive action imitation."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
import torch
from torch.nn import functional as F

from hierarchy_atomic import AtomicObservation, AtomicTransition, Queries, query_boxes
from hierarchy_generator import GeneratorObservation
from placer.learning.hierarchy_data import HierarchyBatch, pack, propose
from run_hierarchy_gnn import gain_ranking_loss
from utils import constants as const


def restore_transition(row):
    row = dict(row)
    obs = dict(row["observation"])
    local = dict(obs["local"])
    local["batch"] = HierarchyBatch(**local["batch"])
    obs["local"] = GeneratorObservation(**local)
    row["observation"] = AtomicObservation(**obs)
    row["queries"] = Queries(**row["queries"])
    return AtomicTransition(**row)


def mode_for(points, boxes):
    grid = const.HIER_RL_GEN_GRID
    span = boxes[:, 2:] - boxes[:, :2]
    relative = torch.where(span > 0, (points - boxes[:, :2]) / span.clamp_min(1e-12), 0.5)
    cell = (relative * grid).long().clamp(0, grid - 1)
    return cell[:, 0] + grid * cell[:, 1]


def legacy_feedback(env, labels):
    """Recover original float32 proposals instead of denormalizing rounded label tensors."""
    from hierarchy_rl import api_candidate_legal
    from placer.local_search.cluster_tile_rearrange import _tail_view
    from placer.scoring.incremental import IncrementalScorer

    env.reset()
    field = _tail_view(IncrementalScorer(env.plc, env.benchmark, env.positions))["field"]
    obs = env.observe()
    catalog, regions = propose(
        env.data["hierarchy"], env.benchmark, env.positions, env.regions, field, env.units
    )
    batch = pack(env.data["hierarchy"], env.benchmark, env.positions, regions, field, catalog)
    old = labels["batch"]
    for key in ("move_index", "move_candidate", "candidate_group"):
        torch.testing.assert_close(getattr(batch, key), old[key], rtol=0, atol=0)
    torch.testing.assert_close(
        batch.candidate_attr[:, :2], old["candidate_attr"][:, :2], rtol=0, atol=0
    )
    changed = torch.zeros(len(catalog), dtype=torch.bool)
    changed_rows = torch.any(batch.move_attr[:, :4] != old["move_attr"][:, :4], dim=1)
    changed[batch.move_candidate[changed_rows]] = True
    if abs(env.initial_score - float(labels["baseline"])) > 1e-9:
        raise ValueError("legacy feedback baseline changed")
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    lookup = {int(m): uid for uid, unit in enumerate(obs.local.units) for m in unit}
    index, point, gains, legal = [], [], [], []
    for i, candidate in enumerate(catalog):
        uids = sorted({lookup.get(int(m), -1) for m in candidate.indices})
        if -1 in uids or len(uids) != (1 if candidate.kind == "relocate" else 2):
            continue
        complete = np.concatenate([obs.local.units[u].numpy() for u in uids])
        if set(map(int, complete)) != set(map(int, candidate.indices)):
            continue
        src = uids[0]
        partner = -1 if len(uids) == 1 else uids[1]
        dest = int(obs.local.unit_group[src if partner < 0 else partner])
        members = np.isin(candidate.indices, obs.local.units[src].numpy())
        target = torch.tensor(candidate.targets[members].mean(0) / canvas, dtype=torch.float64)
        mode = int(mode_for(target[None], obs.boxes[src : src + 1])[0]) if partner < 0 else -1
        trial = env.positions.copy()
        trial[candidate.indices] = candidate.targets
        gain = float(labels["gains"][i])
        if changed[i]:
            from hierarchy_global import Proposal

            good = env.proposal_legal(Proposal(candidate, {}, {}))
            gain = env.initial_score - env.score(trial, "candidate_scores") if good else 0.0
        else:
            good = bool(labels["eligible"][i]) and api_candidate_legal(
                trial, env.benchmark, candidate.indices[candidate.indices < env.n]
            )
        index.append([src, partner, dest, mode, 0])
        point.append(target)
        legal.append(good)
        gains.append(gain if good else 0.0)
    queries = Queries(torch.tensor(index, dtype=torch.long), torch.stack(point))
    gains = torch.tensor(gains, dtype=torch.float64)
    legal = torch.tensor(legal, dtype=torch.bool)
    return AtomicTransition(
        obs,
        queries,
        gains,
        legal,
        legal & (gains > const.HIER_RL_TRIAL_MIN_GAIN),
        queries.point.clone(),
        -1,
        0.0,
        dict(
            source="legacy_exact_atomic",
            benchmark=env.name,
            baseline=env.initial_score,
            refreshed_catalog_candidates=int(changed.sum()),
        ),
    )


def subset_rows(transition, rng):
    n = len(transition.queries.index)
    positive = torch.nonzero(transition.improved).flatten().numpy()
    count = min(n, const.HIER_RL_FIX_BATCH)
    chosen = rng.choice(n, count, replace=False)
    if len(positive):
        # Keep useful coordinates visible without discarding negative exact feedback.
        take = min(len(positive), count // 2)
        selected = rng.choice(positive, take, replace=False)
        other = np.setdiff1d(np.arange(n), selected, assume_unique=True)
        chosen = np.r_[selected, rng.choice(other, count - take, replace=False)]
    return torch.tensor(chosen, dtype=torch.long)


def hard_negative_rows(transition, selected, scores, quota):
    """Replace uniform negatives deterministically without dropping sampled positives."""
    scores = np.asarray(scores)
    index = transition.queries.index.numpy()
    rows = selected.numpy()
    positive = transition.improved.numpy()
    if (
        not isinstance(quota, int)
        or quota < 0
        or scores.shape != (len(index),)
        or not np.isfinite(scores).all()
        or len(np.unique(rows)) != len(rows)
        or np.any((rows < 0) | (rows >= len(index)))
    ):
        raise ValueError(
            "finite query scores, unique sampled rows and a nonnegative quota are required"
        )
    count = min(quota, int((~positive[rows]).sum()) // 2)
    if not count:
        return selected, 0
    order = np.lexsort((index[:, 4], index[:, 3], index[:, 2], index[:, 1], index[:, 0], -scores))
    hard, used = [], set()
    for row in order:
        source = int(index[row, 0])
        if positive[row] or source in used:
            continue
        hard.append(int(row))
        used.add(source)
        if len(hard) == count:
            break
    sampled = set(map(int, rows))
    missing = np.array([i for i in hard if i not in sampled], dtype=np.int64)
    slots = np.flatnonzero(~positive[rows] & ~np.isin(rows, hard))
    result = selected.clone()
    if len(missing):
        result[torch.from_numpy(slots[-len(missing) :])] = torch.from_numpy(missing)
    assert len(torch.unique(result)) == len(selected)
    np.testing.assert_array_equal(rows[positive[rows]], result.numpy()[positive[result.numpy()]])
    return result, len(missing)


def prediction_snapshot(policy, transition, selected, encoded):
    q = transition.queries.subset(selected)
    score = policy(transition.observation, q, encoded)["priority"]
    actor = policy(transition.observation, Queries(q.index), encoded)
    return score, actor["point"], actor["span"]


def measured_drift(old, new, transition, selected):
    old_score, old_point, span = old
    new_score, new_point, _ = new
    groups = transition.observation.local.unit_group[transition.queries.index[selected, 0]]
    kls = []
    for group in torch.unique(groups):
        mask = (groups == group).to(old_score.device)
        p = old_score[mask].log_softmax(0)
        q = new_score[mask].log_softmax(0)
        kls.append((p.exp() * (p - q)).sum().clamp_min(0))
    p, q = old_score.log_softmax(0), new_score.log_softmax(0)
    global_kl = (p.exp() * (p - q)).sum().clamp_min(0)
    categorical = torch.stack([global_kl, *kls]).max()
    reloc = (transition.queries.index[selected, 1] < 0).to(old_score.device)
    axes = (span > 0) & reloc[:, None]
    # This is a fixed reference-scale drift bound, not a joint PPO likelihood.
    sigma = span.double() / (4 * const.HIER_RL_GEN_GRID)
    coordinate = (0.5 * ((new_point - old_point) / sigma.clamp_min(1e-12)).square())[axes]
    coordinate = coordinate.max() if coordinate.numel() else categorical * 0
    return torch.maximum(categorical, coordinate), categorical, coordinate


def feedback_loss(policy, transition, selected, encoded):
    obs = transition.observation
    queries = transition.queries.subset(selected)
    output = policy(obs, queries, encoded)
    device = policy.device
    legal = transition.legal[selected].to(device)
    improved = transition.improved[selected].to(device)
    gains = transition.gains[selected].to(device).float()
    if const.HIER_RL_FIX_ADMITTED_GAIN:
        gains = torch.where(improved, gains, 0.0)
    target = (gains * const.HIER_RL_REWARD_SCALE).clamp(-10, 10)
    regression = (
        F.smooth_l1_loss(output["gain"][legal], target[legal])
        if legal.any()
        else output["gain"].sum() * 0
    )
    feasibility = F.binary_cross_entropy_with_logits(output["legal"], legal.float())
    admission = F.binary_cross_entropy_with_logits(output["improve"], improved.float())
    positive = improved & (queries.index[:, 1].to(device) < 0)
    imitation = regression * 0
    if positive.any():
        indices = queries.index[positive.cpu()].clone()
        points = transition.applied[selected][positive.cpu()]
        boxes = query_boxes(obs, indices, "cpu")
        indices[:, 3] = mode_for(points, boxes)
        # One best observed coordinate per mode avoids fitting incompatible alternatives.
        best = {}
        values = transition.gains[selected][positive.cpu()]
        for i, row in enumerate(indices.tolist()):
            key = tuple(row)
            if key not in best or values[i] > values[best[key]]:
                best[key] = i
        keep = torch.tensor(list(best.values()), dtype=torch.long)
        actor = policy(obs, Queries(indices[keep]), encoded)
        span = actor["span"] / const.HIER_RL_GEN_GRID
        delta = (actor["point"] - points[keep].to(device)) / span.double().clamp_min(1e-12)
        axes = span > 0
        if axes.any():
            weight = values[keep].to(device).float().clamp_min(1e-6)
            weight = (weight / weight.mean()).clamp(max=4)
            imitation = (delta.square() * weight[:, None])[axes].mean().float()
    loss = regression + feasibility + admission + imitation
    ranking = loss * 0
    if const.HIER_RL_FIX_RANK_WEIGHT:
        if not np.isfinite(const.HIER_RL_FIX_RANK_WEIGHT) or const.HIER_RL_FIX_RANK_WEIGHT < 0:
            raise ValueError("atomic ranking weight must be finite and nonnegative")
        admitted = torch.where(improved, transition.gains[selected].to(device), 0.0)
        ranking = gain_ranking_loss(output["priority"], admitted)
        loss = loss + const.HIER_RL_FIX_RANK_WEIGHT * ranking
    if not torch.isfinite(loss):
        raise ValueError("nonfinite atomic feedback loss")
    return loss, dict(
        gain=float(regression.detach()),
        legal=float(feasibility.detach()),
        improve=float(admission.detach()),
        coordinate=float(imitation.detach()),
        ranking=float(ranking.detach()),
    )


def guarded_update(policy, optimizer, examples, rng, *, frozen=False, cached=None):
    chosen = [(t, subset_rows(t, rng)) for t in examples if len(t.queries.index)]
    if not chosen:
        raise ValueError("atomic feedback is empty")
    policy.eval()

    def encode(t):
        if frozen:
            if cached is None:
                with torch.no_grad():
                    return tuple(x.detach() for x in policy.encode(t.observation))
            return cached[id(t)]
        return policy.encode(t.observation)

    quota = const.HIER_RL_FIX_HARD_NEGATIVES
    if not isinstance(quota, int) or not 0 <= quota <= const.HIER_RL_FIX_BATCH:
        raise ValueError("hard-negative quota must be an integer within the training batch")
    sampling = dict(hard_negative_scored_queries=0, hard_negative_replacements=0) if quota else {}
    with torch.no_grad():
        old = []
        for i, (t, selected) in enumerate(chosen):
            encoded = encode(t)
            if quota and int((~t.improved[selected]).sum()) >= 2:
                scores = torch.cat(
                    [
                        policy(
                            t.observation,
                            t.queries.subset(slice(start, start + const.HIER_RL_FIX_QUERY_CHUNK)),
                            encoded,
                        )["priority"].cpu()
                        for start in range(0, len(t.queries.index), const.HIER_RL_FIX_QUERY_CHUNK)
                    ]
                ).numpy()
                selected, replaced = hard_negative_rows(t, selected, scores, quota)
                chosen[i] = t, selected
                sampling["hard_negative_scored_queries"] += len(scores)
                sampling["hard_negative_replacements"] += replaced
            old.append(
                tuple(x.detach().clone() for x in prediction_snapshot(policy, t, selected, encoded))
            )
    parameters = deepcopy(policy.state_dict())
    state = deepcopy(optimizer.state_dict())
    rates = [g["lr"] for g in optimizer.param_groups]
    last = dict(drift=0.0, categorical_kl=0.0, coordinate_kl=0.0)
    for attempt in range(const.HIER_RL_FIX_BACKTRACKS + 1):
        if attempt:
            policy.load_state_dict(parameters)
            optimizer.load_state_dict(deepcopy(state))
            policy.clear_layout()
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate * (0.5**attempt)
        optimizer.zero_grad(set_to_none=True)
        metrics = []
        for t, selected in chosen:
            loss, item = feedback_loss(policy, t, selected, encode(t))
            (loss / len(chosen)).backward()
            metrics.append(item)
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
        )
        optimizer.step()
        with torch.no_grad():
            drifts = [
                measured_drift(before, prediction_snapshot(policy, t, s, encode(t)), t, s)
                for before, (t, s) in zip(old, chosen)
            ]
        values = torch.stack([torch.stack(d) for d in drifts]).max(0).values.cpu().numpy()
        last = dict(zip(("drift", "categorical_kl", "coordinate_kl"), map(float, values)))
        if np.isfinite(values).all() and values[0] <= const.HIER_RL_FIX_KL:
            for group, rate in zip(optimizer.param_groups, rates):
                group["lr"] = rate
            return dict(
                accepted=True,
                backtracks=attempt,
                **last,
                loss={k: float(np.mean([r[k] for r in metrics])) for k in metrics[0]},
                **sampling,
            )
    policy.load_state_dict(parameters)
    optimizer.load_state_dict(state)
    policy.clear_layout()
    optimizer.zero_grad(set_to_none=True)
    return dict(accepted=False, backtracks=const.HIER_RL_FIX_BACKTRACKS + 1, **last, **sampling)


def fit_feedback(
    policy,
    examples,
    *,
    seed,
    updates,
    frozen=True,
    actor_only=False,
    state_rng=None,
    train_actor=True,
):
    rng = np.random.default_rng(seed)
    selection_rng = rng if state_rng is None else state_rng
    for p in policy.parameters():
        p.requires_grad_(not frozen)
    for p in policy.coordinate.parameters():
        p.requires_grad_(train_actor)
    for p in policy.value.parameters():
        p.requires_grad_(not actor_only)
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad],
        lr=const.HIER_RL_GEN_PRETRAIN_LR if frozen else const.HIER_RL_LEARNING_RATE,
    )
    cached = None
    if frozen:
        with torch.no_grad():
            cached = {
                id(t): tuple(x.detach() for x in policy.encode(t.observation)) for t in examples
            }
    by_design = {}
    for t in examples:
        by_design.setdefault(t.details["benchmark"], []).append(t)
    names = sorted(by_design)
    history = []
    policy.training_layouts = {} if not frozen else None
    try:
        for i in range(updates):
            # Equal design probability prevents a larger floor or longer episode dominating training.
            selected_names = selection_rng.choice(
                names,
                const.HIER_RL_FIX_STATES_BATCH,
                replace=len(names) < const.HIER_RL_FIX_STATES_BATCH,
            )
            picks = [(n, int(selection_rng.integers(len(by_design[n])))) for n in selected_names]
            batch = [by_design[n][j] for n, j in picks]
            row = guarded_update(policy, optimizer, batch, rng, frozen=frozen, cached=cached)
            if state_rng is not None:
                row["state_order"] = [(str(n), j) for n, j in picks]
            history.append(row)
            if (i + 1) % 20 == 0:
                print(
                    f"FIT seed={seed} update={i + 1}/{updates} accepted={sum(r['accepted'] for r in history)} drift={row['drift']:.6g}",
                    flush=True,
                )
    finally:
        policy.training_layouts = None
        policy.clear_layout()
    for p in policy.parameters():
        p.requires_grad_(True)
    policy.clear_layout()
    return history, optimizer.state_dict()


def save_feedback(path, transitions, *, transfer_gain=None):
    if any("extra_proposals" in t.details for t in transitions):
        raise ValueError("joint counterfactuals require separate credit; do not save as schema 6")
    torch.save(
        dict(
            schema=6,
            transfer_gain=transfer_gain,
            transitions=[asdict(t) for t in transitions],
        ),
        path,
    )
