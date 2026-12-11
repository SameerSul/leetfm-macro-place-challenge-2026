"""Load schema-8 heads and replay private endpoint context outside production."""

import hashlib
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from hierarchy_atomic import (
    AtomicEpisode,
    action_pool,
    choose_queries,
    load_atomic,
    refine_destinations,
    score_queries,
)
from hierarchy_endpoint_cached import CachedEndpointPressure
from hierarchy_endpoint_policy import EndpointPolicy
from hierarchy_refinement import combined_refill
import replay_cluster_tiles
from placer.local_search.cluster_tile_rearrange import _tail_view
from placer.plc.placement import _ensure_pos_cache
from placer.scoring.exact import exact_proxy_components
from placer.scoring.incremental import IncrementalScorer
from utils import constants as const


def load_endpoint_policy(checkpoint, root, device):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved.get("schema") != 8 or saved.get("training_method") not in {
        "zero_head",
        "pressure_head",
    }:
        raise ValueError("a schema-8 zero-input or pressure-head checkpoint is required")
    if saved["transfer_gain"] != const.HIER_RL_GLOBAL_TRANSFER_GAIN:
        raise ValueError("checkpoint ownership threshold differs from the configured original gate")
    parent_path = Path(root) / saved["parent"]["path"]
    if hashlib.sha256(parent_path.read_bytes()).hexdigest() != saved["parent"]["sha256"]:
        raise ValueError("the frozen parent checkpoint hash differs")
    parent = torch.load(parent_path, weights_only=True, map_location="cpu")

    def pressure(obs, queries, points):
        if obs is not policy.endpoint_observation or policy.endpoint is None:
            raise ValueError("a current private endpoint observation is required")
        raw = policy.endpoint(queries.index, points)
        policy.endpoint_rows[-1]["head_calls"] += 1
        policy.endpoint_rows[-1]["head_rows"] += len(queries.index)
        return raw

    policy = EndpointPolicy(
        load_atomic(parent, device),
        pressure,
        use_pressure=saved["training_method"] == "pressure_head",
    ).eval()
    policy.load_state_dict(saved["policy"], strict=True)
    for key, value in policy.parent.state_dict().items():
        if not torch.equal(value.cpu(), parent["policy"][key]):
            raise ValueError(f"calibration changed frozen parent tensor {key}")
    policy.endpoint = policy.endpoint_observation = None
    policy.endpoint_rows = []
    return policy


class EndpointEpisode(AtomicEpisode):
    def __init__(self, inputs, name, policy):
        super().__init__(inputs, name)
        self.endpoint_policy = policy
        self.endpoint_plc = None

    def reset(self):
        super().reset()
        self.endpoint_plc = None

    def observe(self):
        obs = super().observe()
        positions = self.positions.copy()
        last = self.plc._last_pos_cache
        cache = _ensure_pos_cache(self.plc)
        before_last = None if last is None else last.copy()
        before_cache = cache.copy()
        hierarchy = pickle.dumps(self.data["hierarchy"])
        tick = time.perf_counter()
        fresh = self.endpoint_plc is None
        if fresh:
            _, self.endpoint_plc = replay_cluster_tiles.load(self.name)
            components = exact_proxy_components(positions, self.benchmark, self.endpoint_plc)
            assert abs(components["proxy"] - self.current_score) < 1e-9
        scorer = IncrementalScorer(self.endpoint_plc, self.benchmark, positions)
        np.testing.assert_array_equal(
            _tail_view(scorer)["field"].astype(np.float32), obs.field.numpy()
        )
        policy = self.endpoint_policy
        policy.endpoint = CachedEndpointPressure(scorer, positions, obs.local.units, device="cpu")
        assert self.plc._last_pos_cache is last and _ensure_pos_cache(self.plc) is cache
        if last is not None:
            np.testing.assert_array_equal(last, before_last)
        np.testing.assert_array_equal(cache, before_cache)
        np.testing.assert_array_equal(self.positions, positions)
        assert pickle.dumps(self.data["hierarchy"]) == hierarchy
        assert self.data["hierarchy"].location_graph.active_edges is self.data["hierarchy"].edges
        policy.endpoint_observation = obs
        policy.endpoint_rows.append(
            dict(
                benchmark=self.name,
                state_sha256=hashlib.sha256(positions.astype(np.float32).tobytes()).hexdigest(),
                setup_s=time.perf_counter() - tick,
                initial_private_baseline_scores=int(fresh),
                head_calls=0,
                head_rows=0,
                stats=policy.endpoint.stats,
                source_positions_cache_and_hierarchy_unchanged=True,
            )
        )
        return obs


def refined_rollout(env, policy, rng, *, learned=True, explore=False):
    if explore:
        raise ValueError("endpoint replay is frozen; exploratory fitting uses the training runner")
    env.reset()
    policy.clear_layout()
    policy.eval()
    attempted, history = set(), []
    phase_closed = False
    env.counts.update(
        refinement_unusable_slots=0,
        ownership_refills=0,
        refinement_components=0,
        ownership_auxiliary_max=0,
    )
    try:
        for _ in range(const.HIER_RL_STEPS):
            obs = env.observe()
            if not len(obs.local.units):
                break
            with torch.no_grad():
                encoded = policy.encode(obs)
            queries = action_pool(obs)
            scores, points = score_queries(policy, obs, queries, encoded)
            queries, scores, extra = refine_destinations(policy, obs, queries, scores, encoded)
            if extra is not None:
                points = np.vstack([points, extra])
            chosen = choose_queries(obs, queries, scores, rng, env.tested, learned=learned)
            selected, proposals, stats = combined_refill(
                env,
                obs,
                policy,
                encoded,
                queries,
                scores,
                points,
                chosen,
                rng,
                attempted,
                phase_closed,
                learned=learned,
            )
            assert len(selected) + len(proposals) == len(chosen) <= const.HIER_RL_FIX_PROPOSALS
            assert len(attempted) <= const.HIER_RL_STEPS * const.HIER_RL_FIX_PROPOSALS
            env.counts["refinement_unusable_slots"] += stats["unusable_slots"]
            env.counts["ownership_refills"] += stats["owners"]
            env.counts["refinement_components"] += stats["components"]
            env.counts["ownership_auxiliary_max"] = max(
                env.counts["ownership_auxiliary_max"], len(attempted)
            )
            transition = env.step(
                obs, queries.subset(selected), points[selected].copy(), extra_proposals=proposals
            )
            history.append(transition)
            # shortcut: suppress components after ownership until matched repair evidence supports them.
            phase_closed |= transition.details.get("kind") == "swap_component" or bool(
                transition.details.get("assignments")
            )
            if transition.details["indices"]:
                attempted.clear()
            if transition.details.get("assignments"):
                policy.clear_layout()
            if env.done:
                break
    finally:
        env.finish()
    return history
