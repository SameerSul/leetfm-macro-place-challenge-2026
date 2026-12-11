"""Global selection, complete-net context, transactional ownership, and joint PPO."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from hierarchy_generator import GeneratedTransition, HierarchyGenerator, generator_ppo_update
from hierarchy_global import (
    GlobalEpisode,
    GlobalGenerator,
    GlobalObservation,
    Proposal,
    complete_net_weights,
)
from placer.learning.hierarchy_data import Candidate, partition_keys
from placer.learning.hierarchy_transformer import HierarchyTransformer
from placer.local_search.location_graph import (
    LocationAwareGraph,
    MacroLocationNode,
    ClusterLocationNode,
)
from run_hierarchy_global import training_gate
from test_hierarchy_generator import environment, observation
from utils import constants as const


def global_environment():
    old, field = environment()
    env = GlobalEpisode.__new__(GlobalEpisode)
    env.__dict__.update(old.__dict__)
    h = env.data["hierarchy"]
    h.cluster_source = "inferred"
    h.clusters = {10: np.array([0, 1, 4]), 20: np.array([2, 3])}
    h.subcluster_labels[:] = -1
    h.subcluster_softs = {}
    h.subclusters = {}
    h.edges = []
    h.soft_bundles = h.active_soft_bundles = ()
    nodes = {}
    for i, position in enumerate(env.positions):
        cid = 10 if i in (0, 1, 4, 5, 6) else 20 if i in (2, 3) else -1
        nodes[i] = MacroLocationNode(
            i,
            i,
            str(i),
            "hard" if i < 5 else "soft",
            np.ones(2),
            position.copy(),
            cluster_id=cid,
            neighbors=h.location_graph.neighbors(i),
        )
    cache = dict(
        net_starts=np.array([0]),
        net_lengths=np.array([5]),
        ref_idx=np.array([0, 1, 2, 3, 7]),
        net_weights=np.array([2.0]),
    )
    h.location_graph = LocationAwareGraph(
        nodes,
        {10: ClusterLocationNode(10, (0, 1, 4), (5, 6)), 20: ClusterLocationNode(20, (2, 3), ())},
        h.edges,
        cache,
        {i: i for i in nodes},
        2,
        5,
    )
    h.location_graph.synchronize(env.positions[:5], env.positions[5:])
    env.groups = partition_keys(h, len(env.positions), 5)
    env.original_allowed = env.allowed
    env.transfers = []
    env.counts.update(
        scan_proposals=0,
        scan_legal=0,
        transfer_proposals=0,
        transfer_legal=0,
        transfer_threshold_rejects=0,
        transfer_accepts=0,
        scan_accepts=0,
        commit_scores=0,
    )
    env.refresh_partition = lambda: setattr(env, "groups", partition_keys(h, len(env.positions), 5))
    return env, field


def global_observation(env, field):
    local = observation(env, field)
    env.latest = GlobalObservation(
        local,
        torch.from_numpy(
            complete_net_weights(
                env.data["hierarchy"].location_graph,
                local.batch.group.numpy(),
                local.batch.num_groups,
            )
        ),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
        torch.empty((0, 4), dtype=torch.float64),
        torch.empty((0, const.HIER_RL_GEN_GRID**2)),
    )
    return env.latest


def checkpoint():
    torch.manual_seed(0)
    parent = HierarchyGenerator(HierarchyTransformer().state_dict())
    return dict(schema=4, policy=parent.state_dict())


def test_global_routing_context_keeps_nets_above_structural_fanout_cutoff():
    env, field = global_environment()
    obs = global_observation(env, field)
    graph = env.data["hierarchy"].location_graph
    assert graph.max_fanout == 2 and graph.wl_cache["net_lengths"][0] == 5
    groups = obs.local.batch.group.numpy()
    assert obs.weights[groups[0], groups[2]] > 0
    assert obs.weights[groups[0], groups[7]] > 0
    np.testing.assert_allclose(obs.weights.sum(1).numpy()[np.unique(groups[[0, 2, 7]])], 2.0)
    assert not env.data["hierarchy"].edges


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_global_checkpoint_identity_initialization_and_roundtrip(tmp_path, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    env, field = global_environment()
    obs = global_observation(env, field)
    saved = checkpoint()
    parent = HierarchyGenerator(HierarchyTransformer().state_dict()).to(device)
    parent.load_state_dict(saved["policy"])
    policy = GlobalGenerator(saved).to(device)
    before = policy(obs)
    torch.testing.assert_close(before[0].loc, parent(obs.local)[1].loc)
    path = tmp_path / "policy.pt"
    torch.save(dict(schema=5, policy=policy.state_dict()), path)
    restored = GlobalGenerator(torch.load(path, map_location="cpu", weights_only=True)).to(device)
    after = restored(obs)
    torch.testing.assert_close(before[0].loc, after[0].loc, rtol=0, atol=0)
    torch.testing.assert_close(before[1], after[1], rtol=0, atol=0)


def test_global_block_can_coordinate_other_components():
    torch.set_num_threads(1)
    env, field = global_environment()
    obs = global_observation(env, field)
    policy = GlobalGenerator(checkpoint()).eval()
    torch.nn.init.normal_(policy.global_block.output.weight, std=0.1)
    torch.nn.init.normal_(policy.coordinate_head[-1].weight, std=0.1)
    before = policy(obs)[0].loc.detach()
    changed = deepcopy(obs)
    other = int(changed.local.unit_group[-1])
    changed.local.batch.x[changed.local.batch.group == other, 0] += 0.1
    after = policy(changed)[0].loc.detach()
    assert not torch.allclose(
        before[obs.local.unit_group != other], after[obs.local.unit_group != other]
    )


def test_global_policy_refreshes_attention_layout_when_ownership_changes():
    env, field = global_environment()
    obs = global_observation(env, field)
    policy = GlobalGenerator(checkpoint()).eval()
    first = policy(obs)[0].loc.detach()
    changed = deepcopy(obs)
    batch = changed.local.batch
    batch.group[0] = batch.group[2]
    keep = batch.group[batch.edge_index[0]] == batch.group[batch.edge_index[1]]
    batch.edge_index, batch.edge_weight = batch.edge_index[:, keep], batch.edge_weight[keep]
    assert torch.isfinite(policy(changed)[0].loc).all()
    torch.testing.assert_close(policy(obs)[0].loc, first, rtol=0, atol=0)


def test_finish_synchronizes_saved_graph_with_retained_coordinates():
    env, field = global_environment()
    env.best_hierarchy = deepcopy(env.data["hierarchy"])
    env.best_regions = env.regions.copy()
    env.best = env.positions.copy()
    env.best[0] = [3.0, 2.0]
    env.best_score = 0.0
    env.finish()
    for i, node in env.data["hierarchy"].location_graph.macros.items():
        np.testing.assert_array_equal(node.position, env.best[i])


def test_ownership_transaction_restores_canonical_graph_even_on_exception():
    env, field = global_environment()
    h = env.data["hierarchy"]
    proposal = Proposal(
        Candidate(np.array([0, 2]), env.positions[[2, 0]].copy(), "swap_transfer", 0),
        {0: 20, 2: 10},
        {0: env.regions[2].copy(), 2: env.regions[0].copy()},
    )
    before_labels = h.labels.copy()
    before_edges = list(h.edges)
    revision = h.location_graph.revision
    env.allowed = lambda hard, soft: int(h.labels[0]) == 20 and int(h.labels[2]) == 10
    assert env.proposal_legal(proposal)
    np.testing.assert_array_equal(h.labels, before_labels)
    assert h.edges == before_edges and h.location_graph.active_edges is h.edges
    assert h.location_graph.revision == revision
    assert h.location_graph.macros[0].cluster_id == 10
    assert h.location_graph.clusters[10].hard_members == (0, 1, 4)

    def fail(hard, soft):
        raise RuntimeError("audit failed")

    env.allowed = fail
    with pytest.raises(RuntimeError, match="audit failed"):
        env.proposal_legal(proposal)
    np.testing.assert_array_equal(h.labels, before_labels)
    assert h.edges == before_edges and h.location_graph.active_edges is h.edges


def test_transfer_masks_preserve_explicit_paths_fixed_bundles_and_ancestors():
    env, _ = global_environment()
    h = env.data["hierarchy"]
    assert env.transferable(0, 20)
    for index in (4, 5, 6, 7, 8):
        assert not env.transferable(index, 20)
    h.location_graph.macros[2].parent_id = 9
    assert not env.transferable(0, 20)
    h.location_graph.macros[2].parent_id = -1
    h.cluster_source = "hierarchy_path_tags"
    assert not env.transferable(0, 20)


def test_cross_group_swap_without_ownership_change_keeps_all_original_gates():
    env, field = global_environment()
    env.regions[:] = [0.5, 0.5, 19.5, 19.5]
    proposal = Proposal(
        Candidate(np.array([0, 2]), env.positions[[2, 0]].copy(), "swap_external", 0), {}, {}
    )
    assert not env.is_legal(proposal.candidate)
    assert env.proposal_legal(proposal)
    env.allowed = lambda hard, soft: False
    assert not env.proposal_legal(proposal)


def test_global_swap_cannot_deform_a_complete_explicit_unit():
    env, field = global_environment()
    proposal = Proposal(
        Candidate(np.array([5, 6]), np.array([[3.5, 3.0], [5.0, 3.0]]), "swap_local", 0), {}, {}
    )
    assert not env.proposal_legal(proposal)


def test_global_exact_selection_compares_proposals_from_the_same_floor():
    env, field = global_environment()
    obs = global_observation(env, field)
    left = Proposal(Candidate(np.array([0]), np.array([[3.0, 2.0]]), "relocation", 0), {}, {})
    right = Proposal(Candidate(np.array([2]), np.array([[13.0, 12.0]]), "relocation", 0), {}, {})
    env.proposals = lambda observation, raw: iter([left, right])

    def score(pos, category):
        env.counts[category] += 1
        if pos[0, 0] != env.initial[0, 0]:
            np.testing.assert_array_equal(pos[2], env.initial[2])
            return 0.99
        if pos[2, 0] != env.initial[2, 0]:
            np.testing.assert_array_equal(pos[0], env.initial[0])
            return 0.98
        return 1.0

    env.score = score
    raw = torch.zeros((len(obs.local.units), 2))
    reward, done, details, action = env.scan_step(obs, raw)
    assert not done and action == 1 and details["indices"] == [2]
    assert reward == pytest.approx(20.0) and env.counts["candidate_scores"] == 2
    assert env.positions[0, 0] == env.initial[0, 0] and env.positions[2, 0] == 13.0
    with pytest.raises(ValueError, match="stale"):
        env.scan_step(obs, raw)


@pytest.mark.parametrize("score,accepted", [(0.996, False), (0.995, True), (0.994, True)])
def test_ownership_changes_require_half_percent_whole_floor_gain(score, accepted):
    env, field = global_environment()
    obs = global_observation(env, field)
    h = env.data["hierarchy"]
    proposal = Proposal(
        Candidate(np.array([0, 2]), env.positions[[2, 0]].copy(), "swap_transfer", 0),
        {0: 20, 2: 10},
        {0: env.regions[2].copy(), 2: env.regions[0].copy()},
    )
    env.proposals = lambda observation, raw: iter([proposal])

    def scoring(pos, category):
        env.counts[category] += 1
        return score

    env.score = scoring
    env.scan_step(obs, torch.zeros((len(obs.local.units), 2)))
    assert bool(env.counts["transfer_accepts"]) == accepted
    assert int(h.labels[0]) == (20 if accepted else 10)
    assert h.location_graph.active_edges is h.edges
    if not accepted:
        np.testing.assert_array_equal(env.positions, env.initial)
        assert env.counts["transfer_threshold_rejects"] == 1


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_joint_action_ppo_uses_all_sampled_latents_and_updates_global_attention(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    env, field = global_environment()
    obs = global_observation(env, field)
    policy = GlobalGenerator(checkpoint()).to(device)
    raw = torch.full((len(obs.local.units), 2), 0.1)
    with torch.no_grad():
        prediction = policy(obs)
        logp, _, value = policy.action_statistics(obs, -1, raw, prediction)
        expected = prediction[0].log_prob(raw.to(device)).sum()
    torch.testing.assert_close(logp, expected)
    history = [GeneratedTransition(obs, 0, raw, 0.02, float(logp), float(value), {})]
    before = policy.global_block.output.weight.detach().clone()
    result = generator_ppo_update(policy, torch.optim.Adam(policy.parameters(), lr=1e-4), history)
    assert all(np.isfinite(v) for v in result.values())
    assert not torch.equal(before, policy.global_block.output.weight)
    torch.testing.assert_close(history[0].raw, raw, rtol=0, atol=0)


def test_training_requires_both_seeds_to_beat_frozen_global_search_and_retained_ppo():
    assert training_gate(1.0, 0.99, [0.98, 0.98])["keep"]
    assert not training_gate(0.98, 0.99, [0.98, 0.98])["keep"]
    assert not training_gate(1.0, 0.99, [0.98, 0.995])["keep"]
    with pytest.raises(ValueError, match="every training seed"):
        training_gate(1.0, 1.0, [0.9])
