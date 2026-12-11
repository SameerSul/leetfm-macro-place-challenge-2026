"""Offline refill of selected local queries whose native repair cannot move a unit."""

from contextlib import contextmanager

import numpy as np

from hierarchy_island_preview import cached_contract
import hierarchy_owner_modes
import hierarchy_refinement
from utils import constants as const


class LocalRepairMask:
    def __init__(self):
        self.original = hierarchy_refinement.usable_queries
        self.env = self.observation = self.contract = None
        self.memo = {}
        self.checked = self.baseline_returns = self.peak_entries = 0

    def __call__(self, env, obs, queries, points):
        usable = self.original(env, obs, queries, points)
        if env is not self.env or obs is not self.observation:
            self.env, self.observation, self.contract = env, obs, None
            self.memo = {}
        index = queries.index.numpy()
        groups = obs.local.unit_group.numpy()
        local = (index[:, 1] < 0) & (index[:, 4] == 0) & (index[:, 2] == groups[index[:, 0]])
        canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
        for row in np.flatnonzero(usable & local):
            query, point = index[row], np.asarray(points[row], dtype=np.float64)
            key = tuple(map(int, query)), point.tobytes()
            if key not in self.memo:
                if len(self.memo) >= const.HIER_RL_FIX_PROPOSALS:
                    raise ValueError("local repair previews require a bounded selected query set")
                if self.contract is None:
                    self.contract = cached_contract(env.data, env.benchmark, env.positions[: env.n])
                previous = env.allowed
                env.allowed = self.contract
                moving = False
                try:
                    center = env.positions[obs.local.units[int(query[0])].numpy()].mean(0)
                    for scale in const.HIER_RL_GEN_REPAIR:
                        target = (
                            point
                            if scale == 1
                            else (center + scale * (point * canvas - center)) / canvas
                        )
                        proposal = env.proposal(obs, query, target)
                        if env.proposal_legal(proposal):
                            c = proposal.candidate
                            moving = not np.array_equal(c.targets, env.positions[c.indices])
                            break
                finally:
                    env.allowed = previous
                self.memo[key] = moving
                self.checked += 1
                self.baseline_returns += not moving
                self.peak_entries = max(self.peak_entries, len(self.memo))
            usable[row] = self.memo[key]
        return usable


@contextmanager
def repair_refill():
    """Scope the operator to one offline replay; retain both original module bindings."""
    mask = LocalRepairMask()
    previous = hierarchy_refinement.usable_queries, hierarchy_owner_modes.usable_queries
    hierarchy_refinement.usable_queries = hierarchy_owner_modes.usable_queries = mask
    try:
        yield mask
    finally:
        hierarchy_refinement.usable_queries, hierarchy_owner_modes.usable_queries = previous
