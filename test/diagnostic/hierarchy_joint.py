"""Bounded complete-unit compositions and slot cycles for offline coverage checks."""

import numpy as np

from hierarchy_global import Proposal
from placer.learning.hierarchy_data import Candidate
from utils import constants as const


def combine_proposals(env, proposals):
    ownership = [bool(p.assignments) for p in proposals]
    if len(proposals) < 2 or (any(ownership) and not all(ownership)):
        return None
    indices = np.concatenate([p.candidate.indices for p in proposals])
    if len(np.unique(indices)) != len(indices):
        return None
    units = {tuple(sorted(env.unit_for[int(i)])) for i in indices}
    if not 2 <= len(units) <= 4:
        return None
    order = np.argsort(indices, kind="stable")
    return Proposal(
        Candidate(
            indices[order],
            np.vstack([p.candidate.targets for p in proposals])[order],
            "joint_transfer" if all(ownership) else "joint_local",
            0.0,
        ),
        {i: dest for p in proposals for i, dest in p.assignments.items()},
        {i: box for p in proposals for i, box in p.destination_regions.items()},
    )


def joint_proposals(env, obs, queries, points, priorities):
    """Rank a finite pool without exact rewards; every retained source can seed a patch."""
    points = np.asarray(points)
    if (
        len(priorities) != len(queries.index)
        or not np.isfinite(priorities).all()
        or points.shape != (len(queries.index), 2)
        or not np.isfinite(points).all()
    ):
        raise ValueError("joint priorities must be finite and match the atomic queries")
    order = np.argsort(-np.asarray(priorities), kind="stable")
    atoms = [env.proposal(obs, q, p) for q, p in zip(queries.index.numpy(), points)]
    families = [[], [], []]
    for owner in (False, True):
        rows = [int(i) for i in order if bool(atoms[i].assignments) == owner]
        for anchor in rows:
            parts, values = [atoms[anchor]], [priorities[anchor]]
            for other in rows:
                proposal = combine_proposals(env, parts + [atoms[other]])
                if proposal is None:
                    continue
                parts.append(atoms[other])
                values.append(priorities[other])
                families[int(owner)].append((float(np.mean(values)), proposal))
                if (
                    len({tuple(sorted(env.unit_for[int(i)])) for i in proposal.candidate.indices})
                    == 4
                ):
                    break
    ranked_units = []
    unit_priority = {}
    for row in order:
        unit = int(queries.index[row, 0])
        if unit not in unit_priority:
            ranked_units.append(unit)
            unit_priority[unit] = priorities[row]
    by_group = {}
    for unit in ranked_units:
        by_group.setdefault(int(obs.local.unit_group[unit]), []).append(unit)
    for units in by_group.values():
        for start in range(len(units)):
            for size in (3, 4):
                if len(units) < size:
                    continue
                selected = [units[(start + j) % len(units)] for j in range(size)]
                members = [obs.local.units[u].numpy() for u in selected]
                centers = np.array([env.positions[m].mean(0) for m in members])
                indices = np.concatenate(members)
                index_order = np.argsort(indices, kind="stable")
                for direction in (-1, 1):
                    targets = np.vstack(
                        [
                            env.positions[m] + centers[(j + direction) % size] - centers[j]
                            for j, m in enumerate(members)
                        ]
                    )
                    proposal = Proposal(
                        Candidate(
                            indices[index_order],
                            targets.astype(np.float32).astype(float)[index_order],
                            f"slot_cycle_{size}",
                            0.0,
                        ),
                        {},
                        {},
                    )
                    families[2].append(
                        (float(np.mean([unit_priority[u] for u in selected])), proposal)
                    )
    families = [iter(sorted(rows, key=lambda row: -row[0])) for rows in families]
    selected, seen = [], set()
    while len(selected) < const.HIER_RL_FIX_JOINT_PROPOSALS:
        added = False
        for family in families:
            for _, proposal in family:
                c = proposal.candidate
                key = (
                    tuple(c.indices),
                    c.targets.tobytes(),
                    tuple(sorted(proposal.assignments.items())),
                )
                if key not in seen and not np.array_equal(env.positions[c.indices], c.targets):
                    selected.append(proposal)
                    seen.add(key)
                    added = True
                    break
            if len(selected) == const.HIER_RL_FIX_JOINT_PROPOSALS:
                break
        if not added:
            break
    return selected
