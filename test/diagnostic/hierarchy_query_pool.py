"""Pool compatible supervised query rows from the same exact observed floor."""

from dataclasses import asdict, replace
import hashlib
import json
import math

import numpy as np
import torch

from hierarchy_atomic import Queries
from utils import constants as const


def observation_fingerprint(observation):
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            array = value.contiguous().cpu().numpy()
            digest.update(str((array.dtype.str, array.shape)).encode() + b":" + array.tobytes())
        elif isinstance(value, dict):
            digest.update(b"{")
            for key in sorted(value):
                visit(key)
                visit(value[key])
            digest.update(b"}")
        elif isinstance(value, (list, tuple)):
            digest.update(str(type(value)).encode() + b"[")
            for item in value:
                visit(item)
            digest.update(b"]")
        elif value is None or isinstance(value, (str, int, float, bool)):
            digest.update(json.dumps(value, allow_nan=False).encode() + b";")
        else:
            raise TypeError(type(value))

    # Version guards native transactions; it is not a policy input.
    visit({key: value for key, value in observation.items() if key != "version"})
    return digest.hexdigest()


def query_keys(observation, indices, points):
    points = points.numpy().astype(np.float64, copy=True)
    swap = indices[:, 1] >= 0
    points[swap.numpy()] = observation["centers"][indices[swap, 1]].numpy()
    return [
        tuple(map(int, index)) + (point.tobytes(),)
        for index, point in zip(indices.tolist(), points)
    ]


def pool_feedback(examples, tables):
    """Keep every row and its targets; preserve source order within each compatible state."""
    groups = []
    by_state = {}
    for ordinal, transition in enumerate(examples):
        obs = transition.observation
        before = transition.details.get("before", transition.details.get("baseline"))
        count = len(transition.gains)
        if (
            before is None
            or not math.isfinite(before)
            or before <= 0
            or transition.queries.index.shape != (count, 5)
            or transition.queries.index.dtype != torch.long
            or transition.queries.point is None
            or transition.queries.point.shape != (count, 2)
            or transition.applied.shape != (count, 2)
            or any(
                getattr(transition, key).shape != (count,) for key in ("gains", "legal", "improved")
            )
            or transition.legal.dtype != torch.bool
            or transition.improved.dtype != torch.bool
            or not all(
                torch.isfinite(value).all()
                for value in (transition.gains, transition.queries.point, transition.applied)
            )
            or torch.any(transition.improved & (~transition.legal | (transition.gains <= 0)))
        ):
            raise ValueError("complete finite supervised query rows and baseline are required")
        name = transition.details["benchmark"]
        position = transition.details["state_sha256"]
        fingerprint = observation_fingerprint(asdict(obs))
        state = name, position, fingerprint, float(before)
        original, table = tables[id(obs)]
        if original is not obs:
            raise ValueError("recorded pressure belongs to a different observation")
        keys = query_keys(asdict(obs), transition.queries.index, transition.queries.point)
        rows = {}
        for row, key in enumerate(keys):
            if key not in table:
                raise ValueError("a supervised query has no recorded pressure")
            raw = np.asarray(table[key], dtype=np.float64)
            if raw.shape != (3,) or not np.isfinite(raw).all():
                raise ValueError("three finite recorded pressure components are required")
            feature = np.clip(raw * const.HIER_RL_REWARD_SCALE, -10, 10).astype(np.float32)
            target = (
                float(transition.gains[row]),
                bool(transition.legal[row]),
                bool(transition.improved[row]),
                transition.applied[row].numpy().tobytes(),
            )
            if key in rows and rows[key][0] != target:
                raise ValueError("one record has conflicting targets for the same query")
            rows[key] = target, feature, raw
        candidates = by_state.setdefault(state, [])
        compatible = [
            group
            for group in candidates
            if all(
                key not in group["rows"]
                or (
                    value[0] == group["rows"][key][0]
                    and np.array_equal(value[1], group["rows"][key][1])
                )
                for key, value in rows.items()
            )
        ]
        if compatible:
            group = compatible[0]
        else:
            group = dict(state=state, members=[], rows={}, bucket=len(candidates))
            candidates.append(group)
            groups.append(group)
        group["members"].append((ordinal, transition))
        for key, value in rows.items():
            group["rows"].setdefault(key, value)

    pooled, pooled_tables, lineage = [], {}, []
    for group in groups:
        members = group["members"]
        first = members[0][1]
        # A separate container prevents table aliasing when compatibility splits one floor.
        observation = replace(first.observation)
        state_id = "pool-" + hashlib.sha256(json.dumps(group["state"]).encode()).hexdigest()
        state_id += f"-{group['bucket']}"
        queries = Queries(
            torch.cat([t.queries.index for _, t in members]),
            torch.cat([t.queries.point for _, t in members]),
        )
        details = dict(
            benchmark=group["state"][0],
            state_sha256=group["state"][1],
            before=group["state"][3],
            state_id=state_id,
            source="pooled_identical_floor_feedback",
            individual_exact_credit=True,
        )
        transition = replace(
            first,
            observation=observation,
            queries=queries,
            gains=torch.cat([t.gains for _, t in members]),
            legal=torch.cat([t.legal for _, t in members]),
            improved=torch.cat([t.improved for _, t in members]),
            applied=torch.cat([t.applied for _, t in members]),
            action=-1,
            reward=0.0,
            details=details,
        )
        pooled.append(transition)
        pooled_tables[id(observation)] = observation, {
            key: value[2].copy() for key, value in group["rows"].items()
        }
        lineage.append(
            dict(
                state_id=state_id,
                observation_sha256=group["state"][2],
                record_indices=[index for index, _ in members],
                record_rows=[len(t.gains) for _, t in members],
            )
        )
    assert sum(len(t.gains) for t in pooled) == sum(len(t.gains) for t in examples)
    return pooled, pooled_tables, lineage
