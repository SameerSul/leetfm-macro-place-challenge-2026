"""Offline owner-first arbitration for existing unusable native slots."""

import numpy as np

from hierarchy_refinement import _component_refill, _owner_refill, usable_queries


def owner_first_refill(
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
    component_used,
    *,
    learned,
):
    usable = usable_queries(env, obs, queries.subset(chosen), points[chosen])
    holes = np.flatnonzero(~usable)
    if not len(holes):
        return (chosen, [], dict(unusable_slots=0, owners=0, components=0))
    owner_rows, owner_stats = _owner_refill(
        env,
        obs,
        queries,
        scores=scores,
        points=points,
        chosen=chosen,
        rng=rng,
        attempted=set(attempted),
        learned=learned,
    )
    count = owner_stats["replacements"]
    owner_rows = owner_rows[-count:].tolist() if count else []
    components = []
    if not component_used:
        _, components, _ = _component_refill(
            env, obs, policy, encoded, queries, points, chosen, rng, learned=learned
        )
    selected_owners, selected_components = ([], [])
    owner_iter, component_iter = (iter(owner_rows), iter(components))
    while len(selected_owners) + len(selected_components) < len(holes):
        added = False
        for stream, selected in [
            (owner_iter, selected_owners),
            (component_iter, selected_components),
        ]:
            item = next(stream, None)
            if item is None:
                continue
            selected.append(item)
            added = True
            if len(selected_owners) + len(selected_components) == len(holes):
                break
        if not added:
            break
    keep = np.ones(len(chosen), dtype=bool)
    keep[holes[: len(selected_owners) + len(selected_components)]] = False
    selected = np.r_[chosen[keep], selected_owners].astype(np.int64)
    attempted.update((tuple(queries.index[i].numpy()) for i in selected_owners))
    assert set(chosen[usable]) <= set(selected)
    assert len(selected) + len(selected_components) == len(chosen)
    return (
        selected,
        selected_components,
        dict(
            unusable_slots=len(holes),
            owners=len(selected_owners),
            components=len(selected_components),
        ),
    )
