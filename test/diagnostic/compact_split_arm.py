"""Select the compact hierarchy splitter for one isolated benchmark process."""

from time import perf_counter

from profile_hierarchy_splits import clustering, compiled_split


def activate_compact_split():
    """Collect split counts and wall time, including the first Numba call."""
    measurements = {"calls": 0, "elapsed_s": 0.0}

    def split(members, edge_weight, areas, *, min_size):
        started = perf_counter()
        result = compiled_split(members, edge_weight, areas, min_size=min_size, compact=True)
        measurements["elapsed_s"] += perf_counter() - started
        measurements["calls"] += 1
        return result

    clustering._balanced_graph_split = split
    return measurements
