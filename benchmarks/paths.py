"""Describe possible paths, without using attention scores or contact labels."""

import numpy as np
from scipy.spatial import cKDTree


def reachable(graph):
    """For each receiver, list distinct two-hop senders outside its first shell."""
    routes = graph.I[graph.j]
    return [set(ids.ravel()).difference({i}, graph.nb[i]) for i, ids in enumerate(routes)]


def overlap(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def compare(ref, alt):
    """All descriptors are within-chain means. Spatial coverage is directional."""
    if not np.array_equal(ref.x, alt.x):
        raise ValueError("The chains must be identical")
    pairs = list(zip(reachable(ref), reachable(alt)))
    distances = cKDTree(alt.q).query(ref.q)[0]
    return {
        "positions": len(alt.q),
        "nearest": distances.mean(),
        "within1_5": (distances <= 1.5).mean(),
        "within3": (distances <= 3).mean(),
        "senders": np.mean([len(b) for _, b in pairs]),
        "sender_jaccard": np.mean([overlap(a, b) for a, b in pairs]),
        "clearance": alt.z[:, 0].mean(),
    }
