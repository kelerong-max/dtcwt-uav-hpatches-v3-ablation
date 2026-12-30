"""Official-style full-image HPatches metrics.

The implementation follows the definitions used by the HPatches full-image
evaluations in R2D2 and related work: repeatability, matching score, and
mean matching accuracy (MMA) at pixel thresholds.  All quantities are
computed on the original image coordinate system after applying the supplied
homography.
"""

import numpy as np


def warp_points(points, H):
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    p = np.concatenate([points.astype(np.float64), np.ones((len(points), 1))], 1)
    q = p @ H.T
    return q[:, :2] / np.maximum(q[:, 2:3], 1e-12)


def inside(points, shape):
    h, w = shape[:2]
    return ((points[:, 0] >= 0) & (points[:, 0] < w) &
            (points[:, 1] >= 0) & (points[:, 1] < h))


def pairwise_l2(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)), dtype=np.float64)
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(aa + bb - 2.0 * a @ b.T, 0.0))


def pairwise_hamming(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)), dtype=np.float64)
    xor = np.bitwise_xor(a[:, None, :], b[None, :, :])
    return np.unpackbits(xor, axis=2).sum(axis=2).astype(np.float64)


def mutual_pairs(dist, threshold=None):
    """Return mutual nearest-neighbour pairs and their distances."""
    if dist.size == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.float64)
    j = dist.argmin(axis=1)
    i = dist.argmin(axis=0)
    rows = np.arange(len(j))
    keep = i[j] == rows
    pairs = np.stack([rows[keep], j[keep]], axis=1)
    values = dist[rows[keep], j[keep]]
    if threshold is not None:
        valid = values <= threshold
        pairs, values = pairs[valid], values[valid]
    return pairs, values


def _visible_sets(p1, p2, H, shape1, shape2):
    q1 = warp_points(p1, H)
    q2 = warp_points(p2, np.linalg.inv(H))
    keep1 = inside(q1, shape2)
    keep2 = inside(q2, shape1)
    return np.flatnonzero(keep1), p1[keep1], q1[keep1], np.flatnonzero(keep2), p2[keep2], q2[keep2]


def pair_metrics(p1, d1, p2, d2, H, shape1, shape2,
                 thresholds=(1.0, 3.0, 5.0, 10.0),
                 metric="cosine"):
    """Compute repeatability, matching score and MMA for one image pair."""
    i1, p1v, q1, i2, p2v, q2 = _visible_sets(p1, p2, H, shape1, shape2)
    n1, n2 = len(p1v), len(p2v)

    geo = pairwise_l2(q1, p2v)
    rep_pairs, rep_dist = mutual_pairs(geo)
    rep_den = max(1, min(n1, n2))

    if metric == "hamming":
        desc_dist = pairwise_hamming(d1[i1], d2[i2])
    else:
        a = d1[i1].astype(np.float32)
        b = d2[i2].astype(np.float32)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        desc_dist = 1.0 - a @ b.T

    match_pairs, _ = mutual_pairs(desc_dist)
    match_errors = (geo[match_pairs[:, 0], match_pairs[:, 1]]
                    if len(match_pairs) else np.empty((0,), dtype=np.float64))
    correct3 = int(np.sum(match_errors <= 3.0))
    match_den = max(1, min(n1, n2))
    result = {
        "valid_points_1": n1,
        "valid_points_2": n2,
        "repeatability": float(len(rep_pairs) / rep_den),
        "matching_score": float(correct3 / match_den),
        "mutual_matches": int(len(match_pairs)),
        "correct_matches_3px": correct3,
    }
    for threshold in thresholds:
        result[f"mma@{int(threshold)}"] = float(
            np.mean(match_errors <= threshold) if len(match_errors) else 0.0
        )
    return result


def aggregate(rows, keys=("repeatability", "matching_score", "mma@1",
                          "mma@3", "mma@5", "mma@10")):
    if not rows:
        return {key: 0.0 for key in keys}
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}
