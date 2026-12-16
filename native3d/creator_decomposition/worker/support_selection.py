"""Choose measured horizontal supports in the local coordinate frame."""
import numpy as np


def _box(plane):
    return np.asarray([plane["lo"][:2], plane["hi"][:2]], float)


def _overlap(a, b):
    common = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
    return np.prod(common.clip(0)) / max(np.prod(a[1] - a[0]), np.prod(b[1] - b[0]), 1e-12)


def repeated_decks(planes, span):
    """Recover thin paired faces on slender frames only with repeated footprint evidence."""
    xy = np.asarray(span[:2], float)
    r = max(span)
    if min(xy) <= 0 or r <= 0:
        return []
    # Candidate areas are already divided by the square of the longest axis.
    area = np.prod(xy / r)
    broad = [p for p in planes if p["axis"] == 2 and p["area"] >= 0.14 * area
             and np.all(np.diff(_box(p), axis=0)[0] >= 0.62 * xy)]
    pairs = []
    for upper in broad:
        if upper["sign"] != 1:
            continue
        below = [p for p in broad if p["sign"] == -1
                 and 0.003 * max(xy) < upper["center"] - p["center"] < 0.12 * min(xy)
                 and _overlap(_box(upper), _box(p)) >= 0.65]
        if not below:
            continue
        lower = max(below, key=lambda p: p["center"])
        pairs.append(dict(id=upper["id"], axis=2, start=lower["center"], end=upper["center"],
                          strength=upper["area"], lo=upper["lo"], hi=upper["hi"]))
    # A pair of faces on the same object is insufficient evidence of shelving.
    return [a for a in pairs if any(
        abs(a["end"] - b["end"]) > max(0.08 * max(xy), 2 * (a["end"] - a["start"]))
        and _overlap(_box(a), _box(b)) >= 0.65 for b in pairs
    )]


def primary_deck(layers, support, points, span):
    """Prefer a credible planned deck. Reject a sub-platform that strands most loads."""
    scale = max(span)
    footprint = np.prod(np.asarray(span[:2]) / scale)
    candidates = []
    for layer in layers:
        low, high = _box(layer)
        if layer["strength"] < 0.032 * footprint or np.any(high <= low):
            continue
        covers = sum(int(np.all(xy >= low - 0.01 * scale) and np.all(xy <= high + 0.01 * scale)
                         and top > layer["end"] + 0.005 * scale) for xy, top in points)
        if covers:
            score = covers * np.sqrt(layer["strength"])
            candidates.append((layer["id"] in support, score, layer))
    if not candidates:
        return None
    best = max(candidates, key=lambda c: c[1])
    planned = [c for c in candidates if c[0] and c[1] >= 0.45 * best[1]]
    return max(planned or [best], key=lambda c: c[1])[2]
