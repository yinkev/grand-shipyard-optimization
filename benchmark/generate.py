"""Makes a new shipyard from a seed. The same seed always gives the same yard."""
from __future__ import annotations

import argparse
import json
import random

SIZES = {"small": (3, 40), "medium": (4, 110), "large": (5, 260)}


def _polygon(rng, w, h):
    """A ship block outline: a rectangle with cut corners, an L, or a taper."""
    kind = rng.random()
    if kind < 0.30:
        return [(0, 0), (w, 0), (w, h), (0, h)]
    if kind < 0.62:
        c = rng.randint(1, max(1, min(w, h) // 2))
        return [(0, 0), (w - c, 0), (w, c), (w, h), (0, h)]
    if kind < 0.82 and w > 3 and h > 3:
        cx, cy = rng.randint(2, w - 2), rng.randint(2, h - 2)
        return [(0, 0), (w, 0), (w, cy), (cx, cy), (cx, h), (0, h)]
    c = rng.randint(1, max(1, w // 3))
    return [(0, 0), (w, 0), (w - c, h), (c, h)] if w - 2 * c >= 1 else [(0, 0), (w, 0), (w, h), (0, h)]


def _block_layers(rng):
    w, h = rng.randint(4, 11), rng.randint(3, 8)
    layers = [_polygon(rng, w, h)]
    for _ in range(rng.choice([0, 1, 1, 2])):
        uw, uh = max(2, round(w * rng.uniform(0.45, 1.15))), max(2, round(h * rng.uniform(0.45, 1.15)))
        dx, dy = rng.randint(-1, max(0, w - uw + 1)), rng.randint(-1, max(0, h - uh + 1))
        layers.append([(x + dx, y + dy) for x, y in _polygon(rng, uw, uh)])
    return layers


def _turns(layers):
    out, cur = [], layers
    for _ in range(4):
        x0, y0 = min(x for l in cur for x, _ in l), min(y for l in cur for _, y in l)
        out.append({"layers": [[[x - x0, y - y0] for x, y in l] for l in cur]})
        cur = [[(-y, x) for x, y in l] for l in cur]
    return out


def _area(poly):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))) / 2


def make_yard(seed, size="medium"):
    rng = random.Random(f"open-yard-1:{size}:{seed}")
    m, n = SIZES[size]
    bays = [{"width": rng.randint(26, 44), "height": rng.randint(14, 22)} for _ in range(m)]
    floor = sum(b["width"] * b["height"] for b in bays)
    draft = []
    for _ in range(n):
        layers = _block_layers(rng)
        days = rng.randint(4, 16)
        draft.append((layers, days, max(_area(l) for l in layers)))
    pressure = rng.uniform(0.62, 0.86)                      # share of floor space the work needs
    horizon = sum(days * area for _, days, area in draft) / (floor * pressure)
    blocks = []
    for layers, days, area in draft:
        release = rng.randint(0, max(1, round(horizon - days)))
        blocks.append({
            "release_time": release, "processing_time": days,
            "due_date": release + days + rng.randint(1, 7),
            "workload": round(area * days / 10, 1),
            "bay_preferences": [rng.randint(0, 10) for _ in bays],
            "shape": _turns(layers),
        })
    return {"name": f"{size}-{seed}", "bays": bays, "blocks": blocks, "weights": {"w1": 100, "w2": 1, "w3": 5}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--size", choices=SIZES, default="medium")
    ap.add_argument("--out", default="yard.json")
    a = ap.parse_args()
    json.dump(make_yard(a.seed, a.size), open(a.out, "w"))
    print("wrote", a.out)
