"""Independent checker for the open shipyard problem.

Written from the rules in RULES.md. It contains no code from the OGC 2026
organizers and its scores are not comparable with official results.

A solution is {"operations": {"<day>": [op, ...]}} where each op is
  {"type": "ENTRY", "block_id", "bay_id", "x", "y", "orient_idx"} or
  {"type": "EXIT",  "block_id", "bay_id"}.
The checker replays the operations in order and stops at the first broken rule.
"""
from __future__ import annotations

import math

from shapely.affinity import translate
from shapely.geometry import Polygon

EPS = 1e-6
_SHAPES: dict = {}


def _layers(shape):
    """Polygons for each level, moved so the first corner of level 0 sits at (0, 0)."""
    key = repr(shape["layers"])
    if key not in _SHAPES:
        layers = [layer for layer in shape["layers"] if layer]
        rx, ry = layers[0][0]
        _SHAPES[key] = [Polygon([(vx - rx, vy - ry) for vx, vy in layer]) for layer in layers]
    return _SHAPES[key]


def _overlap(p, q):
    a, b = p.bounds, q.bounds
    if a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]:
        return False
    return p.intersection(q).area > EPS


def _crane_blocked(moving, standing):
    """The crane lifts straight up, so level k of the moving block must be clear of
    every level j >= k of a block that is still standing in the bay."""
    return any(_overlap(moving[k], standing[j])
               for k in range(len(moving)) for j in range(k, len(standing)))


def check_feasibility(prob, solution):
    bays, blocks = prob["bays"], prob["blocks"]
    fail = lambda why: {"feasible": False, "objective": None, "error": why}
    standing = [dict() for _ in bays]
    entry, exit_, bay_of = {}, {}, {}
    try:
        days = sorted((int(d), ops) for d, ops in solution["operations"].items())
    except Exception as exc:
        return fail(f"unreadable solution: {exc}")
    for day, ops in days:
        entered_today = False
        for op in ops:
            i, b = int(op["block_id"]), int(op["bay_id"])
            if not (0 <= i < len(blocks) and 0 <= b < len(bays)):
                return fail(f"day {day}: unknown block {i} or bay {b}")
            if op["type"] == "EXIT":
                if entered_today:
                    return fail(f"day {day}: block {i} leaves after an arrival on the same day")
                if i not in standing[b]:
                    return fail(f"day {day}: block {i} is not in bay {b}")
                moving = standing[b].pop(i)
                if day - entry[i] < blocks[i]["processing_time"] - EPS:
                    return fail(f"block {i} leaves before its work is finished")
                exit_[i] = day
            elif op["type"] == "ENTRY":
                entered_today = True
                if i in entry:
                    return fail(f"block {i} enters twice")
                if day < blocks[i]["release_time"] - EPS:
                    return fail(f"block {i} enters before it is released")
                x, y = op["x"], op["y"]
                if x != int(x) or y != int(y):
                    return fail(f"block {i} is not on a whole-number position")
                moving = [translate(p, x, y) for p in _layers(blocks[i]["shape"][int(op["orient_idx"])])]
                if any(p.bounds[0] < -EPS or p.bounds[1] < -EPS or p.bounds[2] > bays[b]["width"] + EPS
                       or p.bounds[3] > bays[b]["height"] + EPS for p in moving):
                    return fail(f"block {i} sticks out of bay {b}")
                entry[i], bay_of[i] = day, b
            else:
                return fail(f"unknown operation {op['type']}")
            for other, placed in standing[b].items():
                if _crane_blocked(moving, placed):
                    return fail(f"day {day}: block {other} is in the crane's way of block {i}")
            if op["type"] == "ENTRY":
                standing[b][i] = moving
    if len(exit_) != len(blocks):
        return fail(f"{len(blocks) - len(exit_)} blocks never leave")
    return dict(feasible=True, error=None, **score(prob, exit_, bay_of))


def score(prob, exit_, bay_of):
    bays, blocks, w = prob["bays"], prob["blocks"], prob["weights"]
    late = sum(max(0.0, exit_[i] - blk["due_date"]) for i, blk in enumerate(blocks))
    area = [b["width"] * b["height"] for b in bays]
    load = [0.0] * len(bays)
    for i, blk in enumerate(blocks):
        load[bay_of[i]] += blk["workload"]
    level = [sum(area) / len(area) / a * l for a, l in zip(area, load)]
    uneven = math.floor(max(level) - min(level))
    pref = sum(max(blk["bay_preferences"]) - blk["bay_preferences"][bay_of[i]] for i, blk in enumerate(blocks))
    return {"objective": w["w1"] * late + w["w2"] * uneven + w["w3"] * pref, "obj1": late, "obj2": uneven, "obj3": pref}
