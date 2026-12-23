"""A deliberately simple solver: earliest due date first, first free spot, no stacking.

It shows how far a sensible first attempt gets.
"""
import math

import numpy as np
from scipy.signal import fftconvolve


def _footprint(shape):
    """Every grid cell the block touches at any level, plus its offset from the reference corner."""
    layers = [l for l in shape["layers"] if l]
    rx, ry = layers[0][0]
    xs, ys = [x - rx for l in layers for x, _ in l], [y - ry for l in layers for _, y in l]
    x0, y0 = math.floor(min(xs)), math.floor(min(ys))
    return np.ones((math.ceil(max(ys)) - y0, math.ceil(max(xs)) - x0), np.float32), x0, y0


def algorithm(prob_info, timelimit=60):
    bays, blocks = prob_info["bays"], prob_info["blocks"]
    turns = [[_footprint(s) for s in b["shape"]] for b in blocks]
    waiting = sorted(range(len(blocks)), key=lambda i: (blocks[i]["due_date"], i))
    yard = [np.zeros((b["height"], b["width"]), np.float32) for b in bays]
    leaving, ops, day = {}, {}, 0
    while waiting or leaving:
        today = []
        for i, b, r, c, h, w in leaving.pop(day, []):
            yard[b][r:r + h, c:c + w] = 0
            today.append({"type": "EXIT", "block_id": i, "bay_id": b})
        for i in [i for i in waiting if blocks[i]["release_time"] <= day]:
            spot = None
            for b in sorted(range(len(bays)), key=lambda j: -blocks[i]["bay_preferences"][j]):
                for o, (mask, x0, y0) in enumerate(turns[i]):
                    h, w = mask.shape
                    if h > yard[b].shape[0] or w > yard[b].shape[1]:
                        continue
                    free = np.argwhere(fftconvolve(yard[b], mask, mode="valid") < 0.5)
                    if len(free):
                        spot = (b, o, int(free[0][0]), int(free[0][1]), h, w, x0, y0)
                        break
                if spot:
                    break
            if spot:
                b, o, r, c, h, w, x0, y0 = spot
                yard[b][r:r + h, c:c + w] = 1
                today.append({"type": "ENTRY", "block_id": i, "bay_id": b, "x": c - x0, "y": r - y0, "orient_idx": o})
                leaving.setdefault(day + math.ceil(blocks[i]["processing_time"]), []).append((i, b, r, c, h, w))
                waiting.remove(i)
        if today:
            ops[str(day)] = today
        day += 1
    return {"operations": ops}
