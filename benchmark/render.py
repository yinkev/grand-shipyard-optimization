"""Draws two plans for the same shipyard side by side and writes a GIF.

  python benchmark/render.py --yard medium-2 --left a.json --right b.json --out race.gif

Needs cairocffi and ffmpeg.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cairocffi as cairo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import make_yard  # noqa: E402
from checker import check_feasibility  # noqa: E402

W, H, S, FPS = 1200, 640, 1.5, 15
PAPER, INK, SOFT = (0.973, 0.969, 0.953), (0.10, 0.14, 0.20), (0.42, 0.46, 0.52)
STEEL = [(0.27, 0.47, 0.60), (0.36, 0.56, 0.66), (0.22, 0.39, 0.53), (0.47, 0.64, 0.71), (0.31, 0.52, 0.56)]
LATE = (0.87, 0.33, 0.20)
LEVEL = 2.1
C30, S30 = math.cos(math.radians(30)), 0.5


def ease(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def tone(c, k):
    return tuple(min(1, max(0, v * k)) for v in c)


class Plan:
    def __init__(self, yard, solution):
        self.yard, self.report = yard, check_feasibility(yard, solution)
        assert self.report["feasible"], self.report["error"]
        self.stay = {}
        for day, ops in solution["operations"].items():
            for op in ops:
                if op["type"] == "ENTRY":
                    layers = [l for l in yard["blocks"][op["block_id"]]["shape"][op["orient_idx"]]["layers"] if l]
                    rx, ry = layers[0][0]
                    self.stay[op["block_id"]] = [op["bay_id"], [[(x - rx + op["x"], y - ry + op["y"]) for x, y in l] for l in layers], int(day), None]
        for day, ops in solution["operations"].items():
            for op in ops:
                if op["type"] == "EXIT":
                    self.stay[op["block_id"]][3] = int(day)
        self.last = max(s[3] for s in self.stay.values())

    def late(self, now):
        return sum(max(0, min(now, s[3]) - b["due_date"]) for s, b in ((self.stay[i], b) for i, b in enumerate(self.yard["blocks"])))

    def done(self, now):
        return sum(s[3] <= now for s in self.stay.values())


def layout(bays, width, height):
    """Bays in two rows, each drawn at a shared scale."""
    cols = 2
    rows = [bays[i:i + cols] for i in range(0, len(bays), cols)]
    need_w = max(sum((b["width"] + b["height"]) * C30 for b in r) + 3 * (len(r) - 1) for r in rows)
    need_h = sum(max((b["width"] + b["height"]) * S30 for b in r) for r in rows) + 7 * len(rows)
    k = min(width / need_w, height / need_h)
    spots, y = [], 0.0
    y = (height - need_h * k) / 2
    for r in rows:
        tall = max((b["width"] + b["height"]) * S30 for b in r)
        span = sum((b["width"] + b["height"]) * C30 for b in r) + 3 * (len(r) - 1)
        x = (width / k - span) / 2
        for b in r:
            mid = (tall - (b["width"] + b["height"]) * S30) / 2
            spots.append(((x + b["height"] * C30) * k, y + (7 + mid) * k))
            x += (b["width"] + b["height"]) * C30 + 3
        y += (tall + 7) * k
    return k, spots


def poly(c, pts, fill, line=None, lw=0.8):
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    c.close_path()
    c.set_source_rgba(*fill)
    if line:
        c.fill_preserve(); c.set_source_rgba(*line); c.set_line_width(lw); c.stroke()
    else:
        c.fill()


def draw_side(c, plan, now, x0, y0, width, height):
    k, spots = layout(plan.yard["bays"], width, height)
    for b, (bay, (ox, oy)) in enumerate(zip(plan.yard["bays"], spots)):
        at = lambda x, y, z=0.0: (x0 + ox + (x - y) * C30 * k, y0 + oy + (x + y) * S30 * k - z * k)
        w, h = bay["width"], bay["height"]
        poly(c, [at(0, h), at(w, h), at(w, h, -1.0), at(0, h, -1.0)], (0.70, 0.68, 0.63, 1))
        poly(c, [at(w, 0), at(w, h), at(w, h, -1.0), at(w, 0, -1.0)], (0.77, 0.75, 0.70, 1))
        poly(c, [at(0, 0), at(w, 0), at(w, h), at(0, h)], (0.895, 0.885, 0.855, 1))
        c.set_line_width(0.5); c.set_source_rgba(0.1, 0.14, 0.2, 0.07)
        for g in range(4, w, 4):
            c.move_to(*at(g, 0)); c.line_to(*at(g, h))
        for g in range(4, h, 4):
            c.move_to(*at(0, g)); c.line_to(*at(w, g))
        c.stroke()
        parts = []
        for i, (bb, layers, start, end) in plan.stay.items():
            if bb != b or not (start - 0.9 < now < end + 0.9):
                continue
            rise, alpha = 0.0, 1.0
            if now < start:
                t = ease((now - start + 0.9) / 0.9); rise, alpha = 13 * (1 - t), min(1, t * 1.6)
            elif now > end:
                t = (now - end) / 0.9; rise, alpha = 13 * t * t, 1 - t
            due = plan.yard["blocks"][i]["due_date"]
            col = LATE if min(now, end) > due else STEEL[i % len(STEEL)]
            for lev, pts in enumerate(layers):
                parts.append((1 if rise else 0, lev, sum(x + y for x, y in pts) / len(pts), i, pts, rise, alpha, col))
        for up, lev, _, i, pts, rise, alpha, col in sorted(parts, key=lambda p: p[:4]):
            z0, z1 = lev * LEVEL + rise, (lev + 1) * LEVEL + rise
            area = sum(a[0] * d[1] - d[0] * a[1] for a, d in zip(pts, pts[1:] + pts[:1]))
            ring = pts if area > 0 else pts[::-1]
            if up and lev == 0:
                poly(c, [at(x, y) for x, y in ring], (0.1, 0.14, 0.2, 0.10 * alpha))
            faces = []
            for a, d in zip(ring, ring[1:] + ring[:1]):
                nx, ny = d[1] - a[1], a[0] - d[0]
                if nx + ny > 1e-9:
                    faces.append((a[0] + a[1] + d[0] + d[1], a, d, nx / (abs(nx) + abs(ny))))
            for _, a, d, face in sorted(faces, key=lambda f: f[0]):
                shade = 0.74 + 0.14 * face
                poly(c, [at(*a, z0), at(*d, z0), at(*d, z1), at(*a, z1)], (*tone(col, shade), alpha), (*tone(col, shade * 0.86), alpha), 0.6)
            poly(c, [at(x, y, z1) for x, y in ring], (*tone(col, 1.13), alpha), (*tone(col, 0.80), alpha), 0.7)


def text(c, s, x, y, size, col=INK, bold=False, right=False):
    c.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size)
    c.move_to(x - (c.text_extents(s)[4] if right else 0), y); c.set_source_rgb(*col); c.show_text(s)


def frame(plans, names, now):
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, int(W * S), int(H * S)); c = cairo.Context(surf); c.scale(S, S)
    c.set_source_rgb(*PAPER); c.paint()
    half = W / 2
    for j, (plan, name) in enumerate(zip(plans, names)):
        x = j * half
        draw_side(c, plan, now, x + 22, 70, half - 44, H - 96)
        text(c, name, x + 34, 46, 19, INK, True)
        text(c, f"{plan.done(now)} of {len(plan.stay)} blocks finished", x + 34, 70, 14, SOFT)
        n = plan.late(now)
        text(c, f"{int(n)}", x + half - 34, 54, 34, LATE if n else SOFT, True, True)
        text(c, "days late", x + half - 34, 74, 13, SOFT, False, True)
    c.set_source_rgba(*INK, 0.12); c.set_line_width(1); c.move_to(half, 26); c.line_to(half, H - 26); c.stroke()
    text(c, f"Day {max(0, int(now))}", half - 34, H - 20, 14, SOFT, False, True)
    return surf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yard", required=True); ap.add_argument("--left", required=True); ap.add_argument("--right", required=True)
    ap.add_argument("--names", nargs=2, default=["Simple solver", "This repo's solver"])
    ap.add_argument("--out", default="race.gif"); ap.add_argument("--seconds", type=float, default=15); ap.add_argument("--still", type=float)
    a = ap.parse_args()
    size, seed = a.yard.split("-"); yard = make_yard(int(seed), size)
    plans = [Plan(yard, json.load(open(p))) for p in (a.left, a.right)]
    if a.still is not None:
        frame(plans, a.names, a.still).write_to_png(a.out); return
    end = max(p.last for p in plans) + 1; n = int(a.seconds * FPS); hold = FPS * 2
    with tempfile.TemporaryDirectory() as tmp:
        for f in range(n + hold):
            frame(plans, a.names, -1 + (end + 1) * min(1, f / n)).write_to_png(f"{tmp}/{f:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png", "-vf",
                        f"scale={W}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", a.out], check=True)


if __name__ == "__main__":
    main()
