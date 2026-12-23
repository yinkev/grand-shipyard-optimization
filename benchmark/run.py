"""Runs a solver on fresh shipyards and scores it.

  python benchmark/run.py                                   the solver in this repo
  python benchmark/run.py --solver mine.py --seeds 101-106  yours, on yards nobody has seen

A solver is a Python file with  algorithm(prob_info, timelimit) -> solution.
It can check its own plans with  utils.check_feasibility(prob_info, solution).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate import SIZES, make_yard  # noqa: E402
from checker import check_feasibility  # noqa: E402

OURS = HERE.parent / "solver/final-release/myalgorithm.py"
CHILD = """
import importlib.util, json, sys
sys.path[:0] = [sys.argv[2].rsplit('/', 1)[0], sys.argv[1].rsplit('/', 1)[0]]
spec = importlib.util.spec_from_file_location('solver_under_test', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
json.dump(mod.algorithm(json.load(open(sys.argv[2])), float(sys.argv[3])), open(sys.argv[2] + '.out', 'w'))
"""


def solve(solver, yard, seconds):
    """Returns (report, seconds used). The solver runs in its own process and gets a copy of the yard."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "yard.json"
        path.write_text(json.dumps(yard))
        (Path(tmp) / "utils.py").write_text(f"import sys\nsys.path.append({str(HERE)!r})\nfrom checker import *  # noqa: F403\n")
        t = time.time()
        try:
            done = subprocess.run([sys.executable, "-c", CHILD, str(Path(solver).resolve()), str(path), str(seconds)],
                                  capture_output=True, text=True, timeout=seconds + 5, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        except subprocess.TimeoutExpired:
            return {"feasible": False, "objective": None, "error": "ran out of time"}, time.time() - t
        used = time.time() - t
        out = Path(str(path) + ".out")
        if not out.exists():
            return {"feasible": False, "objective": None, "error": (done.stderr.strip().splitlines() or ["crashed"])[-1]}, used
        solution = json.loads(out.read_text())
    report = check_feasibility(yard, solution)
    report["solution"] = solution
    return report, used


def seeds(text):
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", default=str(OURS))
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--size", choices=[*SIZES, "all"], default="all")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--csv")
    a = ap.parse_args()
    known = {}
    if (HERE / "baseline.csv").exists():
        known = {r["yard"]: float(r["this_repo"]) for r in csv.DictReader(open(HERE / "baseline.csv"))}
    rows, ratios = [], []
    print(f"{'yard':12s} {'score':>10s} {'late days':>10s} {'baseline':>10s} {'x baseline':>11s} {'time':>6s}")
    for size in SIZES if a.size == "all" else [a.size]:
        for s in seeds(a.seeds):
            yard = make_yard(s, size)
            rep, used = solve(a.solver, yard, a.seconds)
            base = known.get(yard["name"])
            if rep["feasible"]:
                ratio = (base + 1) / (rep["objective"] + 1) if base is not None else None
                print(f"{yard['name']:12s} {rep['objective']:10.0f} {rep['obj1']:10.0f} {base if base is not None else '-':>10} {f'{ratio:.2f}' if ratio else '-':>11s} {used:5.0f}s", flush=True)
            else:
                ratio = 0 if base is not None else None
                print(f"{yard['name']:12s}    INVALID  {rep['error']}", flush=True)
            if ratio is not None:
                ratios.append(ratio)
            rows.append([yard["name"], rep["objective"], rep.get("obj1"), round(used, 1)])
    if ratios:
        print(f"\naverage: {sum(ratios) / len(ratios):.2f} x baseline  (above 1 beats this repo, an invalid answer counts as 0)")
    if a.csv:
        csv.writer(open(a.csv, "w")).writerows([["yard", "score", "late_days", "seconds"], *rows])


if __name__ == "__main__":
    main()
