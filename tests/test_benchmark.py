"""The open checker must accept honest plans and catch each way of breaking the rules."""
from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("shapely")
pytest.importorskip("scipy")
YARD = Path(__file__).resolve().parents[1] / "benchmark"


def load(name):
    spec = importlib.util.spec_from_file_location(f"benchmark_{name}", YARD / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


checker, maker, greedy = load("checker"), load("generate"), load("greedy")


@pytest.fixture(scope="module")
def solved():
    yard = maker.make_yard(5, "small")
    return yard, greedy.algorithm(copy.deepcopy(yard))


def test_same_seed_same_yard():
    assert maker.make_yard(7, "small") == maker.make_yard(7, "small") != maker.make_yard(8, "small")


@pytest.mark.parametrize("seed", range(20, 26))
def test_simple_solver_is_valid(seed):
    yard = maker.make_yard(seed, "small")
    report = checker.check_feasibility(yard, greedy.algorithm(copy.deepcopy(yard)))
    assert report["feasible"], report["error"]


def edit(solution, change):
    s = copy.deepcopy(solution)
    change(s["operations"])
    return s


def first(ops, kind):
    return next((d, o) for d in sorted(ops, key=int) for o in ops[d] if o["type"] == kind)


def test_rejects_leaving_early(solved):
    yard, sol = solved

    def change(ops):
        day, op = first(ops, "EXIT")
        ops[day].remove(op)
        ops.setdefault(str(int(day) - 1), []).insert(0, op)
    assert not checker.check_feasibility(yard, edit(sol, change))["feasible"]


def test_rejects_block_outside_bay(solved):
    yard, sol = solved
    bad = edit(sol, lambda ops: first(ops, "ENTRY")[1].update(x=500))
    assert "sticks out" in checker.check_feasibility(yard, bad)["error"]


def test_rejects_missing_block(solved):
    yard, sol = solved

    def change(ops):
        last = max(ops, key=int)
        ops[last].pop()
    assert "never leave" in checker.check_feasibility(yard, edit(sol, change))["error"]


def test_rejects_early_arrival(solved):
    yard, sol = solved

    def change(ops):
        day, op = first(ops, "ENTRY")
        ops[day].remove(op)
        ops["-1"] = [op]
    assert "before it is released" in checker.check_feasibility(yard, edit(sol, change))["error"]


def two_blocks(low, high):
    """Block 0 stands in the bay. Block 1 arrives next to it. Shapes are (x0, y0, x1, y1) per level."""
    box = lambda r: [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]
    make = lambda levels: {"release_time": 0, "processing_time": 2, "due_date": 9, "workload": 1,
                           "bay_preferences": [1], "shape": [{"layers": [box(r) for r in levels]}]}
    return {"bays": [{"width": 20, "height": 10}], "blocks": [make(low), make(high)], "weights": {"w1": 1, "w2": 1, "w3": 1}}


def plan(x1, first_out=5, second_out=5):
    ops = {"0": [dict(type="ENTRY", block_id=0, bay_id=0, x=0, y=0, orient_idx=0)],
           "1": [dict(type="ENTRY", block_id=1, bay_id=0, x=x1, y=0, orient_idx=0)]}
    for day, i in sorted([(first_out, 0), (second_out, 1)], key=lambda t: (t[0], -t[1])):
        ops.setdefault(str(day), []).append(dict(type="EXIT", block_id=i, bay_id=0))
    return {"operations": ops}


def test_crane_rule_blocks_moves_under_an_overhang():
    # Block 0 is 4 wide on the floor and 8 wide above, so it overhangs x = 4 to 8.
    yard = two_blocks(low=[(0, 0, 4, 4), (0, 0, 8, 4)], high=[(0, 0, 3, 4)])
    assert "crane's way" in checker.check_feasibility(yard, plan(x1=4))["error"]
    assert checker.check_feasibility(yard, plan(x1=8))["feasible"]


def test_crane_rule_allows_parking_an_overhang_over_a_low_block():
    # The low block is already there. The overhanging one is lowered above it, and must leave first.
    yard = two_blocks(low=[(0, 0, 3, 4)], high=[(3, 0, 7, 4), (0, 0, 7, 4)])
    assert checker.check_feasibility(yard, plan(x1=3, first_out=6, second_out=5))["feasible"]
    assert "crane's way" in checker.check_feasibility(yard, plan(x1=3, first_out=5, second_out=6))["error"]
