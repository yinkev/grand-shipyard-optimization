# Grand shipyard optimization

![The same shipyard run by two solvers. The simple one finishes 128 days late, this repo's solver 77.](figures/two-plans.gif)

Ship blocks arrive at a yard, get built, and leave. They have odd shapes, they overhang each other, and the crane can only lift one straight up. Put a block in the wrong place and another one behind it ships late. Above, both sides have the same 110 blocks and the same due dates. Red means late.

This repo has two things:

- **A solver.** I built it for the OGC 2026 Grand Shipyard Challenge by directing AI agents. The organizers ran ten versions on the same six hidden problems, and **60/60** answers were valid.
- **[A benchmark](benchmark/RULES.md).** It makes as many new shipyards as you want, checks every rule, and scores any solver against this one.

## Try to beat it

```bash
python benchmark/run.py --solver mine/solver.py --seeds 1-3
```

Lower is better. You get 60 seconds and four CPU cores per yard, and one broken rule makes the whole answer invalid.

| Yard | Blocks | Simple solver | **This repo** | Days late |
| --- | ---: | ---: | ---: | ---: |
| small-1 | 40 | 536 | **30** | 4 → 0 |
| small-2 | 40 | 3,374 | **2,080** | 31 → 16 |
| small-3 | 40 | 1,530 | **227** | 11 → 0 |
| medium-1 | 110 | 8,588 | **6,170** | 76 → 54 |
| medium-2 | 110 | 14,166 | **8,850** | 128 → 77 |
| medium-3 | 110 | 10,711 | **7,140** | 98 → 64 |
| large-1 | 260 | 63,643 | **58,081** | 606 → 552 |
| large-2 | 260 | 101,087 | **90,259** | 982 → 874 |
| large-3 | 260 | 35,224 | **24,787** | 325 → 219 |

I don't know how low these can go.

**Want an AI agent to try?** [TASK.md](benchmark/TASK.md) is a prompt you can paste into Codex. The agent tunes on any yards it likes, writes down the score it expects, and then gets graded on yards it has never seen.

<details>
<summary>How these scores were measured</summary>

The simple solver places blocks in due-date order at the first free spot, and takes 1 to 5 seconds. This repo's solver was built for four cores. I measured it on a two-core machine, with its four workers sharing the cores for 120 seconds instead of 60. Scores can change between runs and machines, so grade both solvers on the same computer. With only two cores, this repo's solver uses a weaker mode and can lose to the simple one on large yards.

The benchmark is my own version of the problem. It uses none of the organizers' files, and its scores can't be compared with official ones.
</details>

## What looked right and wasn't

The useful part of this project was finding out which good-looking results were false.

| It looked like | What was true | How I found out |
| --- | --- | --- |
| A schedule with very few late days | The blocks couldn't physically be placed that way | Rebuilding the whole plan, crane moves included |
| An early-entry idea that worked | The result couldn't be reproduced from its saved files | Requiring a save, a reload and a fresh check |
| A version that did well on the practice problems | It got worse on three of the six hidden ones | The organizers' evaluation |
| Faster geometry code | Several speedups never led to a better answer | Judging whole runs, not the function alone |
| A fourth worker | It took CPU time from the one that mattered | Comparing under the same time limit |

## How the solver works

It looks at how crowded the yard is, then runs several different searches at once. Each one saves a plan only if it is complete and better than the last. The **final solver** returns the best plan that passes the checker. It holds back some time at the end so a late failure can't cost it a good plan.

| Yard | Searches running at once |
| --- | --- |
| Under 250 blocks, or not crowded | One on two cores that keeps a valid plan at all times, one that plans dates first, one that repairs dates and positions together |
| 250 blocks or more, and crowded | Four on one core each: a direct builder, dates first, repair, and one that moves groups of blocks in space and time |

**[Read the 13-page report](report/technical-retrospective.pdf)** for the full design, the experiments, and what failed.

## Official results

| Measure | Result |
| --- | --- |
| Versions evaluated | 10 |
| Valid answers on hidden problems | **60/60** |
| Sum of the six raw scores, first version | 91,216,059 |
| Sum of the six raw scores, last version | 65,387,303 (28.3% lower) |

Valid means no rule was broken. It doesn't mean optimal, and the sum isn't the competition's own score. Every row is in [`results/official-evaluation-history.csv`](results/official-evaluation-history.csv), copied from the organizers' result emails.

## Set it up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cd solver/native-kernel
python setup.py build_ext --inplace
python setup.py build_ext --build-lib ../build
cd ../..
pytest -q
python benchmark/run.py --size small --seeds 1
```

The `setup.py` lines compile the C++ geometry code. The solver also runs without it, but slower.

| Folder | What's in it |
| --- | --- |
| `benchmark/` | Yard generator, checker, simple solver, scores, rules |
| `solver/final-release/` | The Python source I submitted, unchanged |
| `solver/native-kernel/` | The C++ geometry code |
| `report/` | The report and its sources |
| `results/` | Official results |
| `methodology/` | [How experiments were run and reviewed](methodology/research-and-validation-process.md) |
| `reproducibility/` | File hashes and [what isn't published](reproducibility/release-boundary.md) |

## Who did what

I chose how to break the problem down, which ideas to test, what counted as proof, what to submit, and when to stop. The work was heavily **AI-assisted**: agents did much of the reading, coding, testing, reviewing and writing. Agents agreeing with each other never counted as evidence. The checker and the measured runs did.

The final solver is `Candidate 23` in my private history, frozen at commit `731b3ca9a59c898f4b097e95b75f43336ccb55ee`.

Kevin Yin. Code is Apache 2.0. The report, figures and tables are CC BY 4.0.
