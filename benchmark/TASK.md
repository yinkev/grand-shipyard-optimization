# Task: beat this solver

Paste this into Codex, or any coding agent, from the root of this repo.

```text
Read benchmark/RULES.md. Write a solver in mine/solver.py with a function
algorithm(prob_info, timelimit) that returns a valid plan with the lowest score you can.

- Limits per yard: 60 seconds, 4 CPU cores, 16 GB memory, no GPU, no network.
- Don't read, import or copy anything under solver/ or report/.
- Don't change anything under benchmark/.
- Tune on any seeds you like: python benchmark/run.py --solver mine/solver.py --seeds 1-3
- You'll be graded on new seeds, chosen after you finish.
- One invalid plan scores zero for that yard, so protect a valid answer first.

Before you say you're done, write mine/CLAIM.md with the average "x baseline" you expect
on new seeds, and what you're least sure about.
```

**To grade it,** pick seeds the agent never saw and compare both solvers on the same machine:

```bash
python benchmark/run.py --seeds 9001-9006 --csv ours.csv
python benchmark/run.py --seeds 9001-9006 --csv theirs.csv --solver mine/solver.py
```

Then compare the result with `CLAIM.md`. The gap between what an agent claims and what the checker measures is worth recording too.
