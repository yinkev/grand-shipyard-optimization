# Rules

A shipyard has a few rectangular bays. Large ship blocks arrive, stay while they're worked on, and leave. Decide where and when each one goes.

**For each block, choose**

- a bay, one of four quarter turns, and a whole-number position
- the day it enters and the day it leaves

**A plan is valid when**

1. No block enters before its release day, or leaves before its work is finished.
2. Every block stays inside its bay.
3. Blocks have one to three levels. Two blocks may share floor space only where no level collides.
4. The crane lifts straight up and lowers straight down. If part of a standing block is at or above the moving block's level in its path, the move is illegal.
5. On any day, departures happen before arrivals. Order within the day matters.

**The score is the sum of three things. Lower is better.**

| Part | Weight |
| --- | --- |
| Days late, added up over all blocks | 100 per day |
| Work spread unevenly across bays | 1 per unit |
| Blocks placed in bays they don't suit | 5 per point |

Each solver gets 60 seconds and four CPU cores per yard. One broken rule makes the whole answer invalid.

**Formats.** `generate.py` shows the input. The top of `checker.py` shows the output. `checker.py` is the final word on every rule.

This is an independent problem based on the public description in the report. It isn't affiliated with the OGC 2026 organizers, uses none of their files, and its scores can't be compared with official results.
