# Notices and release boundary

Copyright 2026 Kevin Yin.

The source under `solver/` and `benchmark/` is released under the Apache License 2.0. The report,
figures, methodology text, and result tables are released under Creative Commons
Attribution 4.0 International (`LICENSE-DOCS`).

This repository does not redistribute the OGC 2026 problem statement, organizer
checker, evaluation instances, participant correspondence, submission ZIP, or
compiled Linux extension. Those materials remain with their respective owners or
in the private evidence archive.

The solver expects the organizer-provided `utils` module when executed in the
competition environment. NumPy, SciPy, OR-Tools, threadpoolctl, pybind11,
setuptools, and other external dependencies retain their own licenses.

The files under `benchmark/` are an independent version of the problem, written from
the public description in the report. They contain no organizer code, instances or
checker, are not affiliated with or endorsed by the organizers, and produce scores
that cannot be compared with official results.

AI systems materially assisted literature synthesis, implementation, testing,
adversarial review, and documentation. Kevin Yin retained responsibility for
problem decomposition, architecture, experimental gates, evidence interpretation,
submission decisions, and the final public record.
