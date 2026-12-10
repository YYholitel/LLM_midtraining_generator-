# Reasoning Core source

This source uses the open-source [Reasoning Core](https://github.com/sileod/reasoning-core)
0.5.0 package. It covers two CPU-only, non-calculus task domains:

- graph_pathfinding: weighted directed shortest paths;
- finite_automaton_execution: nondeterministic finite-automaton execution.

The training candidate file contains 500 tasks per domain. The permanent
cross-domain holdout contains 250 tasks per domain, uses separate fixed seeds,
and is checked against the training candidates and the 241-task frozen math
evaluation set by structural template hash. A rerun refuses to replace an
existing holdout if its records change. M24 remains deferred until its source
file is available.

Install the package locally from the project root:

```powershell
python -m pip install --target sources/.deps --no-cache-dir "reasoning-core[gen]==0.5.0"
```

Generate and self-check both splits:

```powershell
python -B sources/opening_core_adapter.py
```

The adapter calls each native task's generator, renderer, and scorer. It
bypasses only Reasoning Core's generate_example timeout wrapper, which uses
SIGALRM and cannot run on Windows. The exported records contain neither
answers nor solver traces.
