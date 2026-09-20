# Compiler

The scheduler, the memory planner, the cost models and the exact
port-realizability checker.

```
barrierflow/
  ir/          task graph, tensors, operations, lane configurations
  frontend/    workload construction
  analysis/    the exact checker; lifetime and port-pressure graph construction
  solver/      the alternating solver — CP-SAT schedule model, memory planner
  models/      block-RAM tile model, interconnect cost model, device targets
  backend/     RTL emission and the schedule/memory JSON
  experiments/ the workloads: linear, dense, Nystrom, multi-query, synthetic
  verify/      cross-checks between plan, emitted RTL and reports
  tests/       81 tests
scripts/
  generate_results.py   Tables I and II
  generate_rtl.py       regenerates every synthesis input in ../rtl/syn/
  scaling_study.py      the device-ceiling sweep
```

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest barrierflow/tests -q
.venv/bin/python scripts/generate_results.py
```

`generate_rtl.py` writes into the sibling `../rtl/` tree, so the RTL any Vivado
run measures is always the RTL the current planner emits — there is no second
place to keep it in step.

Internals, with a worked trace of one alternation:
[`../docs/SOLVER_INTERNALS.md`](../docs/SOLVER_INTERNALS.md).
