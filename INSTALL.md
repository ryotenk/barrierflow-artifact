# Environment

## Compiler (required)

Linux, Python **3.10 or newer**.

```bash
cd compiler
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest barrierflow/tests -q
```

81 tests, **about 17 minutes** on one core — several exercise the CP-SAT model
and the memory-plan search end to end rather than stubbing them.

Dependencies are `numpy>=2.0`, `networkx>=3.0`, `ortools>=9.0` (CP-SAT) and
`pytest>=8.0`. Nothing else is needed to reproduce the analytical results of
Tables I and II, the exact port-realizability checker, or the cost-model
predictions.

## Compiler cost (Table III)

```bash
taskset -c 0 .venv/bin/python scripts/measure_compiler_cost.py \
        --json results/compiler_cost.json
```

Wraps `CpSolver.Solve` for the duration of the run to count calls, accumulate
CP-SAT time and record the largest model built; nothing in the library is
modified. Run it pinned to **one core** — CP-SAT is already pinned to a single
seeded worker inside the solver, so that column is reproducible, but the
wall-time column measures the machine if you let it spread. About 20 minutes
for all six designs.

## Simulation (optional)

**Verilator** for the pool testbenches and the cycle-accurate replay:

```bash
cd rtl && tb/run_verilator.sh <path-to-verilator>     # 32 configurations
cd cycle_replay && python gen_trace.py <design> && ./run_replay.sh <design>
```

## Synthesis (optional)

**Vivado 2024.1**, target `xc7a100tcsg324-1`, 10 ns constraint, out-of-context
per pool. Reproduces Table IV.

```bash
cd compiler && python scripts/generate_rtl.py      # regenerate rtl/syn/
cd ../rtl && python syn/preflight.py               # run before any Vivado batch
vivado -mode batch -source syn/run_sim.tcl
python syn/parse_utilization.py syn/predictions_<design>.json syn/reports
```

**Vitis HLS 2024.1**, same part and clock. Reproduces Table V. See
`baselines/vitis_hls/` and `docs/HLS_BASELINE.md`.

`baselines/vitis_hls/check_dataflow.py` models the Vitis HLS
`[HLS 200-779]` single-reader/single-writer rule and needs **no vendor tool** —
it preprocesses with `g++` and runs standalone.

## Reproducing without any vendor tool

Every table in the paper can be checked against the shipped raw reports:

- Table IV → `results/designs/reports/` against `results/designs/predictions_*.json`
- §V-C, §V-E → `results/router_sweep/` and `docs/EXPERIMENTS.md` §6.4, §7
- Table V → `baselines/vitis_hls/linear_results.json`, `probe_results.json`
