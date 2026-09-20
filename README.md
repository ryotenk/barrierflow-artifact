# BarrierFlow — artifact

Artifact for *BarrierFlow: Port-Realizable Scheduling and Memory Synthesis for
FPGA Attention Accelerators*.

This repository contains the compiler, the RTL backend, the verification
harnesses, the baseline comparisons, and the raw synthesis reports behind every
number in the paper.

---

## Scope

BarrierFlow synthesizes and evaluates the **memory subsystem** and the routing
and control it generates. Compute datapaths are represented by timing and
throughput models and are **not built**. Every LUT, DSP and BRAM figure in the
paper and in this repository is the memory system's.

This is stated in the paper's Scope note and Limitations section, and it is
restated here because it determines what the artifact can and cannot
demonstrate: it will reproduce memory-system area, timing and port legality,
not whole-accelerator throughput.

---

## Layout

```
compiler/            the compiler: scheduler, memory planner, cost models, exact checker
rtl/                 RTL backend — hand-written pool/router modules, generated harnesses,
                     and in rtl/results/ the calibration sweeps the cost model was fitted on
cycle_replay/        per-cycle request replay of compiler traffic through synthesized RTL
baselines/
  vitis_hls/         Vitis HLS comparison: sources, 14 pragma variants, parsed results
  hida/              HIDA source excerpts + provenance
  stream_hls/        Stream-HLS source excerpts + provenance
results/
  designs/           raw reports for the six designs of Table IV (held out of the fit)
  router_sweep/      the 66-geometry crossbar-vs-rotation sweep
docs/
  EXPERIMENTS.md     full experimental record, organised by research question
  HLS_BASELINE.md    HLS methodology, and what the comparison does not claim
  SOLVER_INTERNALS.md  the alternating solver in detail, with a worked trace
  PRIMER.md          background for readers new to the problem
INSTALL.md           environment and tool versions
LICENSE              Apache License 2.0
THIRD_PARTY.md       licensing of the third-party source excerpts
```

---

## Claim → evidence

| Paper | Claim | Evidence |
|---|---|---|
| §II-B, Table I | 8.9–13.8% of DAG-legal cycles are not port-realizable | `docs/EXPERIMENTS.md` §4; exact checker in `compiler/barrierflow/analysis/` |
| Table II | Per-tensor heuristics strictly dominated: 1.2–2.9× BRAM, still illegal | `docs/EXPERIMENTS.md` §4 |
| §V-B | Lifetime aliasing recovers 16,576 of 45,376 words (36.5%) | `docs/EXPERIMENTS.md` §4.5 |
| §V-C | Block-RAM tile model exact on 11/11 pools, zero delta | `results/designs/predictions_*.json` against `results/designs/reports/*.util.rpt` |
| §V-C | Interconnect model: 2.9% median absolute error, 11 held-out pools | `docs/EXPERIMENTS.md` §6.4; `results/router_sweep/` |
| §V-E | 66 router geometries; rotation 0.35× median LUTs, 0.17× for B≥8, n≥16 | `results/router_sweep/` |
| Table III | Compiler cost: CP-SAT negligible, >99.7% of wall time is memory-plan search | `compiler/results/compiler_cost.json`; regenerate with `compiler/scripts/measure_compiler_cost.py`. Structural columns reproduce Table III exactly; timing is machine-dependent — see the file's provenance note |
| Table IV | Six designs post-place-and-route, all meeting 100 MHz | `results/designs/reports/`; `docs/EXPERIMENTS.md` §7.1–7.2 |
| §V-G | All 11 pools of all 6 designs pass cycle-accurate replay | `cycle_replay/` |
| §V-H, Table V | Vitis HLS head-to-head, 14 variants | `baselines/vitis_hls/`, `docs/HLS_BASELINE.md` |
| §VI, footnote 1 | HIDA and Stream-HLS source-level findings | `baselines/hida/`, `baselines/stream_hls/` — each carries the exact revision examined |

---

## Quickstart

No vendor tools are needed to check the analytical results or to re-derive the
model predictions. See [`INSTALL.md`](INSTALL.md) for versions.

```bash
cd compiler
pip install -r requirements.txt
python -m pytest barrierflow/tests -q          # 81 tests
python scripts/generate_results.py             # Tables I and II
python scripts/generate_rtl.py                 # regenerate rtl/syn/ inputs
```

Vivado 2024.1 reproduces Table IV; Vitis HLS 2024.1 reproduces Table V. Both
are optional: the raw reports from those runs are included, so every table can
be checked against them without re-running either tool.

---

## What is not included, and why

- **Intermediate synthesis rounds.** Included are the two calibration sweeps the
  interconnect model was *fitted* on (`rtl/results/`), the held-out router sweep
  (`results/router_sweep/`) and the final design round (`results/designs/`).
  Every figure in the paper comes from these; the rounds in between are not
  shipped.
- **Board results.** Everything here is post-place-and-route. No design was run
  on silicon.
- **HIDA and Stream-HLS builds.** Neither tool was run. The claims made about
  them are source-level, scoped to the revisions named in
  `baselines/*/PROVENANCE.txt` and `baselines/hida/README.md`, and the paper
  says so.

---

## Licensing

This work is released under the **Apache License 2.0** (`LICENSE`). Third-party
source excerpts under `baselines/` keep their own licenses and copyright
headers; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
