# BarrierFlow — Complete Experimental Record

Everything that has been built, measured, and learned, end to end. This is the
reference document: what the system is, how the code is laid out, every
experiment run, every number produced, and an honest account of what the
evidence does and does not support.

For a ground-up explanation that assumes no background, read
[`PRIMER.md`](PRIMER.md) first. For how the compiler works inside — the search
each stage runs, and a worked trace — see
[`SOLVER_INTERNALS.md`](SOLVER_INTERNALS.md).

**Status:** all six designs placed, routed, and meeting 100 MHz. The block-RAM
model is exact on every pool of every design. 81 Python tests, 32/32 Verilator,
33/33 xsim.

---

## Contents

1. [What the system does](#1-what-the-system-does)
2. [Repository structure](#2-repository-structure)
2b. [How the compiler works](#2b-how-the-compiler-works-stage-by-stage)
3. [Methodology](#3-methodology)
4. [Part A — Analytical results](#4-part-a--analytical-results)
5. [Part B — Hardware results, round by round](#5-part-b--hardware-results-round-by-round)
6. [The cost models](#6-the-cost-models)
7. [Final measured results](#7-final-measured-results)
8. [Verification and tooling](#8-verification-and-tooling)
9. [What this establishes](#9-what-this-establishes)
10. [What it does not establish](#10-what-it-does-not-establish)
11. [Open work](#11-open-work)

---

## 1. What the system does

A dependence graph tells you which operations *may* run at the same time. It
does not tell you whether the memory system can *feed* them at the same time.

On a Xilinx 7-series FPGA the block RAM primitive (`RAMB36E1`) in true-dual-port
mode has exactly **two** access ports. Two independent multiply-accumulate
operations, each reading two operands per cycle from the same array, need four
reads per cycle. That is not a schedule the hardware can execute — it is not
even one it can attempt. The synthesis tool will silently replicate the array,
spending BRAM nobody budgeted, or the control logic will stall, or the design
will be wrong.

BarrierFlow makes that second question explicit and answers it constructively.
Given an attention dataflow graph and an FPGA target, it chooses **operation
lane widths, start times, tensor-to-pool placement, address aliasing, banking,
replication, request routing and selective serialization together**, so the
design minimises makespan while every cycle respects the real port and capacity
limits of the memories it generates.

### The two graphs

The system rests on separating two constraints that are usually conflated:

| | Lifetime interference **G_L** | Port pressure **G_P** |
|---|---|---|
| Question | may two tensors share an **address**? | may two tensors share a **port set**? |
| Edge means | lifetimes overlap → cannot alias | concurrent demand exceeds capacity |
| Resource | capacity (BRAM depth) | bandwidth (BRAM ports) |
| Repair | pack elsewhere | split / bank / replicate / serialize |
| Where | `analysis/liveness.py` | `analysis/port_pressure.py` |

Both are real objects in the code, and both are consumed by the planner: G_L is
what the alias packer consults when deciding whether two tensors may share
addresses; G_P edge weights rank split candidates.

### Target device

`xc7a100tcsg324-1` — the XC7A100T on a Nexys A7-100T board.

| Resource | Available |
|---|---:|
| LUT | 63,400 |
| Flip-flop | 126,800 |
| BRAM36 (RAMB36E1) | 135 |
| DSP48E1 | 240 |
| Clock target | 100 MHz |

Arithmetic is q16.16 fixed point. Scheduling uses OR-Tools CP-SAT, pinned to a
single seeded worker for reproducibility.

---

## 2. Repository structure

Two sibling trees. The Python core is the compiler; the RTL tree is the
hardware it emits and the synthesis flow that measures it.

### `compiler/` — the compiler

```
barrierflow/
  ir/                        what the program IS
    tensor.py                  shape, width, producer/consumers, row_pitch
    operation.py               Operation + OpConfig (one per lane count)
    access.py                  RateModel, AffineAccess, AccessPattern
    graph.py                   the DAG, schedule, tensor/op registries
  analysis/                  what is TRUE of it
    dependence.py              transitive closure, independent pairs
    liveness.py                tensor lifetimes, G_L
    port_pressure.py           demand, G_P, and the exact legality checker
    bank_conflicts.py          conflict-freedom for a bank function
    streaming.py               FIFO legality, offset and depth
    routing.py                 which request network a pool can prove it needs
    critical_path.py           ASAP / ALAP / slack
  models/                    what it COSTS
    op_templates.py            GEMM/reduce/elementwise builders with exact
                               access patterns; GemmAccessPattern.pitch
    memory_library.py          MemoryPlan, BRAM geometry, tile cost, bank
                               functions, the interconnect LUT model
    cycle_model.py             duration model
    resource_model.py          device targets and budget checking
  solver/                    what to DO
    memory_planner.py          the pool/bank/replica/split search
    alias_allocator.py         2-D lifetime x address packing
    cpsat_oracle.py            CP-SAT model + portable fallback
    overlap_search.py          fork-join discovery, overlap value
    stream_convert.py          FIFO conversion and re-sizing
    copy_replication.py        copy-after-produce as a DAG rewrite
    pitch_pad.py               row-pitch padding, to make a transposed read
                               routable
    exhaustive.py              brute-force optimum for tiny graphs
    optimize.py                the alternating outer loop + transformation
                               portfolio
  backend/
    schedule_json.py           the complete physical design description
    rtl_emit.py                synthesis harnesses, Vivado TCL, calibration
                               sweep
  verify/
    fixedpoint.py              q16.16 arithmetic
    golden.py                  reference execution + three verifiers
  experiments/                 workloads, baselines, ablations
  tests/                       81 tests
scripts/
  generate_results.py          the release run
  generate_rtl.py              regenerate every synthesis input in ../rtl
  scaling_study.py             device portability + size scaling
```

Roughly 8,300 lines of Python. The three-way split between `analysis/`,
`models/` and `solver/` is deliberate: what is true, what it costs, what to do
about it.

### `rtl/` — the hardware

```
rtl/
  bf_pkg.sv                  shared functions: address width, bank index,
                             modular inverse for the stride router
  bf_tdp_bram.sv             one true-dual-port block RAM
  bf_barrel_rotate.sv        N-element barrel rotation, O(log N) stages
  bf_banked_mem.sv           one replica: routing network + banks + return path
  bf_pool.sv                 one physical pool = the RTL image of a MemoryPlan
  bf_bank_probe.sv           standalone bank-index checker
syn/
  bf_harness_<design>.sv     one synthesizable top per pool, per design
  bf_harness_calibration.sv  166-point cost-model sweep
  bf_nexys_a7_top.sv         board-level top (Phase 3, not yet run)
  bf_ooc_clock.xdc           out-of-context 10 ns clock constraint
  nexys_a7_100t.xdc          board pin constraints
  run_topology_check_*.tcl   per-design synthesis + place-and-route + timing
  run_sim.tcl                xsim behavioural sweep, 33 configurations
  preflight.py               cross-checks generated inputs before a Vivado run
  parse_utilization.py       parses Vivado reports into topology_check_*.json
tb/
  tb_bf_pool.cpp             Verilator bench, 32 configurations
  tb_bf_pool_sv.sv           xsim bench, mirrors the same checks
  tb_bf_barrel_rotate.cpp    rotation network unit test
  tb_bf_bank_probe.cpp       bank-index equivalence with the Python model
  run_verilator.sh           the Verilator regression runner
results/                     archived rounds (JSON + tar.gz of raw reports)
```

### Round archives

`BF_RTL_v0_res/` through `results/designs/` at the repository root, one per
Vivado round, each containing `predictions_*.json` (what the model said),
`topology_check_*.json` (parsed measurements) and `reports/` (raw Vivado
output).

### External comparison and replay

Everything measured or read outside our own flow, also at the repository root:

```
baselines/vitis_hls/          Vitis HLS baseline — harness, stages 1-2 results (§4.11),
                       plus the stage-3 multi-query harness and its runbook
BF_Win_F0/, BF_Win_F1/ raw returns from the Windows Vitis runs, stage 1 and 2
baselines/hida/         HIDA source excerpts + write-up (§4.12)
baselines/stream_hls/    Stream-HLS source excerpts + write-up (§4.13)
cycle_replay/          per-cycle memory-traffic replay against synthesized RTL
                       (§8.2): gen_trace.py, tb_replay.cpp, run_replay.sh,
                       traces/ (3.2 MB, 11 pools, 303,456 requests)
```

The two `*_analysis/` directories hold verbatim source excerpts from the tool
being analysed, each quoted with file and line, so every claim in §4.12 and
§4.13 can be checked without cloning either repository.

---

## 2b. How the compiler works, stage by stage

This is the summary. [`SOLVER_INTERNALS.md`](SOLVER_INTERNALS.md) has the full
version: every stage's search, the pruning arguments, and a worked trace of
linear attention from graph to physical plan.

```
  graph builder ──► IR (+ configs, rate models, access patterns)
                      │
                      ▼
              ASAP fastest-config schedule            ◄──────────┐
                      │                                          │
                      ▼                                          │
              plan_memory()  ── portfolio of two greedy runs      │
                 split / bank / replicate / alias-pack            │
                      │                                          │
                      ▼                                          │
              CP-SAT schedule under the planned memory ───────────┘
                      │        (alternate until fixed point)
                      ▼
              transformation portfolio: streaming, padding,
              copy-replication — each priced globally
                      │
                      ▼
              emission: schedule JSON, RTL harnesses, Vivado TCL
                      │
                      ▼
              verification: golden replay + exact port checker
```

### Analysis

`liveness.py` computes each tensor's live interval and builds **G_L**.
`port_pressure.py` computes, for every cycle, each pool's read and write demand
from the *exact* access patterns — not from rates alone — and builds **G_P**,
whose edge weights are how much contention two tensors create by sharing a pool.
`routing.py` decides which request network a pool can *prove* it needs.

The legality checker is exact and is the arbiter for every claim in §4: it
verifies aggregate ports, per-bank occupancy, address bounds, alias lifetimes,
same-address writes and read-during-write.

### Memory planning

`plan_memory` starts with **every tensor in one pool** and repairs until no pool
violates. Each iteration prices topology changes (banks ∈ {1,2,4,8,16} x
replicas ∈ {1,2,4} x bank function ∈ {cyclic mod, xor-fold} x coherence policy)
and splits (evicting a hotspot tensor into its own pool).

Candidates rank by `(over-budget amount, violations removed, total BRAM, local
delta)`. **Affordability ranks ahead of violations**: a zero-violation repair
that does not fit the device is not a repair, and taking it strands the design
where a cheaper partial repair would have let the next iteration finish.

Four things make this more than a hill-climb:

- **The replication bound** prunes (B, R) pairs whose aggregate read capacity is
  provably below peak demand — sound, since serving `peak_R` reads per cycle
  needs at least `peak_R` ports.
- **G_P ranks the split candidates.** A tensor's weighted degree in G_P is
  exactly how much contention evicting it would relieve.
- **A minimality pass.** The greedy is monotone — it raises banks and replicas
  but never lowers them — so a repair taken early can leave a pool
  over-provisioned once a later split removes its hotspot. Afterwards every pool
  is walked back to the cheapest still-legal topology.
- **A routing-driven split pass**, which exists because of what synthesis found.
  The loop above splits only to fix a *port violation*, so a pool can come out
  perfectly legal and ruinously expensive: the router's price is set by how many
  **sources** touch the pool in one cycle. Two fit the run windows; a third
  forces the crossbar for the whole pool. In linear attention the third source
  was `inv`, a broadcast scalar reading one address per cycle, costing five
  times what the rotation would. `routing.crossbar_blame` names such sources and
  the planner splits one out when that is legal and cheaper against **both**
  device budgets. `inv` ends up in a 1-bank, 128-word, 33-LUT pool of its own.

The greedy is order-dependent, so `plan_memory` runs a **two-run portfolio**:
once over the full space, once with write-replication withheld, keeping the
better plan. Without it, adding broadcast-on-write made linear attention *worse
than sequential*, because an early whole-pool mirror cost 128 tiles where a
later split cost 36.

**Aliasing** is 2-D packing — time on one axis, address on the other. Tensors go
largest-first at the lowest address not colliding with a G_L neighbour already
placed. Two tensors may share an address range exactly when they are not
adjacent in G_L.

### Scheduling and the alternating loop

CP-SAT schedules under the planned memory; the memory is then re-planned under
that schedule; repeat to a fixed point. Section 4.6 measures what this buys.

### The transformation portfolio

Streaming, row-pitch padding and copy-replication are each evaluated as whole
designs rather than accepted locally. This matters: §4.8 shows a purely local
legality-and-benefit test on linear attention's one convertible edge would have
taken it and lost 50% of the makespan.

The portfolio is a **product**, not a sequence — padding is evaluated against
both the inherited streaming choice and no streaming, from both a plan-directed
and a structural candidate set. That was a real bug: a design wanting padding
and *no* streaming was unreachable, and Nystrom came out 1.66x slower than
achievable as a result.

### Emission and verification

`schedule_json.py` writes the complete physical description. `rtl_emit.py`
writes one synthesizable harness per pool, the Vivado TCL, and the calibration
sweep. `verify/golden.py` executes the graph in q16.16 and replays each
schedule's memory traffic against its planned physical arrays.

---

## 3. Methodology

### The split

The compiler and its tests run locally on Linux. Vivado runs on a separate
Windows machine. Each round is: regenerate every synthesis input from the
current planner, verify locally, run Vivado remotely, parse the reports, fold
the findings back into the models.

That separation is why `preflight.py` exists — see §8.

### What a synthesis round measures

Each pool of each design is emitted as a standalone **out-of-context** synthesis
top: registered inputs and outputs, narrowed to a few pins so the pool cannot be
optimised away or absorbed into I/O, with the read ports reduced into one
registered output so none is trimmed. Vivado runs `synth_design`, then
`opt_design; place_design; phys_opt_design; route_design`, and reports
utilisation and timing.

The measurement is therefore of **the memory system**, not the whole
accelerator. Compute engines are out of scope (§10).

### Two numbers, two meanings

Every design reports BRAM twice:

- **design BRAM** — the whole design including compute-local tile storage and
  streaming FIFOs, which the model predicts but nothing builds;
- **pool BRAM** — what the memory synthesis actually emits and measures.

Every "BRAM exact" claim in this document refers to the pool figure.

---

## 4. Part A — Analytical results

All from `scripts/generate_results.py` on `xc7a100t` unless noted.

### 4.1 Baseline comparison

`Sequential` forces a serial schedule. `Parallel-Ideal` is the ASAP
infinite-port lower bound — not a physical design. `Parallel-Naive` takes that
same schedule with one unbanked, unreplicated pool per tensor. `BarrierFlow` is
the joint optimizer. "Ceiling" is the best speedup the DAG permits
(Sequential / Parallel-Ideal); "Eff." is Parallel-Ideal / BarrierFlow.

| Workload | Seq | Ideal | BarrierFlow | Ceiling | Eff. | Illegal cycles in Ideal | BF BRAM36 | Naive BRAM36 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear attention N=128 | 72,557 | 70,941 | **70,941** | 1.023x | 1.000 | 8.9% | 131 | 95 |
| Dense attention N=64 | 18,520 | 18,222 | **18,222** | 1.016x | 1.000 | 10.8% | 52 | 52 |
| Nystrom N=64, m=16 | 11,029 | 6,898 | **6,898** | 1.599x | 1.000 | 12.5% | 132 | 112 |
| Multi-query, 2 heads | 14,554 | 9,198 | **9,198** | 1.582x | 1.000 | 12.5% | 128 | 104 |
| Multi-query, 3 heads | 20,407 | 9,343 | **13,829** | 2.184x | 0.676 | 13.8% | 134 | 146 |
| Synthetic 2-branch | 3,087 | 2,058 | **2,058** | 1.500x | 1.000 | 99.9% | 16 | 16 |
| Synthetic 3-branch | 5,145 | 3,087 | **3,087** | 1.667x | 1.000 | 99.9% | 24 | 24 |
| Synthetic 4-branch | 7,203 | 4,116 | **4,116** | 1.750x | 1.000 | 99.9% | 28 | 32 |
| Synthetic 2-branch, 8192 | 6,159 | 4,106 | **4,106** | 1.500x | 1.000 | 100.0% | 24 | 32 |

Every BarrierFlow design is port-realizable (0 illegal cycles) and fits the
device. Every Parallel-Ideal and Parallel-Naive design is not.

**The speedup ceiling is a property of the workload, not of BarrierFlow.** On
linear attention the chain `kv -> num -> out` is 97.8% of sequential time;
`ksum`, `den` and `inv` total 1,616 of 72,557 cycles and carry 68,796 cycles of
slack. No scheduler can exceed 1.023x there, and BarrierFlow reaches it exactly.
Workloads with genuinely balanced independent branches — Nystrom's three
landmark products, multi-query's per-head GEMMs — have ceilings of 1.58–2.18x,
and BarrierFlow reaches the ceiling on all but one.

**Multi-query with 3 heads is the interesting negative.** Its ceiling is 2.184x,
but the fully parallel schedule needs 146 BRAM36 tiles against a 135-tile
device. BarrierFlow correctly refuses that design and returns a legal 1.476x one
instead. The device runs out of memory before it runs out of parallelism, which
is the thesis in resource terms. Given a larger part it reaches the bound
exactly — see §4.7.

### 4.2 Against simple heuristics

Two heuristics a competent engineer writes without the two-graph analysis, both
on the same ASAP schedule, both checked by the same exact checker:

- **Heuristic-Bank** — one pool per tensor, banked to the smallest power of two
  covering *that tensor's own* peak demand. No aliasing, no splitting.
- **Heuristic-Mirror** — one pool per tensor, read-only tensors mirrored to
  cover their peak read demand.

| Workload | Heuristic-Bank | Heuristic-Mirror | BarrierFlow |
|---|---|---|---|
| | illegal cyc / BRAM36 | illegal cyc / BRAM36 | illegal cyc / BRAM36 |
| Linear attention N=128 | 1,024 / 160 | 3,968 / 224 | **0 / 131** |
| Dense attention N=64 | 256 / 136 | 768 / 136 | **0 / 52** |
| Nystrom N=64, m=16 | 128 / 248 | 320 / 232 | **0 / 132** |
| Multi-query, 2 heads | 128 / 272 | 512 / 264 | **0 / 128** |
| Multi-query, 3 heads | 260 / 384 | 644 / 376 | **0 / 134** |
| Synthetic 3-branch | 1,024 / 28 | 1,024 / 36 | **0 / 24** |
| Synthetic 4-branch | 1,024 / 36 | 1,024 / 44 | **0 / 28** |

On every attention workload both heuristics are **strictly dominated**: they
spend 1.3x–3.0x the BRAM *and* are still illegal. Per-tensor reasoning cannot
see that the conflict is between tensors sharing a port set, so it over-banks
each array individually and still leaves the pool over-subscribed.

### 4.3 RQ1 — how often does DAG-legal parallelism fail port feasibility?

Between **8.9% and 13.8%** of the cycles of a DAG-legal parallel schedule are
not port-realizable on the four attention workloads, and 99.9–100% on the
synthetic fork-joins, which are built to be pathological.

This counts **distinct** illegal cycles. An earlier revision summed per-pool
counts, double-counting cycles illegal in more than one pool and making the
Parallel-Naive column incomparable with Parallel-Ideal.

### 4.4 RQ2 — what does useful concurrency cost?

At **equal makespan**, converting the illegal Parallel-Naive design into a legal
one costs +36 BRAM36 on linear attention (95 -> 131), +24 on multi-query 2-head
(104 -> 128), +20 on Nystrom (112 -> 132), and **nothing** on dense attention,
where the naive per-tensor split already happens to be feedable.

The dominant cost is **depth fragmentation, not replication**. `Kp` (8,192
words x 32b) costs 8 tiles unbanked and still 8 at B=8, but **16** at B=16 —
512-word banks waste half of every 1,024-deep tile — and **64** at B=16/R=4.
Three quarters of that 8x is geometry, not mirroring.

### 4.5 RQ3 — how much capacity does lifetime aliasing recover?

Linear attention, fixed schedule, aliased vs distinct buffers:

| | Pool words | BRAM36 |
|---|---:|---:|
| Distinct buffers | 45,376 | 116 |
| BarrierFlow aliasing | 28,800 | 100 |
| **Recovered** | **16,576 (36.5%)** | **16** |

### 4.6 RQ4 — is joint optimization necessary?

Multi-query attention, 2 heads. The three points differ only in what may vary.

| Point | What is free | Makespan | BRAM36 | DSP |
|---|---|---:|---:|---:|
| Compute-only | schedule + lanes; memory frozen at one unbanked pool per tensor | 73,740 | 34 | 14 |
| Memory-only | memory; schedule frozen at ASAP fastest configs | 9,198 | 128 | 112 |
| Joint | both | **9,198** | 128 | 112 |

Memory transformations are doing the work: denied them, the scheduler must
serialize and lane-reduce until the design is 8x slower. On this instance the
memory planner alone already reaches the joint optimum, so joint search buys
nothing beyond memory-only *here* — an honest negative reported rather than
hidden.

### 4.7 Scaling and portability

**Same design, three devices** (multi-query, 2 heads): identical `OPTIMAL`
result on all three — 9,198 cycles, 128 BRAM36, 112 DSP — so the headline
numbers are not an artifact of one part's budget.

**Head scaling on `xc7a200t`** (365 BRAM36 instead of 135):

| Heads | Sequential | Lower bound | BarrierFlow | Speedup | Ceiling | Eff. | BRAM36 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 14,554 | 9,198 | 9,198 | 1.582x | 1.582x | 1.000 | 128 / 365 |
| 3 | 19,617 | 9,343 | 9,343 | 2.100x | 2.100x | 1.000 | 184 / 365 |
| 4 | 24,680 | 9,488 | 9,488 | 2.601x | 2.601x | 1.000 | 264 / 365 |

This settles the one sub-unity efficiency in §4.1: multi-query 3-head scores
0.676 on `xc7a100t` **because the device has 135 tiles and the fully parallel
design needs 146**, not because the scheduler failed.

**Sequence-length scaling** (linear attention, Df=Dv=32): N = 32, 64 and 128 all
reach the infinite-port lower bound at a constant 80 BRAM36.

### 4.8 Streaming / FIFO conversion

An edge is converted only when producer and consumer traverse the tensor in the
same order with no re-reads, and only when the whole design is measurably better
for it. The converted tensor is never materialized, so it leaves both G_L and
G_P and costs a FIFO instead of a pool.

| Workload | FIFOs | Makespan | BRAM36 | Verified |
|---|---:|---|---|:---:|
| Synthetic 2-branch | 2 | 2,058 -> **1,034** | 16 -> **8** | YES |
| Synthetic 3-branch | 4 | 3,087 -> **1,039** | 24 -> **12** | YES |
| Synthetic 4-branch | 6 | 4,116 -> **1,044** | 28 -> **12** | YES |
| Dense attention N=64 | 2 | 18,222 -> **18,089** | 52 -> **49** | YES |
| Multi-query, 2 heads | 6 | 9,198 -> **8,937** | 128 -> **114** | YES |
| Linear attention N=128 | 0 | 70,941 (materialized kept) | 131 | — |

A streamed makespan is **not** comparable to the materialized lower bound:
conversion changes the precedence structure, so the bound changes with it.

Linear attention is the informative case. Its one convertible edge, `den -> inv`,
passes the per-edge benefit test, but converting it pins those operations to a
single rate, and at N=128 that fixed cost pushes the design over the BRAM budget
and forces `kv` to half width — a net loss. The transformation is therefore
priced globally, and here the materialized design wins. **A purely local
legality-and-benefit test would have taken it and lost 50% of the makespan.**

FIFO depths are re-derived from the schedule actually chosen, not the one the
candidate assumed: the 4-branch case genuinely needs depths of 4, 4, 24 and 44
rather than the 4 its candidates were sized for.

### 4.9 Copy-after-produce replication

Multi-query, 3 heads, on `xc7a200t`, mirroring the shared `SV`:

| Copies of `SV` | Makespan | BRAM36 | Copy latency |
|---:|---:|---:|---|
| 1 (pool-level policy) | **9,343** | **184** | — |
| 2 | 9,408 | 208 | 65 cycles |
| 3 | 9,408 | 216 | 2 x 65 cycles |

Copy operations are real scheduled operations with their own duration, lanes and
port demand — and copy-after-produce is **never chosen** on any workload here.

That is a finding about the model, not a defect. The only advantage attributed
to copy-after-produce over broadcast-on-produce is avoiding write fan-out that
would hurt F_max, and **the analytical model has no F_max**. So broadcast
dominates copy by construction. The mechanism is implemented and verified so it
is ready when synthesis feedback supplies the timing penalty that motivates it.

### 4.10 Optimality gap vs exhaustive enumeration

Complete enumeration of every (config selection, start vector) pair, space fully
exhausted in all six cases:

| Branches | Work | Ops | Heuristic | Exhaustive optimum | Gap |
|---:|---:|---:|---:|---:|---:|
| 2 | 16 | 3 | 18 | 18 | 1.0000 |
| 2 | 24 | 3 | 22 | 22 | 1.0000 |
| 2 | 32 | 3 | 26 | 26 | 1.0000 |
| 3 | 12 | 5 | 24 | 24 | 1.0000 |
| 3 | 16 | 5 | 27 | 27 | 1.0000 |
| 4 | 12 | 7 | 32 | 32 | 1.0000 |

Evidence on tiny instances only. It does not establish optimality at workload
scale.


### 4.11 Against a production HLS flow

Vitis HLS 2024.1, same operator, same part, same clock: linear attention at
N=128, Df=Dv=64, `ap_fixed<32,16>`, `xc7a100tcsg324-1`, 10 ns. Fourteen
variants with byte-identical arithmetic, differing only in `#pragma` lines and
array declarations, and the sweep **includes the empty pragma set**. Source and
parsed reports in `baselines/vitis_hls/`.

**The claim this project had been making was wrong, and the probe that found it
is worth stating first.** Given three concurrent readers of one array, HLS split
it into three banks nobody asked for, held II=1, and used *fewer* BRAM18 than
the single-reader control. It is not true that HLS has no notion of concurrent
operations contending for one array's ports. What is true is narrower:

> HLS resolves port contention **locally**: it re-banks an array it owns, pays
> for the fix in BRAM without minimising what it pays, and cannot express the
> solution through a per-array pragma vocabulary. Where it stops is not analysis
> but **concurrency** — two processes reading one array is refused outright.

| | BRAM36 | cycles | fits the part? |
|---|---:|---:|---|
| HLS best that fits and holds all tensors | 38 | 1,073,364 | yes |
| HLS fastest of any kind (16 lanes) | 330 | 37,085 | **no — 244% BRAM, 215% DSP** |
| HLS fastest that is port-legal *and* concurrent | 178 | 49,185 | **no — 131% BRAM, 110% DSP** |
| **BarrierFlow** | **33** | 70,941 (modelled) | **yes** |

**Every HLS configuration that reaches this project's throughput exceeds the
device. The best that fits is 15x slower, and the rest are slower still
(15.0–15.7x across the seven fitting variants).** On memory-time product —
BRAM36 x cycles, the only single figure comparing points at different
throughputs — BarrierFlow's 2.3M beats HLS's best of any kind (8.8M) by 3.8x and
its best that actually fits (40.8M) by 17x.

Four measured details carry the argument:

* **It refuses concurrent shared reads.** `dataflow` with `Kp` and `Qp` read by
  two processes each fails to build: `[HLS 200-779] Non-shared array 'Kp_l'
  failed dataflow checking: it can only have a single reader and a single
  writer` — on **both** forks of the real graph at once, with the documented
  `#pragma HLS stable` hatch giving the identical error.
* **The forced workaround costs 2.8x the memory for 0.8% of the time.**
  75 -> 211 BRAM18, of which only ~32 is the hand duplication; the rest is Vitis
  ping-pong buffering every dataflow channel. It bought 1,073,364 -> 1,064,986
  cycles.
* **The user's obvious pragma hurts, and so does Xilinx's own idiom.** `cyclic
  factor=4` turned II=1 / 6 BRAM18 into II=2 / 8. `complete dim=2`, the
  documented matmul idiom, cost 3.7x the BRAM to run **3.8% slower** than
  pipelining alone.
* **Expert-tailored banking still did not produce a legal schedule.** Per-array
  dimension-matched cyclic-16 at 16 lanes gave II violations in `kv` *and*
  `num`.

**Two things this result must not be used for.** HLS allocates 45,248 words
where the pools use 28,928 — but that gap is **lifetime aliasing**, a separate
contribution, and folding it into the port argument would double-count. And the
over-capacity variants are csynth estimates, not post-route.

Three objections were closed by measurement rather than argument: fusing `kv`
and `ksum` by hand changes BRAM and latency by nothing (`ksum` is 0.8% of
runtime); a flat pool at row pitch is identical to 2-D arrays, to the cycle; and
the near-empty pragma set wins outright, which is the opposite of what a rigged
baseline produces.

### 4.12 Against HIDA — source-level

HIDA is the closest conceptual neighbour and the paper's largest self-identified
novelty risk. `sec:risk1` carries a pre-registration commitment: reproduce a
fork--join workload in HIDA, **or inspect its generated structural IR**, before
submission. The second route was taken, one level deeper — inspecting the
compiler that generates that IR, which is more checkable than one instance of
its output. Evidence and reproduction steps in `baselines/hida/`.

Subject: `UIUC-ChenLab/ScaleHLS-HIDA` at `fd79f6c9` (24 Mar 2025).

**The question is not whether HIDA models ports.** It does, properly, with the
same primitive taxonomy this project uses (`isRamT2P -> rdwrPort = 2`), tracked
per schedule level and pushing accesses later until ports are free. The paper is
right that a claim to the contrary would be false. The question is what HIDA
does when two operations a graph scheduler overlapped read one buffer.

**It eliminates the sharing rather than pricing it.**
`EliminateMultiConsumer.cpp`, in the default pipeline, fires on
`consumers.size() >= 2` and creates **one buffer per consumer plus explicit
copies**. The file contains zero occurrences of `cost`, `port`, `estimat`,
`resource` or `bram`; it is an unconditional greedy rewrite. The pass's own
summary calls it *"Eliminate multi-consumer violations"* — a violation to
remove, not a trade-off to navigate.

**That is copy-after-produce, taken unconditionally.** BarrierFlow implements
the same transformation (§4.9) as one candidate among four — against banking,
broadcast mirroring and selective serialization, priced globally — and **never
chooses it**, because it costs storage and 65 cycles of copy latency and buys
nothing banking plus a broadcast mirror has not already bought.

Two supporting details. HIDA's port accounting is **per function**:
`estimateFunc` opens by clearing the port map, each dataflow node becomes its
own function, and they are estimated independently — so concurrent nodes never
accumulate port demand against each other. That is self-consistent, because by
then no buffer has two consumers. And HIDA says the rest itself, in
`calculateResource`: *"we consider the resource utilization of sub-fuctions are
static and not shareable. But actually this is not the truth... whose shareing
scheme has not been characterized by the estimator."*

**What this is not.** No HIDA design was built, synthesized or timed; no
throughput or area figure here is HIDA's. The source shows the mechanism, a
build would show the cost, and a reviewer is entitled to ask for the second. It
is also one pass in one revision — if HIDA gains a cost model at that decision
point, the finding expires.

**If asked to build it**, `baselines/hida/README.md` carries an assessed recipe:
a minimal Release build of MLIR + ScaleHLS alone (`scalehls-opt` needs no Clang,
and Polygeist is only the C frontend), then one hand-written MLIR fork--join
through the single pass. Deferred on disk margin, not on principle. A *measured*
head-to-head is a different and larger exercise, and would be confounded by
HIDA's backend being the Vitis HLS flow §4.11 already measures.

### 4.13 Against Stream-HLS — source-level

The other tool `sec:risk1` names, and the last untested row of `tab:related`.
Same approach as §4.12. Evidence in `baselines/stream_hls/`.

Subject: `UCLA-VAST/Stream-HLS` at `00c6219a` (31 Jul 2025), MIT.

**Both "partial" entries in `tab:related` were correct.** The inspection did not
force a correction; it replaced a judgement with a citation. Each column
resolves into one half present and one half absent.

**buffer/port modelling — buffers yes, ports no.** The port taxonomy survives in
the dialect header (`BRAM_1P … BRAM_T2P`, plus `isRam1P/2P/S2P/T2P/isDram`) —
the *same five predicates* HIDA's estimator calls to set `rdPort`/`wrPort`. In
Stream-HLS they are **declared, never defined, and never called**: the five names
occur at their five declaration lines and nowhere else in `lib/`, `include/` or
`tools/`. Every `MemoryKind` use site in both emitters is commented out. The
vocabulary was inherited from ScaleHLS; the estimator that consumed it was not.

| | occurrences in own source |
|---|---|
| `DSP`/`dsp` | 97, live, in the solver |
| `BRAM`/`URAM`/port predicates | 0 live — declarations and dead comments only |
| BRAM or port refs in `DFG.cpp` (4,940 lines, the whole solver) | **0** |

What it *does* model on the memory side is size: `fw`/`lw` (first-/last-write
per node) set FIFO depth, and `MinimizeBufferSizes` shrinks each buffer along an
inner dimension its accesses do not range over.

**The MILP bounds exactly one resource.**
`createCombinedOptimizationPerformanceModel(fileName, uint DSPs, uint
tilingLimit, uint timeLimitMinutes)` — one resource argument — declares
permutation and tiling variables, start/first-write/last-write times per node,
minimises latency, and emits a single resource constraint: `totalDSPs <= DSPs`.
The solve is genuinely **joint** (loop order, tiling factors and timing decided
together in one Gurobi model — *more* unified than HIDA, and the `checkmark` on
graph-level pipelining is earned). The feasible region it searches is bounded by
DSP count alone.

**joint schedule + lifetime aliasing — schedule yes, aliasing no.** Liveness
appears three times in the project, each `getLiveIn` on a block to decide which
SSA values cross into a dataflow task — region formation, not storage reuse.
Zero occurrences of `interference`, `lifetime` or `LiveRange`. No two buffers
with disjoint lifetimes ever share a memory. `MinimizeLocalBuffersNoPartition`
is *intra*-buffer footprint reduction and even hard-requires a 6-deep perfectly
nested band.

**Replication is decided before the solver runs, and is invisible to it.**
`ConvertToSingleProducerSingleConsumer` fires on `loadOps.size() > 1` and creates
one allocation **per load op** — `allocOp.getType().cast<MemRefType>()`, so the
same full shape — duplicating the producing store into each. It counts *load
ops*, not consumer nodes, so two reads inside one consumer yield two buffers.

**Why this differs from HIDA: the duplication is structural.** For HIDA it is one
transformation among many. Here it is the enabling step for the architecture the
tool exists to produce — `ConvertMemRefsToFIFOs` converts a buffer to a stream
only when `loadOps.size() == 1 && storeOps.size() == 1`. Nothing becomes a
stream until it has exactly one reader, so duplication is the price of admission
to the dataflow architecture. That is coherent for a tool whose thesis is "make
it all streams", and it is exactly where attention breaks: a buffer that
*cannot* become a FIFO — random access, re-read at an unrelated pitch, which is
what K and V are under two consumers at different strides — keeps its duplicate
as a **full buffer**. The port-pressure problem has become a capacity problem,
and capacity is the resource the solver does not bound.

**What this is not.** Not a build, not a measurement, one revision. And one
fairness note worth keeping: Stream-HLS targets all-streaming dataflow on
U280-class devices, where duplicating a streamed producer is a fork and costs
little. The finding is not that the choice is wrong for its target — it is that
the choice is made **without a price**, which is what makes it wrong for a
device whose entire budget is 135 BRAM tiles.

**Net effect on the two neighbours.** Both take unconditionally the option
BarrierFlow evaluates and rejects (§4.9), by different routes: HIDA to satisfy a
multi-consumer rule, Stream-HLS to satisfy a single-consumer precondition for
FIFO conversion. The second route makes it architectural rather than incidental.

---

## 5. Part B — Hardware results, round by round

Ten Vivado rounds. The arc is worth reading as a sequence, because several
intermediate conclusions were wrong and the way they were caught is part of the
result.

### Summary of rounds

| Round | Question | Outcome |
|---|---|---|
| v0 | Does the inferred BRAM topology match the model? | BRAM **exact**; interconnect cost **89x under** |
| v1 | What does a router actually cost? | First fitted model, 158 points |
| v2 | Does the fit reproduce? Can routing be made cheaper? | Exponents reproduce to 3 dp; rotation router built |
| v3 | Does the stride router + padding + splitting work? | Fabric 116,661 -> 12,024 modelled, no makespan change |
| v4 | **Timing, for the first time** | **FAILED: 12.3 MHz** — a serial rank in `bf_pool` |
| v5 | Does the prefix-rank rewrite fix it? | 95 -> 10 logic levels, **75.9 MHz**. Still short |
| v6 | Does a bank-input pipeline register close it? | 88.9 MHz, still short — and the register was in the wrong place |
| v7 | Does removing the redundant rank close it? | **114.1 MHz.** `linear` closes |
| v8 | Refit the model; time `nystrom` and `multiquery` | multiquery closes; nystrom misses on one crossbar pool |
| v9 | Does nystrom close after the refit changed its topology? | **Yes, 113.9/116.0 MHz**, no RTL change |
| v10 | Does static per-source dealing remove the last crossbar? | **Yes. All six designs close** |

### v0 — the BRAM model is exact, the router was not modelled

The block RAMs themselves infer **zero LUTs**. A pool's entire fabric cost is
its request router — and the model costed that as `banks * 32`, which was
**89x under**. The concrete measurement: a 16-bank pool's router synthesized to
**21,552 LUTs against zero for its block RAMs**, where the model had predicted
512. Designs that looked comfortable were unbuildable.

The BRAM half was exact on every pool, and has remained exact in all ten rounds.

### v1–v2 — fitting the router, then attacking it

158 out-of-context points sweeping banks x replicas x nreq x depth x width for
both routers. The fitted form was

    LUT = A * b^B * n^N * r^R * w^W

Round v2 re-swept independently; the exponents reproduced to three decimals
(rotate: `5.225 * B^0.891 * n^0.896 * R^0.485 * w^0.497` on v2 alone,
`5.094 * B^0.890 * n^0.898 * R^0.504 * w^0.498` on v2+v3 together), which is
what justified trusting the *form* rather than only the fit.

The sweep also revealed a hard limit on any crossbar model: across
configurations differing *only in depth*, crossbar LUTs vary 36–41% and not
monotonically, while the rotation varies 4–5%. Between rounds, logic *outside*
the pool changed and moved crossbar points by up to 17.6% against the rotation's
2.4%. **The structured router is not merely cheaper, it is an order of magnitude
more predictable** — which, for a compiler deciding whether a design fits,
matters as much as the mean.

### v3 — three transformations, no makespan change

- **Constant-stride routing analysis.** A run reading at compile-time stride *d*
  lands slot *k* in bank `(S + k*d) mod B` for a single runtime base *S*, so
  routing is a fixed permutation followed by a barrel rotation — and a fixed
  permutation is wiring. Requires `gcd(d, B) = 1`.
- **Row-pitch padding.** A transposed read at a power-of-two pitch is the worst
  case: 64 mod 16 = 0, so every lane hits one bank and *no* permutation network
  helps. Padding the pitch by one word makes the stride odd, and 65 mod 16 = 1
  makes it the plain rotation.
- **Routing-driven pool splitting.** The router's price is set by *co-active
  sources* — one operation's lane vector on one tensor. Two fit the run windows;
  a third forces the crossbar. Splitting on that boundary is cheaper than paying
  for it.

Together these cut linear attention's modelled fabric from **116,661 LUTs to
12,024** with **no change to any makespan**. Synthesis confirmed 33 BRAM /
8,646 LUT, 13.6% of the device.

**A correction worth recording:** the v2 write-up claimed the stride router
would fix linear attention's `Kp` tensor. That was wrong — `gcd(64,16)=16`
means no permutation network helps, and the real fix is padding. The stride
*router* is insurance; the *analysis* (reasoning in bank space rather than
address space) did the work. No shipped design uses a non-identity permutation.

### v4 — timing, and what four rounds of area hid

The first round to measure timing. The design that fitted comfortably in area
came back at **12.3 MHz against a 100 MHz target** — an eighth of what it needed.

The cause was not the routers. It was a **rank computation** in `bf_pool.sv`
written as a serial priority sweep: for each request slot, walk every earlier
slot to count how many share its bank. 95 logic levels. Timing was flat in banks
and collapsed with `nreq`, which is the signature of a per-slot serial chain.

### v5 — the prefix-count rewrite

Replacing the serial sweep with a `$countones` over a mask asks the tool for a
balanced popcount tree:

```systemverilog
automatic logic [NREQ-1:0] earlier_same = '0;
for (int j = 0; j < NREQ; j++)
  if (j < i && req_valid[j] && slot_bank[j] == slot_bank[i])
    earlier_same[j] = 1'b1;
xb_rank[i] = CNT_W'($countones(earlier_same));
```

| `linear` pool_0 | v4 | v5 |
|---|---:|---:|
| logic levels | 95 | **10** |
| WNS post-synthesis | -71.233 ns | -1.380 ns |
| WNS post-route | — | **-3.171 ns** |
| F_max | 12.3 MHz | **75.9 MHz** |
| LUT | 8,605 | 9,107 (+5.8%) |

A 51x improvement in post-synthesis slack. The remaining path was **86.6%
routing, 13.4% logic**, which read as "logic is done, the rest is physical".

Also established here: **post-synthesis WNS is not a bound in either
direction** — wildly pessimistic in v4 (unplaced), optimistic by 1.8 ns in v5,
0.9 ns in v6. Only place-and-route numbers count.

### v6 — the pipeline register, and what it actually proved

`PIPELINE_REQ` registers the decoded request at the bank inputs, giving the long
haul to scattered block RAMs its own cycle at the cost of one extra read cycle.
Both variants were emitted so one run could settle it.

| `linear` pool_0 | plain | `_pl` |
|---|---:|---:|
| WNS post-route | -3.171 ns | **-1.250 ns** |
| F_max | 75.9 MHz | **88.9 MHz** |
| logic levels | 10 | **10** |
| FF | 373 | 975 |

1.92 ns for 602 flops, and still short. But **both variants reported 10 logic
levels**, and that was the tell. A register that splits a combinational path
halves its depth; one that does not is sitting at the end of it. `PIPELINE_REQ`
registers *downstream of the entire decode*.

Reading the path line by line showed where the depth was:

```
addr_reg[15][1]/Q                        1.429 ns
  slot_over_d[0][30]_i_121   LUT6        2.835    \
  ..._i_302   LUT4                       4.328     |
  ..._i_140   LUT4                       5.294     |  seven levels, 8.7 ns of
  ..._i_46    LUT6                       6.377     >  the 11.2 -- all of it
  ..._i_28    LUT2                       7.481     |  bf_pool's replica-
  ..._i_5     LUT6                       8.428     |  dealing rank
  ..._i_1     LUT6                       9.341    /
  u_fwd/dout[3][44]   LUT6             \  the rotation network:
  u_fwd/dout[7][44]   LUT6             /   two levels, 2.1 ns
  -> bq_en_reg[7][1]/D                  12.170
```

`FWD_W = LA_W + WIDTH + 2 = 45`, so `din[14][44]` is the **valid bit**. The rank
was gating valid, and valid rides the rotation network into the bank enable.

### v7 — the design closes

`linear`'s pool_0 has **one replica**. There was nothing to deal. The rank's
other job — refusing a bank whose two ports are both taken — is already
`bf_banked_mem`'s: it ranks for the crossbar anyway, and under structured
routing a run is packed into bank order by a bijection, so over-subscription is
not representable.

Both copies were made conditional: `bf_pool` ranks only when `REPLICAS > 1`;
`bf_banked_mem` ranks only under the crossbar, and owns the refusal.

| `linear` pool_0 | v5/v6 | **v7** |
|---|---:|---:|
| WNS post-route | -3.171 ns | **+1.239 ns** |
| F_max | 75.9 MHz | **114.1 MHz** |
| logic levels | 10 | 5 |
| LUT | 9,107 | **3,636** (-60.1%) |

One redundant rank was worth 1.92 ns **and 60% of the pool's fabric**.

**The pipeline register became harmful:** 107.7 MHz against the plain variant's
114.1. Its forward path is now 89% pure route — a pipeline stage helps a path
that is deep, and this one is wide. So `PIPELINE_REQ` stays off, `read_latency`
stays 1, and **no makespan in the project changes**. The 1.32x wall-clock caveat
that had qualified every number since v5 disappeared.

**Caveat that still stands:** three of the critical path's five logic levels are
the harness's `rdata_xor` reduction, which exists only so synthesis cannot delete
the read data. 114.1 MHz is a floor set partly by measurement scaffolding; the
pool's own contribution is the BRAM access plus a two-level rotation, ~5.4 ns.

### v8 — the refit, and two designs timed

166 calibration points, plus the first place-and-route of `nystrom` and
`multiquery`.

| design | pool | geometry | router | LUT | F_max |
|---|---|---|---|---:|---:|
| multiquery | pool_0 | b16 r1 n32 | rotate | 3,572 | 113.9 |
| multiquery | pool_1 | b16 r1 n16 | rotate | 1,791 | 118.8 |
| nystrom | pool_0 | b16 r1 n32 | rotate | 3,508 | 113.9 |
| nystrom | pool_1 | b4 r2 n16 | **crossbar** | **4,736** | **85.7** |

`multiquery` closed; `nystrom` did not, on the one pool the v7 fix does not
reach — it has two replicas, so the rank is still built, and being a crossbar
the memory ranks again. The path chained them.

Worth noting independent of timing: pool_1 has a quarter of pool_0's banks, half
its slots and a quarter of its depth, and costs **35% more fabric**, because it
is a crossbar.

**Rotate against crossbar, 66 matched geometries** — the project's central claim,
measured head to head on identical geometry:

| | rotate | crossbar |
|---|---:|---:|
| LUT ratio, all 66 | **0.35x** median | — |
| LUT ratio, banks>=8 and nreq>=16 (25 points) | **0.17x** median | — |
| median F_max | **163.6 MHz** | 129.8 MHz |
| points meeting 100 MHz | 65/77 (84%) | 53/89 (60%) |

At the largest point swept, `b16 r4 n32 w32`: rotate 18,394 LUTs, crossbar
**146,586** — and the crossbar does not fit the device at all (63,400 available).
The structured router is not a constant-factor saving at the sizes that matter;
it is the difference between a design existing and not.

**Stride costs the same as rotate**, measured on five geometries built both
ways: +1.1% to +1.8%. A constant permutation is wiring, to within 1.8%.

**Width is no longer an extrapolation.** The sweep covers 16, 32 and 64-bit
words; both routers come out near `w^0.6`, not the linear scaling a
payload-bits argument predicts, because part of each router is address and
enable decode that does not widen with the data.

### v9 — nystrom closes, and the model was wrong about the wrong thing

| `nystrom` pool_1 | v8 | **v9** |
|---|---:|---:|
| topology | b4 r2, crossbar | **b16 r1, rotation** |
| LUT | 4,736 | **1,752** |
| F_max | 85.7 MHz | **116.0 MHz** |

2.7x less fabric and +30 MHz **with no RTL change** — the v8 refit priced a
replicated crossbar honestly and the planner stopped choosing one. It bought 8
more BRAM tiles for a router it could afford. Predicted ~1,791 LUT at ~118.8 by
geometric identity with `multiquery` pool_1; measured 1,752 at 116.0.

**The model correction.** Across designs the sweep said `nreq^0.494` and the
designs said `nreq^1.01` — a 40% disagreement in opposite directions at n=16 and
n=32. The first hypothesis was a missing `runs` term. **That was wrong, and the
data refuted it immediately:** three geometries measured at both runs=1 and
runs=2 came back within 6 LUTs, because `RUNS` only chooses where a rotation
amount comes from.

Reading the RTL gave the answer. `bf_banked_mem` packs port *p* from slots
`p*BANKS + k` and ties the input off past `NREQ`, so a pool with
`nreq <= banks` **constant-folds the entire second rotation network away**. The
calibration data shows exactly that at 16 banks:

```
nreq      2     4     8    16    32
LUT     971  1294  1717  1770  3450
                          ^     ^
                    plateau at banks, doubling at 2*banks
```

The cost driver is live rotation networks, `P = min(2, ceil(nreq/banks))`:

| rotate model | fit median | **held-out median** | held-out max |
|---|---:|---:|---:|
| v8, `n^N` | 15.1% | 9.3% | 33.6% |
| **v9, `P^Q`** | **8.1%** | **1.6%** | **3.7%** |

Same parameter count, better regressor. `P^1.037` is linear in the networks,
which is what the generate loop builds. The crossbar keeps `nreq` — substituting
P there makes it worse (15.3% -> 15.7%), correctly, because its mux really does
select over all slots. **At r=1 the rotation's cost is now independent of the
request count altogether**, which is the point of a structured router.

### v10 — static per-source dealing, and every design closes

`synth4br`'s `input` pool is read by four branches in one cycle. Every branch's
lane vector is a fine progression on its own, but `bf_pool` dealt reads to
replicas by **bank-hit rank**, which interleaves them: no replica sees a whole
vector, nothing is a progression, and the pool needs a crossbar however many
mirrors it has. It was the one pool no transformation reached.

`DEAL_STATIC` deals by **source**. Replica *r* is wired to slots
`[r*2*BANKS, (r+1)*2*BANKS)` — fixed at elaboration — so each replica sees one
or two whole lane vectors and routes by rotation. Two consequences beyond the
router: each replica's memory is built `2*BANKS` wide rather than `NREQ` wide,
and there is no rank at all.

The v8 calibration sweep happens to have measured that exact geometry as a
crossbar, which makes this measurement against measurement:

| `input` pool, b4 r2 n16 | LUT | F_max |
|---|---:|---:|
| crossbar (v8 calibration) | 4,736 | 86.9 |
| **dealt by source (v10)** | **1,098** | **130.6** |

**4.3x less fabric, +44 MHz.** The project's last crossbar is now its fastest
memory, on four logic levels.

**Writes are the awkward part.** A write must reach every replica and no single
slot is wired to all of them, so the pool has two modes: read cycles use the
static wiring, write cycles take the low block and broadcast. A cycle cannot be
both — a replica's local slot would have to carry a write and someone else's
read — and mixing them is reported through `illegal_write` rather than silently
mis-served. That costs nothing real: a pool wide enough to want static dealing
is a read-mostly mirror filled before the timed region.

---

## 6. The cost models

### 6.1 BRAM — exact, ten rounds

`tile_cost()` walks the RAMB36E1 geometry table and accounts for depth
fragmentation. It has predicted the inferred tile count **exactly** on every
pool of every design in all ten rounds — 11 pools across 6 designs in v10 alone,
zero delta.

The mechanism that makes it non-trivial is fragmentation: `Kp` at 8,192 words x
32 bits costs 8 tiles unbanked, still 8 at B=8, but **16** at B=16, because
512-word banks waste half of every 1,024-deep tile.

### 6.2 Interconnect — three fits, and what each one taught

The block RAMs infer zero LUTs, so this term *is* the pool's fabric cost.

| version | form | held-out error |
|---|---|---|
| v0 | `banks * 32` | 89x under |
| v1–v8 | `A * b^B * n^N * r^R * w^W` | 44.8% median after the RTL changed |
| v8 | `+ I*ln(r)*ln(n)` interaction | 18.7% median |
| **v9** | `rotate: A*b^B*P^Q*r^R*w^W*n^(I*ln r)` | **1.6% median, 3.7% worst** |

where `P = min(2, ceil(nreq/banks))` is the count of **live rotation networks**.

Current coefficients:

```
XBAR_A, XBAR_B, XBAR_N, XBAR_R, XBAR_W, XBAR_I = 8.209, 1.015, 0.910, -0.189, 0.559, 0.452
ROT_A,  ROT_B,  ROT_P,  ROT_R,  ROT_W,  ROT_I  = 5.344, 1.296, 1.037, -0.601, 0.630, 0.654
```

Two terms carry the physics, and both were found by **reading the RTL rather
than searching forms**:

1. **`P` rather than `nreq` for the rotation.** `bf_banked_mem` always writes two
   barrel networks but ties port 1's inputs off when `nreq <= banks`, so the
   second constant-folds away. `P^1.037` is linear in the networks the generate
   loop builds. `runs` is deliberately absent — measured at 1.00x.
2. **The `nreq` x `replicas` interaction.** v6 made `bf_pool`'s rank conditional
   on `REPLICAS > 1`, so a single-replica pool pays no per-slot popcount and a
   replicated one still does. That is not a power of `r`; it is `r` changing how
   cost scales with `nreq`:

| effective nreq exponent | r=1 | r=2 | r=4 |
|---|---:|---:|---:|
| rotate | 0.000 | 0.453 | 0.907 |
| crossbar | 0.910 | 1.223 | 1.537 |

`R` is negative for both routers now. That is not a claim that replicas are
free — the replica cost moved into `I`, and `R` corrects the intercept. They are
only meaningful together.

**Static dealing is costed structurally, not fitted.** It builds *R* independent
single-replica routers with no rank, so it is priced as `R x` the r=1 model.
That came in at **+6.9%** against measurement.

### 6.3 The safety margin, and why a central fit is the dangerous one

The v9 fit under-predicts more than half the sweep. Every earlier round
over-predicted, which is the harmless direction: a wrong answer refuses a
buildable design. A central fit does the opposite — it accepts an unbuildable
one — and `total_lut <= target.lut_max` is the actual legality gate.

So legality is decided on an **upper bound**: the p95 of measured/predicted per
router, applied by default.

```
ROTATE_LUT_MARGIN   = 1.28
CROSSBAR_LUT_MARGIN = 1.40
```

The two differ for the same reason the reproducibility constants do: the
rotation is simply a more predictable circuit.

### 6.4 Model accuracy against every measured pool

All eleven pools of all six designs, v10, none in any fit set:

| design | pool | deal | central | +margin | measured | central err |
|---|---|---|---:|---:|---:|---:|
| synth4br | pool_0 | yes | 1,173 | 1,502 | 1,098 | +6.9% |
| synth4br | pool_1 | no | 406 | 569 | 395 | +2.9% |
| dense | pool_0 | no | 3,538 | 4,529 | 3,572 | -0.9% |
| linear8 | pool_0 | no | 1,441 | 1,845 | 1,599 | -9.9% |
| linear8 | pool_1 | no | 702 | 899 | 790 | -11.1% |
| linear | pool_0 | no | 3,538 | 4,529 | 3,636 | -2.7% |
| linear | pool_1 | no | 107 | 150 | 41 | +161.3% |
| multiquery | pool_0 | no | 3,538 | 4,529 | 3,572 | -0.9% |
| multiquery | pool_1 | no | 1,724 | 2,207 | 1,791 | -3.7% |
| nystrom | pool_0 | no | 3,538 | 4,529 | 3,508 | +0.9% |
| nystrom | pool_1 | no | 1,724 | 2,207 | 1,752 | -1.6% |

**Central: 2.9% median.** Worst excluding the 1-bank pool: -11.1%. The +161.3%
outlier is 107 predicted against 41 measured — a 66-LUT absolute error, and says
more about percentages of small numbers than about the model.

**The upper bound holds on 11 of 11 pools**, which is the property the legality
gate actually needs.

---

## 7. Final measured results

### 7.1 All six designs, round v10

Post-route on `xc7a100tcsg324-1`, 10 ns constraint.

| design | pools | BRAM (pred/meas) | LUT | worst WNS | F_max |
|---|---:|---|---:|---:|---:|
| synth4br | 2 | 10 / **10** | 1,493 | +2.342 ns | **130.6 MHz** |
| dense | 1 | 16 / **16** | 3,572 | +1.193 ns | 113.5 MHz |
| linear8 | 2 | 40 / **40** | 2,389 | +1.721 ns | 120.8 MHz |
| linear (16 lanes) | 2 | 33 / **33** | 3,677 | +1.239 ns | 114.1 MHz |
| multiquery H=2 | 2 | 32 / **32** | 5,363 | +1.193 ns | 113.5 MHz |
| nystrom | 2 | 32 / **32** | 5,260 | +1.224 ns | 113.9 MHz |

**Every design meets 100 MHz. Every BRAM prediction is exact.**

### 7.2 Per pool

| design | pool | B | R | nreq | router | dealt | LUT | BRAM | WNS | F_max |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| synth4br | pool_0 | 4 | 2 | 16 | rotate | **yes** | 1,098 | 8 | +2.342 | 130.6 |
| synth4br | pool_1 | 2 | 1 | 4 | crossbar | no | 395 | 2 | +4.253 | 174.0 |
| dense | pool_0 | 16 | 1 | 32 | rotate | no | 3,572 | 16 | +1.193 | 113.5 |
| linear8 | pool_0 | 8 | 1 | 16 | rotate | no | 1,599 | 32 | +1.721 | 120.8 |
| linear8 | pool_1 | 8 | 1 | 8 | rotate | no | 790 | 8 | +2.623 | 135.6 |
| linear | pool_0 | 16 | 1 | 32 | rotate | no | 3,636 | 32 | +1.239 | 114.1 |
| linear | pool_1 | 1 | 1 | 2 | rotate | no | 41 | 1 | +6.193 | 262.7 |
| multiquery | pool_0 | 16 | 1 | 32 | rotate | no | 3,572 | 16 | +1.193 | 113.5 |
| multiquery | pool_1 | 16 | 1 | 16 | rotate | no | 1,791 | 16 | +1.590 | 118.9 |
| nystrom | pool_0 | 16 | 1 | 32 | rotate | no | 3,508 | 16 | +1.224 | 113.9 |
| nystrom | pool_1 | 16 | 1 | 16 | rotate | no | 1,752 | 16 | +1.376 | 116.0 |

Every pool routes structurally except `synth4br/pool_1`, a 2-bank output buffer
whose crossbar costs 395 LUTs and runs at 174 MHz.

### 7.3 Where the critical path is

Every design's worst path is now **BRAM access -> return rotation -> the
harness's `rdata_xor` tree**, four or five logic levels. The router is not the
critical path in any design in the project.

Since part of that path is measurement scaffolding, the reported F_max is a
floor rather than the pool's ceiling. It is not free headroom either: a real
consumer would put its own datapath where the XOR tree is.

### 7.4 The device, at the end

`linear` at 16 lanes — the design reported unbuildable for three rounds:

| | v3 | **v10** | device |
|---|---:|---:|---:|
| BRAM36 | 33 | 33 | 135 (24.4%) |
| LUT | 8,646 | **3,677** | 63,400 (**5.8%**) |
| F_max | not measured | **114.1 MHz** | 100 MHz target |

---

## 8. Verification and tooling

### 8.1 Current state

| | result |
|---|---|
| Python core | **81/81** tests |
| Verilator bench | **32/32** configurations |
| xsim bench | **33/33** configurations |
| Harness lint | **188/188** modules |
| Cycle replay | **11/11 pools**, 6 designs, 303,456 requests of real traffic |
| Pre-flight | clean on all seven designs |
| BRAM prediction | exact, 10 rounds |

The pool benches check three things, not "does the RAM store bytes":

1. every physical word round-trips through the banked/replicated topology;
2. concurrent requests the compiler would call legal are all served in one
   cycle, with no overflow;
3. demand the compiler promised would not occur is **reported**, not silently
   mis-served.

Both benches also assert that a deliberately over-subscribed bank returns
exactly `2*REPLICAS` valid reads, and that a static-dealt pool serves every
request in one cycle with data following each slot to its replica.

### 8.2 Cycle-accurate replay of real traffic

The pool benches test 33 configurations whose access patterns this project
invented. `cycle_replay/` drives the same RTL with the per-cycle request vectors
the *emitted designs* actually produce, and checks the hardware's own telemetry.

**All six designs, all eleven pools, every router mode: 11/11 pass.**
35,648 active cycles, 303,456 requests, 0 unmapped.

| design | pools | cycles | requests |
|---|---:|---:|---:|
| linear | 2 | 10,580 | 111,552 |
| linear8 | 2 | 21,022 | 112,064 |
| dense | 1 | 1,828 | 35,008 |
| multiquery | 2 | 970 | 22,048 |
| nystrom | 2 | 992 | 20,224 |
| synth4br | 2 (incl. the static-dealt pool and the one crossbar) | 256 | 2,560 |

Per pool, per cycle: `bank_overflow` low, `pattern_violation` low, `rvalid` on
every issued read, and read data matching through the real banked and rotated
datapath.

**This is the port-realizability claim confirmed in hardware on real traffic**,
by an implementation independent of the analysis that produced it — the Python
checker says every cycle fits, and the RTL's telemetry agrees, across rotation,
crossbar and static per-source dealing alike.

**It does not validate the makespan.** The trace is derived from the schedule,
so counting its cycles would be circular.

Two bugs surfaced building it, both in the tooling rather than the RTL, and both
caught by checks written for the purpose: `routing_plan`'s one-bank path
returned no window map, silently dropping all 640 requests of linear attention's
`inv` pool (caught by the generator's `unmapped_requests` counter); and the
bench left `req_wdata` unset, so the trace's own writes stored zero over the
prefill and later reads looked like data faults.

### 8.3 `preflight.py` — the highest-value tooling in the project

It cross-checks the generated synthesis inputs against each other before a
Vivado run: files the TCL reads, modules it synthesizes, harness parameters
against the prediction manifest, the `clk` port the XDC needs, brace balance,
and manifest self-consistency.

It has caught **three distinct classes** of failure that appear only on the
Vivado machine:

1. **A plan asking for more slots than its router has.** Nystrom's `Ktil` was a
   1-bank, 4-replica pool with 8 concurrent requests routed structurally, where
   a structured router has `2*banks` = 2 slots — six requests dropped silently.
   Present since v3, synthesized twice, invisible to area reports. The *same
   check*, widened rather than loosened for static dealing, caught the identical
   shape again in v10 when a raised source cap silently emptied the co-activity
   graph.
2. **Declare-before-use.** IEEE 1800 gives no forward reference for a
   module-scope net. Vivado's VRFC rejects it; **Verilator accepts it silently
   even under `-Wall`.** `write_cycle` in `bf_pool.sv` was declared beside the
   logic that consumed it and read by an earlier block — every one of 33 xsim
   configurations failed to elaborate.
3. **Tcl does not comment inside braces.** Prose added inside
   `set configs { ... }` became list elements, and `lassign` shredded them into
   configurations like `d#_b_r_n_...` — 51 nonsense simulations on top of the 33
   real ones.

Each guard was verified by reintroducing its own bug and confirming pre-flight
reports it.

**The lesson generalises.** The local toolchain (Verilator, lint, pytest) and
the remote one (Vivado, xsim, VRFC) disagree in ways that only surface after
hours of someone else's time. Cross-checking generated inputs against each other
is the cheapest place to catch that.

### 8.4 Errors made and how they were caught

Recorded because the catching mechanism is part of the result.

| Error | Caught by |
|---|---|
| Claimed the stride router would fix `Kp`; `gcd(64,16)=16` means no permutation helps | Re-deriving the condition while writing it up |
| `pad_row_pitch` did nothing to `kv` — `GemmAccessPattern` hardcoded its pitch | Golden replay, on its first run |
| Padded tensors broke the simulator: it read padding gaps as data | Golden replay |
| Portfolio scored on BRAM only, so padding was rejected outright | Manual review of a wrong result |
| Nystrom returned 1.66x slower than achievable — padding inherited the winning streaming choice, after three wrong diagnoses | Systematic elimination; two regression tests |
| `create_clock` before `synth_design` matches nothing | Reading the TCL before shipping it |
| Co-activity graph emptied when the source cap was raised | `preflight.py` |
| Window assignment too rigid when both ports carry the same stride | The feature's own new test, failing on first run |
| `write_cycle` declared after use | xsim |
| Tcl comments inside a braced list | xsim, then a preflight guard |
| Collapsed two bench suites into one number in a write-up | Re-reading the logs |

---

## 9. What this establishes

**Analytically, within the model:**

1. Data-dependence legality overestimates realizable parallelism by **9–14% of
   cycles** on real attention graphs, and by 99.9–100% on fork-joins built to be
   pathological. The premise holds: the gap is not negligible.
2. The memory planner chooses materially different repairs across workloads —
   cyclic vs xor-fold banking, R=1/2/4 mirrors, 2–5 way pool splits — rather
   than one repair dressed up.
3. Every reported design fits the modelled budget and passes aggregate-port,
   per-bank occupancy, address-bounds, alias-lifetime, same-address-write and
   read-during-write checks.
4. Eight of nine designs reach the infinite-port lower bound exactly; the ninth
   is correctly limited by device BRAM rather than by the scheduler, and reaches
   the bound on a larger part.
5. Replaying each schedule's memory traffic against its planned physical arrays
   reproduces the golden fixed-point results exactly.
6. Two reasonable per-tensor heuristics are **strictly dominated** on every
   attention workload: 1.3x–3.0x the BRAM *and* still illegal.

**In hardware, measured:**

7. The BRAM model is **exact** — every pool, every design, ten consecutive
   rounds.
8. The interconnect model predicts held-out design pools to **2.9% median**, and
   its upper bound holds on 11 of 11.
9. **All six designs place, route and meet 100 MHz** at 113.5–130.6 MHz, using
   5.8%–24.4% of the device.
10. The structured router is **0.17x the crossbar's LUTs** at the geometries
    that matter, on 66 matched pairs, and **an order of magnitude more
    predictable** (4–5% spread against 36–41% under changes that should not
    matter). At `b16 r4 n32` the crossbar needs 146,586 LUTs on a 63,400-LUT
    device: the difference between a design existing and not.
11. A constant permutation really is wiring: the stride router costs **1.1–1.8%**
    more than the plain rotation on five matched geometries.
12. Static per-source dealing turned the project's last crossbar into its
    fastest memory: **4,736 LUT / 86.9 MHz -> 1,098 LUT / 130.6 MHz**,
    measurement against measurement.

**Against a production HLS flow (Vitis HLS 2024.1, linear attention):**

15. Vitis HLS **does** resolve concurrent-read port contention by re-banking
    automatically, and does it better than the pragma an experienced user
    reaches for. The claim this project had been making — that HLS has no notion
    of concurrent operations contending for one array's ports — is **false and
    has been withdrawn.**
16. What it cannot do is the part that matters: it **overpays** for the fix
    (12 BRAM18 where 8 holds the data), **cannot re-bank a memory it does not
    own**, and **refuses two concurrent processes reading one array outright**
    (`HLS 200-779`, on both forks of the real graph, with the documented escape
    hatch giving the identical error).
17. On the full workload, **every HLS configuration reaching this project's
    throughput exceeds the device, and the best that fits is 15x slower**.
    Memory-time product: 2.3M against HLS's best of any kind at 8.8M.

**Methodologically:**

13. Twice, the critical path was **diagnostic logic that did nothing** — first
    its shape (a serial rank, 95 levels), then its existence (a rank in a pool
    with nothing to deal). Both were invisible to four rounds of area reporting,
    because both were small and merely badly placed.
14. Cost-model error can be a *structural* signal, not noise. The sweep and the
    designs disagreeing 40% in opposite directions is what exposed that the
    rotation router's cost tracks live networks rather than request count.
15. A baseline experiment refuted the project's own headline claim about the
    competing tool, and the narrower claim that replaced it is better supported.
    The probe was designed so that "HLS handles this correctly" was one of four
    anticipated outcomes.

---

## 10. What it does not establish

- **No full-system result.** The paper's must-have list requires
  "cycle-accurate simulation for every final point". That is now met **for the
  memory half** — §8.2 replays every cycle of every design's real traffic
  through the synthesized RTL — and openly unmet for the compute half, because
  compute engines and the microcode dispatcher are out of scope. The replay
  cannot validate the makespan either: its trace is derived from the schedule,
  so counting its cycles would be circular. Only the memory pools
  are synthesized. The "design BRAM" column includes compute-local storage that
  the model predicts and nothing builds.
- **No board results.** Phase 3 (`bf_nexys_a7_top.sv`) has not been run.
- **The reported F_max is a floor.** Part of every critical path is the test
  harness's XOR reduction. The pool's own contribution is ~5.4 ns; what a real
  consumer does with the data decides the rest.
- **The HLS comparison is one tool, one workload, one size.** Vitis HLS 2024.1
  on linear attention at N=128, Df=Dv=64 (§4.11). Nothing shows the ratios hold
  at other sizes or on another operator.
- **The two closest neighbours were read, not run.** The `sec:risk1`
  commitment — reproduce a fork--join workload in HIDA, *or inspect its
  generated structural IR* — is honoured for HIDA (§4.12) and the same
  inspection has since been done for Stream-HLS (§4.13). Both findings are read
  from source at a named revision: no design by either tool was built,
  synthesized or timed, and **no number anywhere in this project is theirs**.
  Source inspection shows what a compiler decides, not what its output costs,
  and a reviewer is entitled to ask for the second. Each finding also describes
  a single revision and would expire if either tool priced replication.
  ScaleHLS remains untested and its row stays positional.
- **The fastest HLS points were never placed or routed.** Five configurations
  exceed the part; their figures are csynth estimates for designs that do not
  exist. Enough to establish they do not fit, and nothing more.
- **The HLS latency ratios inherit our own caveat.** They compare measured HLS
  cycles against BarrierFlow's *modelled* 70,941-cycle makespan.
- **The speedups are small on two workloads.** ~1.02x on linear and dense,
  because those workloads have no parallelism to give. The compiler reaches
  their ceiling exactly, but quoting 1.02x invites the wrong question — the
  evidence supports a *feasibility and area* claim, not a speed one.
- **The Nystrom pseudo-inverse** is modelled as an elementwise macro-op of the
  same shape, so its cycle count is indicative rather than exact.
- **Input loading and DMA time** are excluded from every baseline.
- **Copy-after-produce is implemented but never selected**, because the only
  advantage attributed to it over broadcast is F_max relief, and the analytical
  model has no F_max.
- **Partial mirroring**, the third coherence strategy, is not implemented.
- **Optimality is verified only on tiny instances** (up to 7 operations), by
  exhaustive enumeration.
- **Calibration timing is post-synthesis only.** The sweep does not place and
  route, and post-synthesis WNS bounds nothing in either direction. Those
  numbers are used as a relative comparison between routers built the same way,
  which is valid; the absolute figures are not.

---

## Reproducing

```bash
# Python core
cd compiler
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                    # 81 tests
.venv/bin/python scripts/generate_results.py     # the results tables
.venv/bin/python scripts/generate_rtl.py         # regenerate every synthesis input

# RTL, locally
cd rtl
tb/run_verilator.sh <path-to-verilator>          # 32 configurations
python syn/preflight.py                          # before any Vivado run
```

```bat
REM Vivado, on the Windows machine
cd C:\path\to\rtl
python syn\preflight.py
vivado -mode batch -source syn/run_sim.tcl
vivado -mode batch -source syn/run_topology_check_<design>.tcl
python syn/parse_utilization.py syn/predictions_<design>.json syn/reports
```

### The Vivado flow in detail

Files move to the Windows machine as a whole `rtl/` tree. Nothing
is edited there — every synthesis input is generated by `generate_rtl.py`, so
the RTL a Vivado run measures is always the RTL the current planner emits.

**Phase 1 — behavioural simulation** (`run_sim.tcl`). 33 pool configurations
across all three routers plus static dealing, checked against a reference model
in the bench. Writes `syn/reports/sim_summary.txt`. Run this first: it is
minutes, and a failure here means the RTL is wrong rather than merely large.

**Phase 2 — the topology check** (`run_topology_check_<design>.tcl`). Per
design, per pool: out-of-context `synth_design`, then
`opt_design; place_design; phys_opt_design; route_design`, then
`report_utilization` and `report_timing_summary`. Writes
`<module>.util.rpt`, `<module>.timing.rpt`, `<module>.timing_routed.rpt` and
`<module>.hier.rpt` into `syn/reports/`.

`parse_utilization.py` then reads those against the prediction manifest and
writes `topology_check_<design>.json` — the file to send back. It prints a
per-pool table with predicted vs inferred BRAM, the delta, LUT, FF, WNS and
F_max, and flags any design missing the 100 MHz constraint.

The clock constraint is applied with `read_xdc`, not `create_clock`. A
`create_clock` issued before `synth_design` matches nothing, because the design
is not yet elaborated, and produces vacuous timing reports.

**Phase 3 — the board** (`bf_nexys_a7_top.sv`, `nexys_a7_100t.xdc`). Not yet run.

**Always run `preflight.py` first.** See §8.3 for the three classes of failure
it has caught.

### Reading a result

- **BRAM delta must be zero.** It has been for ten rounds. A non-zero delta
  means the geometry model and Vivado disagree about tile packing, which
  invalidates every capacity claim.
- **WNS is the timing number**, and only the `timing_routed` one counts.
  Post-synthesis slack has been pessimistic by 70 ns and optimistic by 1.8 ns in
  different rounds.
- **LUT is the model check.** Systematic error in one direction across pools is
  a signal about the model's *form*, not noise — that is how §5's v9 correction
  was found.

Round archives are `BF_RTL_v0_res/` through `results/designs/`.
