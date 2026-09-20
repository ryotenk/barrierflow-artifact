# BarrierFlow — Solver Internals

How the compiler works inside: the pipeline stage by stage, the search each
stage runs, and a worked trace of one design from graph to physical plan.

This is the companion to [`EXPERIMENTS.md`](EXPERIMENTS.md), which covers what
was measured and what it means. Read this one if you are **extending the
solver**; read that one if you want the results. [`PRIMER.md`](PRIMER.md)
explains the problem from the ground up.

> Two reading notes:
>
> * `§n` references are to sections of the submitted paper.
> * Numbers in the worked trace and the cost discussions illustrate the
>   mechanisms and some predate the v9 cost-model refit.
>   [`EXPERIMENTS.md`](EXPERIMENTS.md) is authoritative for every measured
>   figure.

---

## 1. The pipeline, stage by stage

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
              CP-SAT: minimise makespan for THAT memory plan ─────┘
                      │                        (alternate, keep best legal)
                      ▼
              validate ─► emit schedule JSON ─► verify (x3)
```

### 1.1 Building a graph

A workload is a `BarrierFlowGraph`: tensors, operations, and dependence edges.
Operations come from `compiler/barrierflow/models/op_templates.py`, never hand-written, because the
templates are what guarantee the analysis has something exact to work on.

```python
g = BarrierFlowGraph("linear_attention")
g.add_tensor(Tensor("Kp", shape=(N, Df), bits=32, is_input=True))
...
g.add_operation(make_matmul("kv", "Kp", "V", "SV", M=Df, N=Dv, K=N,
                            lane_options=[1,2,4,8,16], transpose_a=True))
g.add_dependence("kv", "num")
```

Each template emits **one `OpConfig` per lane count**. A config carries the
latency, DSP/LUT/FF cost, local tile-cache cost, and — the important part — for
every tensor it touches, both a `RateModel` (how many accesses per cycle) and
an `AccessPattern` (which addresses, per lane, per cycle).

**The key invariant:** the rate model is *derived from* the access pattern via
`RateModel.from_access_pattern`. The scheduler and the memory checker therefore
cannot model different machines. `test_p6_release.py` asserts this holds
cycle-by-cycle for irregular GEMM dimensions.

The GEMM template models a tiled loop nest with real phases — load A, load B,
compute, drain C — with clipped edge tiles for non-divisible dimensions, and it
charges local BRAM for the A/B tile caches plus LUTRAM for the accumulator.
Broadcast operands deduplicate: `lanes` reads of the same address count as one
physical request.

### 1.2 Analysis

**Lifetimes** (`liveness.py`). `λ⁻` is the producer's *first* write, `λ⁺` the
last read across all consumers — both at sub-operation resolution, taken from
the config's rate model rather than the operation boundary. This matters: a
35,000-cycle GEMM whose first output write lands at cycle 8,704 does not keep
its output buffer live from cycle 0. Outputs live to `inf`.

**G_L** is the interference graph over those lifetimes.

**Port demand** (`port_pressure.py`). `compute_read_demand(t, τ)` sums the rate
of every consumer active at cycle τ. Rather than scan every cycle, the code
computes **phase boundaries** — the union of all op starts, finishes and rate
change-points — because demand is piecewise constant between them.

**The legality checker**, `check_pool_realizability`, is the heart of the
system. For one pool it checks, exactly:

1. aggregate service capacity per phase interval;
2. logical address bounds (every request inside its tensor);
3. physical address bounds (inside the pool's depth);
4. per-bank occupancy under the bank function, against the replication policy;
5. per-bank *local* depth (xor-fold permutes which banks get the ragged row);
6. same-address W/W collisions and R/W hazards;
7. writes to a `READ_ONLY` mirror, which has no coherence mechanism.

It is exact, not sampled: it enumerates every actual memory request. That is
why it dominates runtime — about 4.75 M per-address bank computations for one
linear-attention plan — and why the results mean something.

Memoisation lives **on the graph object** (`_bf_caches`), not in a module-level
dict keyed by `id(graph)`. That was a real bug: CPython reuses freed addresses,
so a discarded graph's "legal" verdict could be served for a different graph.
`test_p7_fixes.py` covers it.

### 1.3 Memory planning

`plan_memory` starts with **every tensor in one pool** and repairs until no
pool violates. Each iteration, for each violating pool, it prices:

- **topology** changes — banks ∈ {1,2,4,8,16} × replicas ∈ {1,2,4} × bank
  function ∈ {cyclic mod, xor-fold} × coherence policy;
- **splits** — evicting a hotspot tensor into its own pool.

Candidates are ranked by `(over-budget amount, violations removed, total BRAM,
local delta)`. Affordability ranks **ahead** of violations: a zero-violation
repair that does not fit the device is not a repair, and taking it strands the
design where a cheaper partial repair would have let the next iteration finish.

Three things make this more than a hill-climb:

- **The replication bound** (`compute_replication_bound`) prunes (B, R) pairs
  whose aggregate read capacity is provably below peak demand — a sound prune,
  since serving `peak_R` reads per cycle needs at least `peak_R` ports. The
  bound also fills the conflict certificate and is asserted against every
  accepted replicated plan.
- **G_P ranks the split candidates.** A tensor's weighted degree in G_P is
  exactly how much contention evicting it would relieve.
- **A minimality pass** (§16, "least transformation"). The greedy is monotone —
  it raises banks and replicas but never lowers them — so a repair taken early
  can leave a pool over-provisioned once a later split removes its hotspot.
  Afterwards every pool is walked back to the cheapest still-legal topology.

A fourth pass runs after the loop converges, and it exists because of what
synthesis found. The loop above splits a pool only to fix a *port violation*,
so a pool can come out perfectly legal and ruinously expensive: the request
router's price is set by how many **sources** — one operation's lane vector on
one tensor — touch the pool in one cycle. Two fit the router's run windows; a
third forces the general crossbar for the whole pool, at roughly five times the
LUTs. In linear attention the third source was `inv`, a broadcast scalar
reading one address per cycle, and by sharing a pool it was costing five times
what the rotation would. `routing.crossbar_blame` names such sources and the
planner splits one out when doing so is legal and cheaper against **both**
device budgets. `inv` ends up in a 1-bank, 128-word, 33-LUT pool of its own.

Even so the greedy is order-dependent, so `plan_memory` runs it as a **two-run
portfolio**: once over the full space, once with write-replication withheld,
keeping the better plan. This is not decoration — without it, adding
`BROADCAST_ON_WRITE` made linear attention *worse than sequential*, because an
early whole-pool mirror cost 128 tiles where a later split cost 36.

**Aliasing** (`alias_allocator.py`) is 2-D packing: time on one axis, address on
the other. Tensors are placed largest-first at the lowest address not colliding
with a G_L neighbour already placed. Two tensors may share an address range
exactly when they are not adjacent in G_L.

**Cost model** (`memory_library.py`). BRAM is counted in real 36 Kb tiles at
legal Xilinx geometries (1×32768 … 36×1024, plus 72×512 for simple-dual-port).
Banking partitions depth and is costed bank-by-bank, so ragged banks are paid
for honestly; replication multiplies the whole banked structure.

This is where a lot of the interesting cost lives. `Kp` — 8,192 words × 32 bit
— costs **8 tiles** unbanked, still 8 at B=8, but **16 at B=16**, because
512-word banks waste half of every 1,024-deep tile, and **64 at B=16/R=4**.
Three quarters of that 8× is geometry, not mirroring.

**Request routing (§24.5).** Synthesis round v0 found the routing network, not
the RAM, dominates a pool's fabric: 21,552 LUTs for a 16-bank pool against zero
for its block RAMs. A general crossbar is O(banks × nreq) muxes because it must
realise an arbitrary permutation of requests onto banks. Most access is not
arbitrary, and `compiler/barrierflow/analysis/routing.py` decides which of three networks a pool can
prove it needs:

| Mode | Condition | Cost |
|---|---|---|
| `crossbar` | anything not proven | O(B·n) muxes |
| `rotate` | each source is a unit-stride run | O(log B) stages |
| `stride` | each source is a run at a constant stride `d`, `gcd(d,B)=1` | the same rotation behind fixed wiring |

What makes the cheap networks possible is not that addresses are consecutive
but that **the bank offsets between lanes are fixed at compile time**, with only
the common base moving at runtime. A constant stride gives exactly that, so
`stride` is a constant permutation composed with one barrel rotation — and a
constant permutation is wiring. `rotate` is the `d = 1` case; the RTL shares one
code path for both.

The condition has an edge the analysis must respect: for a power-of-two bank
count the permutation exists only when `d` is **odd**. An even stride collapses
the access onto `B/gcd(d,B)` banks and no network separates it. That is a
banking problem, and the compiler has an answer to it —

**Row-pitch padding (`compiler/barrierflow/solver/pitch_pad.py`).** `kv` reads `Kp` transposed at
stride 64 into 16 banks; `64 mod 16 = 0`, so every lane hits bank 0. Storing
the rows **65 words apart instead of 64** costs one word per row and makes the
stride odd — and since `65 mod 16 = 1`, the access becomes the plain rotation.
A layout constant turns a crossbar into a barrel shifter for 1.6% more memory.
The pass moves every access to the tensor together, and declines outright on a
tensor with any access it does not recognise, because a rewrite that reached
one reader and not another would desynchronise them silently.

Routing is decided per bank function, not once per pool, because `xor_fold`
folds quotient bits back into the bank index and generally destroys the
progression a structured router needs. The compiler checks that property rather
than assuming it, and the RTL asserts the same property at runtime
(`pattern_violation`) rather than trusting the compiler — §24.3's rule, stated
identically in the analysis, the hardware, and both testbenches.

**Coherence policies (§13.1).** Two of the three strategies are pool
properties; one is a graph property, and the distinction matters.

`READ_ONLY` mirrors refuse writes outright. `BROADCAST_ON_WRITE` sends each
write to every replica, so the per-bank admission rule generalises to

```
reads + replicas · writes  ≤  replicas · ports_per_bank
```

which degenerates to `reads + writes ≤ ports` when R = 1. The same rule is
enforced by the exact checker, the per-config oracle and the CP-SAT
constraint — one rule, three enforcement points, no drift.

`COPY_AFTER_PRODUCE` is not a flag on a plan. §13.1's remark is explicit that
"the copy latency *must* enter the schedule as an operation, not as an
annotation", so `compiler/barrierflow/solver/copy_replication.py` performs a DAG rewrite: each
mirror becomes a real tensor produced by a real `COPY` operation with its own
duration, lane choices, port demand and precedence edges, and the consumers are
dealt round-robin across the copies. Everything downstream then handles it with
no special cases, and the copy lands in the makespan when it is on the critical
path. Partial mirroring, the third strategy, is not implemented.

### 1.4 Scheduling

`cpsat_oracle.py` builds a CP-SAT model:

- one optional interval per (operation, config), exactly one selected;
- precedence edges with synchronisation delays;
- **one cumulative resource per pool**, with reads weighted 1 and writes
  weighted R, capacity `R · banks · ports`, in milli-units so fractional rates
  survive;
- global DSP / LUT / FF / BRAM budget constraints;
- configs that fail the exact per-config legality oracle are **forbidden
  outright** (`lit == 0`) — this captures bank conflicts that an aggregate
  cumulative constraint cannot express;
- objective: minimise makespan.

The solver is pinned to a single seeded worker. Multi-worker CP-SAT under a
wall-clock limit returns different equally-optimal solutions depending on
machine load, which made a published table depend on what else the machine was
doing. It is now a function of the model alone — and about 2.5× faster on
linear attention as a side effect.

A `portable` backend exists for environments without OR-Tools: legality-first
config selection, ASAP placement, then conflict-driven delay insertion. It is
labelled `PORTABLE_FEASIBLE` and never claims optimality.

### 1.5 The alternating loop

`optimize.py` runs the outer loop: ASAP schedule → plan memory → validate →
ask CP-SAT to improve the schedule *for that exact topology* → **replan memory
for the new schedule** → keep the best fully-legal design. Replanning after
every scheduler move is what keeps the pair consistent; a schedule validated
against a stale memory plan would prove nothing.

If the topology is illegal and the solver cannot repair it, one serialization
edge is added between independent conflicting operations. Which pair? The one
whose overlap is worth the least, by `estimate_overlap_benefit` (§16: give up
the cheapest overlap). `BarrierFlowGraph.remove_dependence` exists so this is
retractable rather than welded in permanently.

### 1.5b Streaming (§14, optional)

If a producer and its single consumer traverse a tensor in the same order with
no re-reads, the array can become a FIFO. The precedence constraint relaxes
from `s_v >= f_u` to `s_v >= s_u + offset`, and the tensor is never
materialized — so it leaves both G_L and G_P and costs a FIFO instead of a
pool. `compiler/barrierflow/analysis/streaming.py` decides legality by comparing the real address
sequences and sizes the FIFO from the real write-minus-read backlog.

Three things make this harder than it looks, and all three are handled
explicitly:

1. **The offset and depth depend on the endpoint rates.** A 16-lane producer
   feeding a 1-lane consumer backs up sixteen times faster, so a plan computed
   for one configuration is unsound once the solver picks another. Conversion
   therefore *pins* the streamed region to a common rate — which is what
   building a streaming dataflow region means in hardware. The cost is that
   those operations lose their lane freedom.
2. **Depths must be re-derived from the schedule actually chosen.** A consumer
   delayed by another predecessor lets the producer run ahead; the 4-branch
   fork-join really needs depths of 4, 4, 24 and 44 where its candidates were
   sized for 4. `resize_fifos` runs before anything is totalled, and
   `verify_fifo_occupancy` checks the result.
3. **The per-edge benefit test is local, and that is not enough.** Pinning an
   operation with slack to a wide rate can spend the BRAM the critical path
   needed. `optimize_with_streaming` therefore prices the whole thing:
   materialized, plus one streamed design per candidate rate, keeping the best
   legal result.

Per §14's own scope discipline this is an optional orthogonal transformation,
off by default, and not claimed as a contribution.

### 1.6 Emission

`schedule_json.py` emits the complete physical design: every pool with its
class, width, depth, bank count, replica count, bank function, local-address
function and tile cost; every tensor with its base address; every operation
with config index, lane count, start, finish and resources; every dependence;
and the resource totals. `validate_schedule_json` re-checks it standalone —
tensors fit their pools, precedence holds, `external_bram` equals the sum of
pool costs, `makespan` equals the latest finish.

"Complete" is the operative word: if a decision lives only in the compiler's
memory, the emitted design cannot be audited against the plan.

### 1.7 Verification

Three independent checks, all run on every workload:

1. **`verify_physical_memory_mapping`** — every tensor has an allocation inside
   its pool; no two simultaneously-live tensors in a pool have overlapping
   address ranges; the pool passes the exact realizability check.
2. **`validate_schedule_json`** — the emitted description is internally
   consistent.
3. **`verify_fifo_occupancy`** — for streamed edges, which hold no pool and so
   are invisible to the alias replay. Under the final schedule and the selected
   configurations it checks that no consumer reads a token the producer has not
   written (this model has no stalls) and that the backlog never exceeds the
   depth the FIFO was sized for.
4. **`simulate_memory_plan`** — the interesting one. It replays the schedule's
   memory traffic against the *actual planned pool arrays* at **event
   granularity**: a region is dirtied at its producer's first write, and a
   consumer must still see valid data at its last read, with reads ordered
   before writes at the same cycle to match the half-open lifetime convention.
   Any read returning something other than what was written is an alias hazard.

   Event granularity is essential. An op-atomic replay reports false hazards:
   in linear attention, `kv` legitimately overwrites `sK`'s storage, because
   `SV`'s first write lands at cycle 8,704 and `sK`'s last read was at 8,393 —
   even though the two operations overlap in time. And the *old* check, which
   compared two topological orders of a pure dataflow graph, could never detect
   anything: two orderings of a pure function are equal by construction.

Plus `compiler/barrierflow/solver/exhaustive.py`, which enumerates **every** (config selection,
start vector) pair for a tiny graph and returns the provable optimum. Start
vectors are normalised to `min(start) == 0`, which is without loss of
generality because every constraint is invariant under a uniform time shift. It
reports `exhausted` so a truncated search never claims optimality.

---

## 2. A worked trace: linear attention

`N=128, Df=Dv=64`, target `xc7a100t`. Six operations, nine tensors.

**The DAG.** `kv` (35,078 cycles) and `ksum` (537) are independent and both read
`Kp`. `num` (35,334) depends on `kv`; `den`/`inv` depend on `ksum`; `out` (529)
joins. Critical path `kv → num → out` = **70,941** cycles; the sum of all
latencies = 72,557.

**So the speedup ceiling is 1.023×** — `ksum`, `den` and `inv` total 1,616
cycles against 68,796 cycles of slack. This is a property of the workload.

**Port pressure.** In the ASAP schedule, `kv` and `ksum` overlap and both read
`Kp` at 16 lanes each: 32 reads/cycle from a structure offering 2. **6,340 of
70,941 cycles (8.9%) are not port-realizable.**

**What the planner does.** Starting from one pool, it ends at three:

| Pool | Tensors | B | R | Function | Policy | BRAM36 |
|---|---|---:|---:|---|---|---:|
| `pool_0` | V, Qp, SV, sK, num, den, out | 16 | 1 | cyclic mod | — | 32 |
| `pool_1` | Kp | 16 | 4 | xor-fold | read-only | 64 |
| `pool_2` | inv | 1 | 1 | cyclic mod | — | 1 |

`Kp` gets a 4-way read-only mirror — the replication requirement §22.2 derives
by hand, found here by search and confirmed against the bound. `inv` is split
out into a single tile because that is cheaper than banking `pool_0` harder.

**What aliasing buys.** `num` sits on top of `V`, `out` on top of `Qp`, `sK`
inside the tail of the pool — 45,376 words of distinct buffers packed into
28,800, recovering 16 BRAM tiles.

**What CP-SAT does.** It drops `ksum`, `den` and `inv` to 1 lane. They have
68,796 cycles of slack, so it costs nothing, and it lowers their port demand
enough that `pool_2` needs no banking at all — 1 tile instead of 4. That is the
joint schedule-memory co-optimisation working: lane width traded for memory
cost on the operations where latency is free.

**Result:** 70,941 cycles — the lower bound, exactly — with 0 illegal cycles,
131 BRAM36 of 135, 49 DSP, `OPTIMAL`, and all three verifications passing.

---


## 3. Where to look first

| If you want to… | Read |
|---|---|
| understand the central legality test | `compiler/barrierflow/analysis/port_pressure.py::check_pool_realizability` |
| understand what a repair costs | `compiler/barrierflow/models/memory_library.py::tile_cost` |
| see the search | `compiler/barrierflow/solver/memory_planner.py::_plan_once` |
| see the scheduling model | `compiler/barrierflow/solver/cpsat_oracle.py::_ortools_solve` |
| see the joint loop | `compiler/barrierflow/solver/optimize.py::optimize` |
| convince yourself the plan is safe | `compiler/barrierflow/verify/golden.py::simulate_memory_plan` |
| convince yourself the schedule is good | `compiler/barrierflow/solver/exhaustive.py::solve_exhaustive` |
| add a workload | `compiler/barrierflow/experiments/multiquery_attention.py` (shortest complete example) |
| run the hardware flow | [`EXPERIMENTS.md`](EXPERIMENTS.md) §3 and its Vivado runbook |
| see a MemoryPlan as hardware | `rtl/rtl/bf_pool.sv` |
| understand FIFO conversion | `compiler/barrierflow/analysis/streaming.py::stream_plan` |
| understand copy replication | `compiler/barrierflow/solver/copy_replication.py::apply_copy_after_produce` |
