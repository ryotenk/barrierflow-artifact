# Stream-HLS — source-level analysis

Completes the neighbour survey begun in `baselines/hida/`. The positioning
table in the paper gives Stream-HLS "partial" in two columns — *buffer/port
modelling* and *joint schedule + lifetime aliasing*. This directory is the
source-level check behind those two entries.

**Subject:** Stream-HLS, `github.com/UCLA-VAST/Stream-HLS`, revision
`00c6219a82fc710492f4eb44e4f34836dfb19e08` (31 Jul 2025), MIT. Source excerpts
in this directory, quoted verbatim with file and line.

**Result: both "partial" entries are correct, and now they are precise.** In each
column Stream-HLS has exactly one of the two halves. The inspection did not force
a correction to the table; it replaced a guess with a citation.

---

## The question

Same one asked of HIDA, since it is the question the design rests on:

> When two operations that a graph scheduler chose to overlap read the same
> buffer, does the tool treat the resulting port demand as a **constraint to
> optimize against**, or as a **violation to eliminate**?

## The answer

**A violation to eliminate — one full-size private copy per reader.**

`lib/Transforms/ConvertToSingleProducerSingleConsumer.cpp`, pattern
`SingleStoreMultipleLoads` (line 72). The whole decision:

```cpp
if(storeOps.size() == 1 && loadOps.size() > storeOps.size()){
  ...
  for(auto loadOp : loadOps){
    rewriter.setInsertionPoint(allocOp);
    auto newAllocOp = rewriter.create<memref::AllocOp>(
      loc, allocOp.getType().cast<MemRefType>(), allocOp.getAlignmentAttr()
    );
    ...                      // duplicate the producing store into it
    rewriter.replaceOp(loadOp, newLoadOp.getResult());
  }
  rewriter.eraseOp(storeOp);
  rewriter.eraseOp(allocOp);
  return success();
}
```

Four things, all checkable in the file:

1. **The trigger is `loadOps.size() > 1`.** Not port demand, not concurrency, not
   a cost comparison — the count of load operations.
2. **The copy is full-size.** `allocOp.getType().cast<MemRefType>()` — the new
   allocation has the *same type*, so the same shape, as the original. This is
   not a narrowed view or a reuse window.
3. **It duplicates per `affine.load`, not per consumer node.** HIDA's
   `EliminateMultiConsumer` counts *consumers*; this counts *load ops*. Two reads
   of one tensor inside one consumer yield two buffers.
4. **No cost model at the decision point.** `applyPatternsAndFoldGreedily` over
   an unconditional rewrite, enabled in the pass driver at line 864
   (`ConvertToSPSC_driver.cpp.excerpt`).

## Why the duplication is structural, not a missing optimization

This is the part that differs from HIDA, and it is the fairer reading.

For HIDA, duplication is one transformation among many. For Stream-HLS it is
**load-bearing**: it is the enabling step for the architecture the tool exists to
produce. `lib/Transforms/ConvertMemRefsToFIFOs.cpp` converts a buffer to a stream
only under one condition (line 446):

```cpp
// if there is only one load and one store
if(loadOps.size() == 1 && storeOps.size() == 1){
```

So the pipeline is: **duplicate until single-producer-single-consumer → convert
SPSC memrefs to FIFOs → schedule the stream graph.** Nothing can become a stream
until it has exactly one reader. Duplication is the price of admission to the
dataflow architecture, and for a tool whose thesis is "make it all streams" that
is a coherent choice, not an oversight.

It is also exactly where attention breaks. A buffer that *cannot* become a FIFO —
random access, re-read at an unrelated pitch, which is what K and V are under
two consumers at different strides — keeps its duplicate as a **full buffer**.
The tool has converted a port-pressure problem into a capacity problem, and
capacity is the resource its solver does not bound.

## The global solver bounds DSPs and nothing else

`lib/Support/DFG.cpp:2577`, `createCombinedOptimizationPerformanceModel` — the
whole model, in order:

```cpp
declarePermutationVariables(perfModel, *this);
declareTilingVariables(perfModel, *this, tilingLimit);
tilingFactorConstraints(perfModel, *this);
DSPsConstraints(perfModel, *this, DSPs);
...
  startTimeEquation(...);        // st_i
  lastWriteTimeEquation(...);    // lw_i
  firstWriteTimeEquation(...);   // fw_i
...
perfModel << "minimize obj: latency;\n";
```

and the only resource constraint it emits (`DFG.cpp:2361`):

```cpp
addConstraint(perfModel, "totalDSPConst", "totalDSPs", std::to_string(DSPs), "<=");
```

The signature says it too: `createCombinedOptimizationPerformanceModel(fileName,
uint DSPs, uint tilingLimit, uint timeLimitMinutes)` — one resource argument,
and it is DSPs.

This is a genuinely **joint** solve: loop permutation, tiling factors, and node
start/first-write/last-write times are decided together in one Gurobi model
minimising overall latency. That is more joint than HIDA, and the `\checkmark`
on graph-level pipelining is earned. But the feasible region it searches is
bounded by DSP count alone. No BRAM count, no memory ports.

## Port modelling: the vocabulary survived, the estimator did not

`include/streamhls/Dialect/Dataflow/Dataflow.h:39` still carries ScaleHLS's port
taxonomy:

```cpp
enum class MemoryKind {
  LUTRAM_1P = 1, LUTRAM_2P, LUTRAM_S2P,
  BRAM_1P, BRAM_2P, BRAM_S2P, BRAM_T2P,
  URAM_1P, URAM_2P, URAM_S2P, URAM_T2P,
  DRAM
};

bool isRam1P(MemoryKind kind);
bool isRam2P(MemoryKind kind);
bool isRamS2P(MemoryKind kind);
bool isRamT2P(MemoryKind kind);
bool isDram(MemoryKind kind);
```

Those five predicates are the *exact* functions HIDA's `QoREstimation` calls to
set `rdPort`/`wrPort`/`rdwrPort` per schedule level — quoted in
`baselines/hida/README.md`. In Stream-HLS they are **declared and never defined,
and never called**: across `lib/`, `include/` and `tools/`, the five names occur
at those five declaration lines and nowhere else. Every `MemoryKind` use site in
the two emitters (`EmitVivadoHLS.cpp:2125`, `EmitTAPA.cpp:2075`) is commented
out.

The counts, over the project's own source only:

| | occurrences |
|---|---|
| `DSP` / `dsp` | 97, live, in the solver |
| `BRAM` / `URAM` / port predicates | 0 live — declarations and dead comments only |
| `BRAM`/port references in `DFG.cpp` (4,940 lines, the whole solver) | **0** |

So relative to HIDA, Stream-HLS has *less* port modelling, not more: HIDA
genuinely tracks ports per schedule level within a function, and Stream-HLS
inherited the type vocabulary while dropping the estimator that consumed it.
"partial" in the *buffer/port modelling* column is therefore right, and it
resolves cleanly: **buffers yes, ports no.**

What Stream-HLS *does* model on the memory side is **size**. `fw`/`lw`
(first-write, last-write) per node set how much of a producer's output must be
resident before a consumer may start, which sizes the FIFOs; and
`MinimizeBufferSizes.cpp` shrinks individual buffers by finding an inner loop
index the accesses do not depend on.

## Lifetime: reuse within a buffer, never sharing between buffers

The second "partial". `MinimizeBufferSizes.cpp`'s enabled pattern is
`MinimizeLocalBuffersNoPartition` (line 227), and the name is accurate. It walks
the inner half of a 6-deep perfectly-nested loop band looking for an induction
variable that appears in no load's and no store's access map:

```cpp
if(band.size() != 6)      return failure();
if(!isPerfectlyNested(band)) return failure();
...
if(!isUsed){ reuseIdx = i; break; }
```

That is **intra-buffer** footprint reduction — collapse the dimension this buffer
does not actually range over. It is not inter-buffer sharing.

Across the whole project source there are **five** occurrences of any liveness
concept, and zero of `interference`, `lifetime`, or `LiveRange`:

```
lib/Transforms/CreateDataflowFromAffine.cpp:12   #include "mlir/Analysis/Liveness.h"
lib/Transforms/CreateDataflowFromAffine.cpp:157  Liveness(task).getLiveIn(&task.getBody().front())
lib/Dialect/Dataflow/Dataflow.cpp:12             #include "mlir/Analysis/Liveness.h"
lib/Dialect/Dataflow/Dataflow.cpp:208            Liveness(*this).getLiveIn(...)
lib/Dialect/Dataflow/Dataflow.cpp:213            Liveness(*this).getLiveIn(...)
```

All three call sites are `getLiveIn` on a block, used to decide which SSA values
must cross into a dataflow task as arguments — region formation, not storage
reuse. **No two buffers with disjoint lifetimes are ever placed in the same
memory.**

So the *joint schedule + lifetime aliasing* column also resolves into its two
halves: **joint schedule yes — emphatically — aliasing no.**

## What this establishes

The concrete case `sec:risk1` asks for, now for the second of the two tools it
names:

> *"a concrete case where HIDA/Stream-HLS permit or choose a graph schedule but
> do not optimize the exact physical port/replication/lifetime trade-off
> BarrierFlow targets."*

Stream-HLS chooses a graph schedule by solving permutation, tiling, and timing
jointly against a DSP budget — and reaches that schedule by first duplicating
every multiply-read buffer full-size, unpriced. The replication decision is made
before the solver runs and is invisible to it. BarrierFlow prices that same
duplication as one candidate among four (`solver/copy_replication.py`) and,
across every workload in this project, never chooses it (`EXPERIMENTS.md` §4.9).

Both neighbours take unconditionally the option BarrierFlow evaluates and
rejects. They arrive there by different routes — HIDA to satisfy a
multi-consumer rule, Stream-HLS to satisfy a single-consumer precondition for
FIFO conversion — and the second route makes it architectural rather than
incidental.

## What this does not establish

Not a measured head-to-head. No Stream-HLS design was built, synthesized, or
timed; no number here is Stream-HLS's. The build was not attempted and is not
needed for the claim, which is about what the compiler decides, not how fast its
output runs.

It is also one revision. If Stream-HLS prices replication or bounds BRAM in the
MILP, this finding expires.

One fairness note worth keeping in view: Stream-HLS targets all-streaming
dataflow on large devices (its artifact evaluates on U280-class parts), where
duplicating a streamed producer is a fork and costs little. The finding here is
not that the choice is wrong for its target; it is that the choice is made
without a price, which is what makes it wrong for a device where 135 BRAM tiles
is the whole budget.

## If a reviewer asks for a build

Cheaper than the HIDA route, and the repository is self-contained. `streamhls-opt`
needs MLIR only; the C frontend (Polygeist) is unnecessary if the input MLIR is
written by hand. The relevant script is `build-streamhls.sh`, with
`build-llvm.sh` first; note that the artifact tree `FPGA2025_Artificats/` is
~925 MB of the ~970 MB checkout and can be excluded.

```sh
git clone --depth 1 https://github.com/UCLA-VAST/Stream-HLS
# build LLVM/MLIR Release per scripts/build-llvm.sh, then scripts/build-streamhls.sh
./bin/streamhls-opt -streamhls-convert-to-single-producer-single-consumer fork_join.mlir
```

Write a small MLIR fork--join — one `memref.alloc` stored once and loaded by two
consumers, the shape of `kv` and `ksum` both reading `Kp`. Expected output: two
`memref.alloc` of the same type as the original, each with its own copy of the
producing store, and the original erased. The pass's own lit test
(`test/Transforms/convert-to-single-producer-single-consumer.mlir`) is the
smallest working input.

The MILP is also inspectable without a full build: `CombinedOptimization` writes
`<name>_combined.mod` in AMPL before invoking Gurobi, so the emitted model can be
read directly. There is no BRAM or port constraint in it to find.

---

*Companion to `baselines/hida/`. Together these discharge the `sec:risk1`
commitment for both tools it names.*
