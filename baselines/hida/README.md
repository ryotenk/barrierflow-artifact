# HIDA — source-level analysis

HIDA is the closest prior tool to this work, and the paper's largest
novelty risk is the objection "HIDA already does this". This directory settles
that question at the source, rather than by benchmarking: a throughput
comparison against a tool whose backend *is* Vitis HLS would measure backend
quality rather than the research question.

Inspecting the compiler that generates the structural IR is stronger and more
checkable than inspecting one instance of its output, so that is what was
done.

**Subject:** ScaleHLS-HIDA, `github.com/UIUC-ChenLab/ScaleHLS-HIDA`, revision
`fd79f6c946593c290d6d285c2a2efcab72fbe9c6` (24 Mar 2025). Source excerpts in
this directory.

---

## The question

The paper concedes — correctly, and explicitly — that *"a claim that prior tools
ignore memory ports would be incorrect."* HIDA models buffers with ports. The
question is narrower:

> When two operations that a graph scheduler chose to overlap read the same
> buffer, does HIDA treat the resulting port demand as a **constraint to
> optimize against**, or as a **violation to eliminate**?

## The answer

**A violation to eliminate, unconditionally, by duplicating the buffer.**

`lib/Transforms/Dataflow/EliminateMultiConsumer.cpp` — the whole decision:

```cpp
auto consumers = getDependentConsumers(output, node);
if (consumers.size() < 2)
  continue;
...
// Insert a buffer for each consumer.
for (auto consumer : consumers) {
  auto buffer = rewriter.create<BufferOp>(loc, output.getType());
  output.replaceUsesWithIf(
      buffer, [&](OpOperand &use) { return use.getOwner() == consumer; });
  ...
}
// Create explicit copy from the original output to the buffers.
for (auto bufferArg : bufferArgs)
  rewriter.create<memref::CopyOp>(loc, outputArg, bufferArg);
```

Three things about this, all checkable in the file:

1. **The trigger is `consumers.size() >= 2`.** Not port demand, not concurrency,
   not a cost comparison — the count of consumers.
2. **There is no cost model at the decision point.** The file contains **zero**
   occurrences of `cost`, `port`, `estimat`, `resource` or `bram`. It is
   `applyPatternsAndFoldGreedily` over an unconditional rewrite pattern.
3. **The pass's own summary calls it a violation:** *"Eliminate multi-consumer
   violations"* (`include/scalehls/Transforms/Passes.td:100`). It is in the
   default pipeline at `lib/Transforms/Passes.cpp:260` and `:431`.

So HIDA's answer to a shared buffer is copy-after-produce, applied to every
multi-consumer buffer, priced against nothing.

## Why that is the gap

BarrierFlow implements copy-after-produce too (`solver/copy_replication.py`) —
as *one candidate among four*, alongside banking, broadcast mirroring and
selective serialization, priced against a global objective. Measured across
every workload in this project, **copy-after-produce is never chosen**
(`EXPERIMENTS.md` §4.9): it costs storage and 65 cycles of copy latency and buys
nothing that banking plus a broadcast mirror has not already bought.

HIDA takes unconditionally the option BarrierFlow evaluates and rejects.

That is the concrete case `sec:risk1` asks for: *"a concrete case where
HIDA/Stream-HLS permit or choose a graph schedule but do not optimize the exact
physical port/replication/lifetime trade-off BarrierFlow targets."*

## Two supporting findings

**Port accounting is per-function, and resets between them.** HIDA does model
ports properly *within* a function, with the same primitive taxonomy this
project uses:

```cpp
if (isRam1P(memrefType))        info.rdwrPort = 1;
else if (isRam2P(memrefType))   info.rdwrPort = 1, info.rdPort = 1;
else if (isRamT2P(memrefType))  info.rdwrPort = 2;
else if (isRamS2P(memrefType))  info.rdPort = 1, info.wrPort = 1;
```

tracked per schedule level in `memPortInfosMap[begin][memref]`, pushing an
access later until ports are free
(`QoREstimation_estimateLoadStoreTiming.cpp.excerpt`). This is genuine port
realizability, and it is why the paper must not claim HIDA ignores ports.

But `estimateFunc` begins by clearing that map:

```cpp
void ScaleHLSEstimator::estimateFunc(func::FuncOp func) {
  initEstimator(func.front());     // memPortInfosMap.clear()
```

and each dataflow node becomes its own function
(`lib/Transforms/Dataflow/ConvertDataflowToFunc.cpp`), estimated independently
(`QoREstimation.cpp:571`). **Two concurrent nodes therefore never accumulate
port demand against each other** — which is consistent, because by the time
estimation runs, `EliminateMultiConsumer` has already guaranteed no buffer has
two consumers.

**HIDA says so itself.** `calculateResource`:

```cpp
// TODO: For now, we consider the resource utilization of sub-fuctions are
// static and not shareable. But actually this is not the truth. The
// resource can be shared between different sub-functions to some extent,
// whose shareing scheme has not been characterized by the estimator.
```

## What this does and does not establish

**Does:** HIDA resolves inter-operator buffer sharing by unconditional
duplication, with no cost comparison at the decision point, and its port model
does not span concurrent nodes. Both are read directly from the source of the
default pipeline.

**Does not:** this is not a measured head-to-head. No HIDA design was built,
synthesized or timed, and no throughput or area number here is HIDA's. Building
it requires an LLVM/MLIR toolchain that has not been stood up. A reviewer is
entitled to ask for the measurement, and the honest position is that the source
shows the mechanism while a build would show the cost.

It is also one pass in one revision. If HIDA gains a cost model at that decision
point, this finding expires.

## If a reviewer asks for a build

The commitment did not require one, and this analysis stands without it. But if
a reviewer wants the transformation *demonstrated* rather than read, here is the
route, assessed rather than guessed.

**Do not follow `build-scalehls.sh` as written.** It configures
`CMAKE_BUILD_TYPE=DEBUG` over LLVM + MLIR + Clang and builds **two** trees (the
unified one, then Polygeist separately). A debug LLVM build carries full DWARF
over a very large C++ codebase and runs to tens of GB per tree. It also uses an
SSH submodule URL (`git@github.com:hanchenye/Polygeist.git`) that fails without
keys.

**The minimal build that answers the question.** `scalehls-opt` links only MLIR
— `MLIROptLib`, `MLIRHLS`, `MLIRScaleHLSTransforms`, no Clang
(`tools/scalehls-opt/CMakeLists.txt`) — and Polygeist is only the C frontend,
which is unnecessary if the input MLIR is written by hand.

```sh
git clone https://github.com/UIUC-ChenLab/ScaleHLS-HIDA.git
cd ScaleHLS-HIDA
git config submodule.polygeist.url https://github.com/hanchenye/Polygeist.git
git submodule update --init --recursive polygeist   # for llvm-project only

mkdir build && cd build
cmake -G Ninja ../polygeist/llvm-project/llvm \
  -DLLVM_ENABLE_PROJECTS="mlir" \
  -DLLVM_EXTERNAL_PROJECTS="scalehls" \
  -DLLVM_EXTERNAL_SCALEHLS_SOURCE_DIR="$PWD/.." \
  -DLLVM_TARGETS_TO_BUILD="host" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_USE_LINKER=lld \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
ninja scalehls-opt
```

Then write a small MLIR fork--join — one buffer, two consumer nodes, the shape
of `kv` and `ksum` both reading `Kp` — and run the single pass:

```sh
./bin/scalehls-opt -scalehls-eliminate-multi-consumer fork_join.mlir
```

The expected output is one `hls.buffer` per consumer plus a fork `hls.node`
containing `memref.copy` per buffer. That is the literal "generated structural
IR" the commitment names.

**Cost, honestly:** 1--3 hours on 20 cores, and an *estimated* 10--20 GB — that
figure is not measured, and it was the reason the build was deferred. When this
was assessed, `/home` had 24 GB free, which is too thin a margin for an estimate
that could be wrong by a factor of two.

**What a build would not settle.** A measured head-to-head — HIDA's emitted HLS
C++ through Vitis HLS on linear attention — is a different and much larger
exercise, and its result would be confounded: HIDA's backend *is* Vitis HLS,
which `EXPERIMENTS.md` §4.11 already measures. The paper anticipates this:
*"A raw speed comparison against a tool with a different backend measures
backend quality, not the research question."* The cost question it would answer
is already answered on our side — §4.9 measures copy-after-produce, the
transformation HIDA takes unconditionally, and finds it never wins.

---

## Reproducing

```sh
git clone --depth 1 https://github.com/UIUC-ChenLab/ScaleHLS-HIDA.git
cd ScaleHLS-HIDA
sed -n '15,80p'  lib/Transforms/Dataflow/EliminateMultiConsumer.cpp
grep -cin "cost\|port\|estimat\|resource\|bram" \
                 lib/Transforms/Dataflow/EliminateMultiConsumer.cpp   # -> 0
sed -n '100,107p' include/scalehls/Transforms/Passes.td
grep -n "EliminateMultiConsumer" lib/Transforms/Passes.cpp
sed -n '93,145p'  lib/Transforms/Directive/QoREstimation.cpp
sed -n '863,865p' lib/Transforms/Directive/QoREstimation.cpp
```

No build required.
