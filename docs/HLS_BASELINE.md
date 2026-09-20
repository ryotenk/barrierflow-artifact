# HLS baseline — method

> This file is the **method**: the workload specification, the comparability
> caveats, and what the comparison can and cannot claim. The measured result is
> in [`EXPERIMENTS.md`](EXPERIMENTS.md) §4.11 and, per variant, in
> [`../baselines/vitis_hls/FINDINGS.md`](../baselines/vitis_hls/FINDINGS.md).
>
> **Headline:** every HLS configuration that reaches this project's throughput
> exceeds the device; the best that fits is 15x slower. But *not* because HLS
> fails at port contention — it does not. See §1.

## 1. Why this exists — and what stage 1 changed

The strongest objection available to a reviewer:

> *"Vitis HLS already does `#pragma array_partition`. What does BarrierFlow
> add?"*

This file originally set out two claims to test. **Stage 1 has been run, and the
first one is false as written.** Both are restated here as measured, because the
correction is the useful part.

### Claim 1, as originally written — WITHDRAWN

> *HLS does not reason about port realizability across concurrent operations.*

**False.** Given three concurrent reads of one local array, Vitis HLS 2024.1
split it into three banks nobody asked for, reached II=1, and used **fewer**
BRAM18 than the single-reader control (6 against 8, because 1024-word banks pack
better than one 3072-word array). It repeated this on the case built to defeat
it — two different traversal orders over one matrix, which no cyclic or block
factor can separate — again reaching II=1 via an automatic `cyclic 3`.

It also did better than the pragma an experienced user would write. `cyclic
factor=4` — one bank per access, rounded to a power of two — is wrong when the
access offsets are 0, 1024, 2048, because all three are `≡ 0 (mod 4)`. Every
user pragma in the run made the result worse than leaving HLS alone.

### Claim 1, as it survives measurement

> **Vitis HLS does reason about memory port contention between concurrent
> reads, and resolves it automatically by re-banking — but it pays for port
> legality in BRAM, it overpays, and it cannot do any of this to a memory it
> does not own.**

Three things hold that up.

**It overpays, and never revisits the cost.** On the mixed-order case HLS chose
three banks of 1366 words for 4096 words of data — no replication, just
`ceil(4096/3)` — and 1366-word banks waste half a block each: **12 BRAM18 where
8 holds the data.** It picked the factor that fixed the schedule and never asked
what the memory cost.

| mixed-order case | II | BRAM18 |
|---|---:|---:|
| HLS alone | 1 | 12 |
| user pragma `cyclic 4` | 2 | 8 |
| padded pitch 65 | 1 | 16 |
| *what the data needs* | *1* | *8* |

That corner is unreachable **by banking alone**: four banks of exactly 1024
words require pitch 64, and pitch 64 is precisely what puts the transposed pair
in one bank. Any pitch that breaks the collision stops dividing into
BRAM-friendly depths. The remaining lever is the *schedule* — separate the two
streams in time and keep the cheap layout — and HLS will not use it, because it
resolves the conflict where it finds it rather than treating layout, banking and
schedule as one problem.

**It cannot re-bank an interface.** When the array is a top-level argument, HLS
has nothing to rewrite and serialises: II=2 against a target of 1, with no
recourse.

**It refuses concurrent processes outright.** Three `dataflow` processes reading
one array is not analysed for ports at all — it fails to build:

```
[HLS 200-779] Non-shared array 'A' failed dataflow checking:
              it can only have a single reader and a single writer.
```

The documented escape hatch, `#pragma HLS stable`, gives the identical error.
**HLS's answer to two concurrent operations sharing one memory is that you may
not write the program.** The user duplicates the array by hand and pays the
BRAM, or serialises.

**A BarrierFlow pool is exactly this case** — a physical memory shared by
operations that dependence analysis says may overlap. The interface and dataflow
regimes are where the real workload lives; the comfortable auto-partitioned case
is the one HLS is built for.

### Claim 2 — holds, but weakly

Row pitch alone flips a transposed read from II=2 to II=1 under an identical
pragma, and HLS never considers changing a layout. But on the mixed case HLS
reached II=1 without padding and *more cheaply* than with it (12 BRAM18 against
16), so padding beats the pragma-constrained configuration, not HLS's own
strategy. **Do not over-claim this.**

### What this does to the paper's framing

The contribution never rested on HLS being bad. It rests on port realizability
being a distinct constraint that has to be solved *somewhere*, and on solving it
jointly with layout and schedule being cheaper than solving it locally. Stage 1
supports that better than the original claim did, because it shows HLS solving
the problem and **paying 50% more memory than the data needs** while doing so.

---

## 2. Method — probe first, workload second

### Stage 1 — the targeted probe  `[DONE — see `baselines/vitis_hls/`]`

Fifteen variants of one design on `xc7a100tcsg324-1` at 10 ns, every array bound
`ram_t2p impl=bram` so the port count is exactly two. Element type is plain
32-bit `int` and there are three independent accumulators, so the achieved II is
a function of memory ports and nothing else.

| v | case | BRAM18 | banks | II | note |
|---|---|---:|---:|---:|---|
| 1 | 1 read | 8 | 1 | 1 | control |
| 2 | 2 reads | 8 | 1 | 1 | both BRAM ports used |
| 3 | 3 reads, no pragma | **6** | **3** | **1** | auto-partitioned, unprompted |
| 4 | 3 reads + `cyclic 4` | 8 | 4 | **2** | the reflexive pragma; II violation |
| 5 | 3 reads + `cyclic 3` | 6 | 3 | 1 | matches what HLS chose alone |
| 6 | 3 reads, top-level argument | 0 | – | **2** | cannot re-bank an interface |
| 7, 8 | 3 dataflow processes | – | – | – | **ERROR 200-779** |
| 9 | transposed, pitch 64, `cyclic 4` | 8 | 4 | **2** | II violation |
| 10 | transposed, pitch 65, `cyclic 4` | 16 | 4 | 1 | padding fixes II, doubles BRAM |
| 11 | row-major, pitch 64, `cyclic 4` | 8 | 4 | 1 | control: pragma is not inert |
| 12 | mixed orders, no pragma | 12 | 3 | **1** | auto `cyclic 3`; +50% BRAM |
| 13 | mixed orders, `cyclic 4` | **8** | 4 | **2** | cheapest memory, II violation |
| 14 | mixed orders, pitch 65 | 16 | 4 | 1 | padding works, costs most |
| 15 | dataflow + `#pragma HLS stable` | – | – | – | **ERROR 200-779** — hatch does not apply |

Verified against the raw `probe_csynth.rpt` memory tables and per-loop II, not
only the summary: v3's three `1024`-word memories at 2 BRAM18 each are real, and
v4/v6/v13's `ii_achieved: 2` against `ii_target: 1` are real II violations.

**The v4/v5 pair is the argument in miniature.** The three reads are `A[i]`,
`A[i+1024]`, `A[i+2048]`. With `cyclic factor=4` the bank index is `idx mod 4`
and `1024 mod 4 == 2048 mod 4 == 0` — all three land in one bank whatever `i`
is. Factor 3 works because `1024 mod 3 = 1` and `2048 mod 3 = 2`. HLS supplies
the mechanism and leaves the *choice* to the user; the reflexive choice is wrong.

### Stage 2 — the full workload  `[stage 1 supports it; question restated]`

Not "does HLS fail on port contention" — it does not — but **what its automatic
strategy costs in BRAM on the real workload, in the regime where memories are
interfaces and operations are concurrent.** That is measurable against
BarrierFlow's 33 BRAM36 and it is an honest headline.

Three method notes carried forward from stage 1:

1. **Sweep pragmas including the empty set, and report HLS's best.** Every user
   pragma in stage 1 made things worse; a sweep that omits the no-pragma point
   would flatter us.
2. **Build both a monolithic version** (HLS free to re-bank everything) **and a
   dataflow version** (where 200-779 forces manual duplication). The gap between
   them *is* the finding.
3. **Report BRAM and II together.** Either alone can be made to look good.

---

## 3. The workload, exactly

Linear attention, the project's primary worked example.

```
SV  = Kp^T @ V          matmul       (Kp transposed — this is the hard read)
sK  = sum(Kp, axis=0)   reduction
out = (Qp @ SV) / sK    normalize
```

`kv` (producing SV) and `ksum` (producing sK) are **independent and both read
`Kp`**. That fork is the whole point: dependence analysis says they may overlap,
and the port analysis says the memory cannot feed them.

### Dimensions — the published 16-lane point

| | value |
|---|---|
| N (sequence length) | 128 |
| Df (feature dim) | 64 |
| Dv (value dim) | 64 |
| element type | q16.16 fixed point in 32 bits (`ap_fixed<32,16>`) |
| lane options BarrierFlow searched | 1, 2, 4, 8, 16 |
| device | `xc7a100tcsg324-1` |
| clock target | 100 MHz (10 ns) |

Tensor shapes: `Kp` is N x Df, `V` is N x Dv, `Qp` is N x Df, `SV` is Df x Dv,
`sK` is Df, `out` is N x Dv.

Source of truth:
`compiler/barrierflow/experiments/linear_attention.py`.

### What BarrierFlow produced

Two pools:

| pool | contents | depth x width |
|---|---|---|
| pool_0 | Kp, V, Qp, SV, sK, num, out | 28,800 x 32b |
| pool_1 | inv | 128 x 32b |

The seven tensors sharing pool_0 is **lifetime aliasing** — they do not all
exist at once. `inv` is split out because it was a third co-active source on
pool_0 and would have forced the whole pool onto a crossbar.

---

## 4. The numbers to compare against

Measured, round v10, post-route on `xc7a100tcsg324-1` at a 10 ns constraint,
out-of-context per pool:

| | BarrierFlow |
|---|---:|
| BRAM36 | **33** (of 135) |
| LUT | **3,677** (of 63,400) |
| F_max | **114.1 MHz** |
| makespan | 70,941 cycles |

Comparability caveats, to state in the write-up rather than paper over:

* **This is the memory system only.** Compute engines are modelled, not
  synthesized. An HLS design will include arithmetic, so LUT and DSP are **not**
  directly comparable. **BRAM is**, and BRAM is the resource the thesis is
  about.
* BarrierFlow's F_max comes from an out-of-context harness whose critical path
  includes a test XOR tree, so 114.1 MHz is a floor.
* The 70,941-cycle makespan is a model figure, not a measured one. If HLS
  reports latency, compare with that stated clearly.

**The honest headline comparison is BRAM and port-legality, not LUT or speed.**

---

## 5. What to build

Suggested layout, to keep it separable from the rest of the repo:

```
baselines/vitis_hls/
  probe_shared_read.cpp        stage 1, claim 1
  probe_transposed.cpp         stage 1, claim 2
  linear_attention.cpp         stage 2
  linear_attention.h
  run_probe.tcl                vitis_hls batch script
  run_linear.tcl
  README.md                    what was run and what came back
```

Vitis HLS **2024.1**, so modern syntax throughout: `vitis_hls -f script.tcl`,
`#pragma HLS array_partition variable=x type=cyclic factor=8`,
`#pragma HLS unroll factor=N`, `#pragma HLS pipeline II=1`.

Minimum a script must set: `set_part xc7a100tcsg324-1`,
`create_clock -period 10`, `csynth_design`, and export the report. Read
`*_csynth.rpt` for BRAM_18K / DSP / FF / LUT and the achieved II and interval.

Note **BRAM_18K**: HLS reports 18 Kb blocks. Our figures are BRAM36. Divide by
two, and watch for odd counts.

---

## 6. What a finished result looks like

A table like this, plus the source that produced it:

| | Vitis HLS | BarrierFlow |
|---|---:|---:|
| BRAM36 | ? | 33 |
| port-legal at the reported II | ? | yes, by construction |
| F_max | ? | 114.1 MHz |
| latency (cycles) | ? | 70,941 (modelled) |

and one paragraph saying what HLS did with the shared `Kp` read — replicate,
serialize, or refuse — because that sentence is the actual contribution of the
experiment.

---

## 7. Carrying context to the Windows session

Take the whole repository if that is easy. If not, the minimum is:

| file | why |
|---|---|
| `HLS_BASELINE.md` | this file — the plan, the spec, the numbers, and stage 1's result |
| `baselines/vitis_hls/` | stage 1's source, scripts, parsed results and log |
| `EXPERIMENTS.md` | what the project established, and the limits |
| `compiler/barrierflow/experiments/linear_attention.py` | the exact workload |

`PRIMER.md` and `SOLVER_INTERNALS.md` are not needed for this task.

**Seed prompt for the stage-2 session:**

> Read `HLS_BASELINE.md`, especially §1 and §2's stage 2. Stage 1 is done and it
> refuted our original claim: Vitis HLS *does* re-bank arrays automatically to
> resolve concurrent-read port contention, and does it better than a naive
> `cyclic factor=4`. What survives is that it overpays in BRAM, cannot re-bank a
> top-level argument, and refuses concurrent dataflow processes sharing an array
> (`HLS 200-779`).
>
> Stage 2 measures what its automatic strategy costs on the real workload:
> linear attention, N=128, Df=Dv=64, `ap_fixed<32,16>`, `xc7a100tcsg324-1`,
> 10 ns. Build a monolithic version and a dataflow version, sweep pragmas
> *including the empty set*, and report BRAM_18K and II together. Compare
> against BarrierFlow's 33 BRAM36 — and read §4's comparability caveats before
> putting any LUT or DSP number in a table.
>
> `baselines/vitis_hls/` has stage 1's harness; reuse `run_probe.tcl` and
> `parse_probe.py` rather than starting over.

### What stage 2 must not do

Three ways this comparison goes wrong, all avoidable:

1. **Reporting LUT or DSP as a headline.** BarrierFlow's figures are the memory
   system only; an HLS design includes arithmetic. BRAM is the comparable
   resource and the one the thesis is about.
2. **Omitting the no-pragma point from the sweep.** Stage 1 showed every user
   pragma made things worse. A sweep that starts from pragmas would flatter us,
   and a reviewer will find it.
3. **Reporting only the monolithic version.** That is HLS's comfortable case.
   The dataflow version — where 200-779 forces the user to duplicate arrays by
   hand — is the regime a BarrierFlow pool actually lives in, and the gap
   between the two *is* the result.

---

## 7b. Stage 3 — a second workload  `[BUILT, AWAITING WINDOWS]`

Stage 2 answered "what does HLS pay for a 2-way shared read". Stage 3 asks the
same of an **H-way** one: multi-query attention, where every head reads the same
`SV` and `sK`. That is the exact configuration HIDA's `EliminateMultiConsumer`
and Stream-HLS's `SingleStoreMultipleLoads` both resolve by one copy per reader
(see `baselines/hida/`, `baselines/stream_hls/`), so it turns a source-level
finding into a measurable one.

Everything is built and checked: see **`baselines/vitis_hls/STAGE3_RUNBOOK.md`** for
the procedure, the files to carry across, and what each of the 14 variants is
for.

**Dimensions differ from stage 2** — N=64, Df=Dv=32, matching BarrierFlow's
measured multiquery point (round v10) rather than stage 2's 128/64/64.

**The planner was run before the harness shipped, and it set the shape of the
experiment.** On `xc7a100t` the workload closes only at H <= 2; at H >= 3 it
returns INFEASIBLE. On `xc7a200t`, H = 2/3/4 all close at 32/48/64 BRAM36 --
**+16 per head**, with `SV` held at **two replicas at every head count**. So the
comparison runs H in {1,2} measured on the 100t, and H in {2,3,4} on the 200t
with BarrierFlow predicted rather than measured. Full table and the reasoning in
the runbook §1.

---

## 8. Division of labour

Keep the two machines from diverging:

* **Windows session owns** `baselines/vitis_hls/` and nothing else.
* **Linux session owns** the compiler, the RTL and the docs.
* Stage 1's result has been folded into `EXPERIMENTS.md` §10
  and §1 above. Stage 2's goes the same way — send the parsed results and the
  source, not conclusions, and the claims get written on this side against the
  raw reports.

HLS did turn out to handle the concurrent-port case competently, and the claim
was narrowed rather than buried — see §1. That precedent stands for stage 2: if
the full workload shows HLS matching or beating 33 BRAM36, **report it**. The
contribution does not rest on HLS being bad; it rests on port realizability
being a distinct constraint that has to be solved somewhere, and on solving it
jointly with layout and schedule being cheaper than solving it locally.
