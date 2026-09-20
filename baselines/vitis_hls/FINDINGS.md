# Vitis HLS baseline — findings

Vitis HLS 2024.1, `xc7a100tcsg324-1`, 10 ns target, 26 syntheses across two
stages: a targeted three-reader probe, and the full linear-attention workload
at fourteen pragma variants. This is the evidence behind §V-H and Table V of
the paper.

**What this comparison claims, and what it does not.** BRAM and port legality
are the comparable columns; LUT is not, because BarrierFlow's compute
datapaths are modelled rather than built. Vitis HLS *does* resolve contention
within one function — see §5 below, where it out-banks the pragma an
experienced user would write. The limit it runs into is concurrency: two
processes reading one array under `DATAFLOW` is refused outright
(`[HLS 200-779]`).

Method and rationale: [`../../docs/HLS_BASELINE.md`](../../docs/HLS_BASELINE.md).

---
## 3. The headline comparison

Linear attention, N=128, Df=Dv=64, `ap_fixed<32,16>`, `xc7a100tcsg324-1`
(270 BRAM18, 63,400 LUT), 10 ns.

| | BRAM36 | cycles | fits the part? |
|---|---:|---:|---|
| HLS best that fits and holds all tensors | 38 | 1,073,364 | yes |
| HLS fastest of any kind (16 lanes) | 330 | 37,085 | **no — 244% of BRAM** |
| HLS fastest that is port-legal *and* concurrent | 178 | 49,185 | **no — 131%** |
| **BarrierFlow** | **33** | 70,941 (modelled) | **yes** |

**Every HLS configuration that reaches this project's throughput exceeds the
device. The best that fits is 15× slower, and the rest are slower still
(15.0–15.7× across the seven fitting variants).**

On memory-time product — BRAM36 × cycles, the only single figure that compares
points at different throughputs — BarrierFlow's 2.3M beats HLS's best result of
any kind (8.7M) by **3.7×**, and its best that actually fits the part (40.8M) by
**17×**.

## 4. Two things the write-up must not do

**Do not fold the footprint gap into the port argument.** HLS allocates 45,248
words where the pools use 28,928 — **1.57×** — because HLS never overlays two
tensors in one memory whatever the pragmas. That is **lifetime aliasing**. It is
a real and separate contribution; presenting it as evidence about ports is
double-counting and a reviewer will catch it.

| | 32-bit words |
|---|---:|
| every tensor allocated separately | 45,248 |
| BarrierFlow's two pools | 28,928 |
| smallest comparable HLS variant, internal arrays + `out` | 45,312 |

**Do not quote the over-capacity variants as post-route.** Five configurations
exceed the part. Their figures are csynth estimates for designs that were never
placed or routed — enough to establish they do not fit, nothing more. And every
latency ratio in §3 is measured HLS cycles against this project's **modelled**
70,941-cycle makespan, per `HLS_BASELINE.md` §4. Say so in the text.

## 5. Objections closed by measurement

Each was a real threat to the framing and each was measured rather than argued:

* **"An expert would just fuse `kv` and `ksum`."** Fusing them changes BRAM and
  latency by nothing — identical to the cycle, at both pragma levels tested.
  `ksum` is 8,192 iterations against `kv`'s 524,288, so it is 0.8% of runtime.
* **"You denied HLS its 2D array idiom by using flat pools."** A flat pool at
  row pitch is identical to 2D arrays — 75 BRAM18 and 1,073,364 cycles, both.
* **"You wrote the C++ to lose."** The arithmetic is byte-identical across all
  14 stage-2 variants; only `#pragma` lines and array declarations differ. The
  sweep includes the empty pragma set — and the near-empty set wins outright,
  which is the opposite of what rigging produces.

---

## 6. Stage 1 — the targeted probe

### What it tests

One array, several readers, more accesses per cycle than the ports allow.
`probe_shared_read.cpp` holds 15 variants selected by `-DPROBE_V=<n>`; the top
function is always `probe`.

Two choices keep the measurement clean. The element type is plain 32-bit `int`
rather than `ap_fixed<32,16>` — same width, so BRAM figures carry over, but
integer add has no latency worth scheduling around, making achieved II a
function of memory ports alone. And three independent accumulators are used, not
one, so no loop-carried add sits on the critical recurrence.

Every array is bound `bind_storage type=ram_t2p impl=bram`: a true dual-port
block RAM, **exactly two ports**. The unreplicated footprint of the 3072×32
array is 6 BRAM18. So BRAM18=6 with II>1 means it serialised; 12 or 18 means it
replicated; a csynth error means it refused.

### Results

| v | case | BRAM18 | banks | bank depth | II | |
|---|---|---:|---:|---:|---:|---|
| 1 | 1 read, no pragma | 8 | 1 | 3072 | 1 | control |
| 2 | 2 reads, no pragma | 8 | 1 | 3072 | 1 | both BRAM ports used |
| 3 | 3 reads, disjoint thirds, no pragma | **6** | **3** | 1024 | **1** | auto-partitioned, unprompted |
| 4 | 3 reads + `cyclic factor=4` | 8 | 4 | 768 | **2** | II violation |
| 5 | 3 reads + `cyclic factor=3` | 6 | 3 | 1024 | 1 | matches what HLS chose alone |
| 6 | 3 reads, top-level argument | 0 | – | – | **2** | II violation; cannot re-bank an interface |
| 7 | 3 dataflow processes, argument array | – | – | – | – | **ERROR 200-779** |
| 8 | 3 dataflow processes, local array | – | – | – | – | **ERROR 200-779** |
| 9 | transposed read, pitch 64, `cyclic 4` | 8 | 4 | 1024 | **2** | II violation |
| 10 | transposed read, pitch 65, `cyclic 4` | 16 | 4 | 1040 | 1 | padding fixes II, doubles BRAM |
| 11 | row-major read, pitch 64, `cyclic 4` | 8 | 4 | 1024 | 1 | control: the pragma is not inert |
| 12 | **mixed orders, pitch 64, no pragma** | 12 | 3 | 1366 | **1** | auto `cyclic 3`; +50% BRAM |
| 13 | mixed orders, pitch 64, `cyclic 4` | **8** | 4 | 1024 | **2** | II violation; cheapest memory |
| 14 | mixed orders, pitch 65, `cyclic 4` | 16 | 4 | 1040 | 1 | padding works, costs most |
| 15 | 3 dataflow processes + `#pragma HLS stable` | – | – | – | – | **ERROR 200-779** — hatch does not apply |

### The evidence behind v3

The Memory table, not the summary, is what settles it:

```
|A_U    |A_RAM_T2P_BRAM_1R1W| 2 BRAM18| 1024 words|
|A_1_U  |A_RAM_T2P_BRAM_1R1W| 2 BRAM18| 1024 words|
|A_2_U  |A_RAM_T2P_BRAM_1R1W| 2 BRAM18| 1024 words|   3 banks
```

Three banks, unprompted, for an array declared as one.

### Readings

**The user's pragma is what breaks it (v3 → v4, v12 → v13).** `cyclic factor=4`
is the factor anyone reaches for — one bank per access, rounded to a power of
two — and in both cases it suppressed a better solution HLS had already found.
6 BRAM18 at II=1 became 8 at II=2; 12 at II=1 became 8 at II=2.

**Port legality is bought with memory, and the price is not optimised.** v12's
three banks are 1366 words deep for 4096 words of data — no replication, just
`ceil(4096/3)`, and 1366-word banks waste half a block each. HLS chose the
factor that fixed the schedule and never asked what it cost the memory:

| | II | BRAM18 |
|---|---:|---:|
| HLS alone (v12) | 1 | 12 |
| user pragma (v13) | 2 | 8 |
| padded pitch (v14) | 1 | 16 |
| *what the data needs* | *1* | *8* |

That corner is unreachable **by banking alone**, and the reason is structural:
four banks of exactly 1024 words require 4096 words, i.e. pitch 64 — and pitch
64 is precisely what puts the transposed pair in one bank. Any pitch that breaks
the collision (65, 66, 68) stops dividing into BRAM-friendly depths. The only
remaining lever is the schedule, and HLS resolves the conflict where it finds it
rather than treating layout, banking and schedule as one problem.

**Two regimes where HLS does not solve the problem at all, and these are the
ones that matter.** A top-level array argument (v6) is a memory HLS does not
own, so it cannot re-bank it and serialises. Three concurrent processes reading
one array (v7, v8) is not analysed at all — it is refused. v15 gave it the
documented escape hatch, `#pragma HLS stable variable=A`, and the error is
identical. A BarrierFlow pool is exactly this case.

**Claim 2 holds but weakly.** Row pitch alone flips the transposed read from
II=2 to II=1 under an identical pragma (v9 → v10), and HLS never considers
changing a layout. But on the mixed case HLS reached II=1 without padding and
*more cheaply* than with it — 12 BRAM18 against 16 — so padding beats the
pragma-constrained configuration, not HLS's own strategy. Do not over-claim it.

---

## 7. Stage 2 — the full workload

### The operator

Linear attention exactly as
`compiler/barrierflow/experiments/linear_attention.py`
builds it:

```
kv   : SV[d][v]  = sum_n Kp[n][d] * V[n][v]      (Kp read transposed)
ksum : sK[d]     = sum_n Kp[n][d]
num  : num[n][v] = sum_d Qp[n][d] * SV[d][v]
den  : den[n]    = sum_d Qp[n][d] * sK[d]
inv  : inv[n]    = 1 / den[n]
out  : out[n][v] = num[n][v] * inv[n]
```

Dependences `kv→num`, `ksum→den`, `den→inv`, `num→out`, `inv→out`.

**There are two independent forks, not one**, and both are shared-read hotspots:
`kv ∥ ksum` both read `Kp`, and `num ∥ den` both read `Qp`. The plan document
mentions only the first.

### The argument the sweep is built to test

To get the overlap BarrierFlow schedules, an HLS user must use `dataflow`;
`dataflow` forbids a two-reader array; so they must duplicate `Kp` and `Qp` by
hand. **That duplication is the price HLS charges for concurrency BarrierFlow
gets by scheduling.** Variants 10 and 11 are that measurement; the rest
establish the floor it is measured against.

### Guarding against "the C++ was written to lose"

Per §2's three mitigations in the plan, plus one stage 1 forced:

1. the source is in the repo;
2. the loop nests are the canonical triple-loop matmul and canonical reduction,
   in the pragma vocabulary Xilinx's examples use, not a hand-tuned variant;
3. the pragmas are swept and **HLS's best result is the one quoted**;
4. **the empty pragma set is in the sweep**, because stage 1 showed `cyclic
   factor=4` was worse than saying nothing.

### Results

| v | variant | BRAM18 | BRAM36 | %dev | latency | LUT* | %LUT | fits? | BRAM36×cyc |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | A0 no pragmas | 178 | 89 | 66% | 545,113 | 23,403 | 37% | **NO**‡ | 48.5M |
| 2 | A1 pipeline | 75 | 38 | 28% | 1,073,364 | 5,287 | 8% | yes | 40.8M |
| 3 | A2 + cyclic 4 dim=2 | 75 | 38 | 28% | 1,110,345 | 5,358 | 8% | yes | 42.2M |
| 4 | A3 + complete dim=2 | 275 | 138 | **102%** | 1,114,441 | 15,238 | 24% | **NO** | 153.8M |
| 5 | A4 + complete dim=2 + unroll 8 | 467 | 234 | **173%** | 37,181 | 214,235 | **338%** | **NO** | 8.7M |
| 6 | A5 kv/ksum fused | 75 | 38 | 28% | 1,073,364 | 5,208 | 8% | yes | 40.8M |
| 7 | A6 fused + complete dim=2 | 275 | 138 | **102%** | 1,114,441 | 14,300 | 23% | **NO** | 153.8M |
| 8 | B1 interfaces | 27 | 14 | 10% | 1,065,166 | 4,674 | 7% | yes† | 14.9M |
| 9 | B2 interfaces + complete dim=2 | 83 | 42 | 31% | 1,106,244 | 10,282 | 16% | yes† | 46.5M |
| 10 | C1 dataflow, Kp and Qp shared | – | – | – | **REFUSED** | – | – | – | – |
| 11 | C2 dataflow + duplication | 211 | 106 | 78% | 1,064,986 | 5,341 | 8% | yes | 112.9M |
| 12 | D1 flat pool layout | 75 | 38 | 28% | 1,073,364 | 4,929 | 8% | yes | 40.8M |
| 13 | A7 16 lanes, tailored cyclic-16 | 659 | 330 | **244%** | 37,085 | 25,605 | 40% | **NO** | 12.2M |
| 14 | C3 16 lanes + dataflow + duplication | 355 | 178 | **131%** | 49,185 | 19,686 | 31% | **NO** | 8.8M |
| — | **BarrierFlow** (post-route, memory only) | 66 | **33** | 24% | **70,941** (modelled) | 3,677* | 6% | **yes** | **2.3M** |

† v8/v9 keep `Kp`/`V`/`Qp` outside the design as interfaces, so they store a
third of the data and are not footprint-comparable. Everything else holds all
of it.

‡ **Corrected on review.** v1 was originally marked "fits". It does not: 260
DSP48 against the part's 240 (108%). BRAM and LUT were checked, DSP was not.
The correction strengthens the result — one fewer HLS configuration fits, and
it was the second-fastest of those under the BRAM budget. Every other row
marked "yes" uses 8–16 DSP and is unaffected; v5, v13 and v14 also exceed DSP
(215%, 215%, 110%) but were already marked NO on BRAM.

\* LUT is **not** a comparison, per `HLS_BASELINE.md` §4 — BarrierFlow's figure
is the memory system with compute engines modelled rather than synthesized. It
appears only as a feasibility flag, and it earned its place: v5 reports 214,235
LUT on a 63,400-LUT part (338%), which is the memory having migrated out of BRAM
into LUTRAM. A BRAM figure from that variant would be meaningless.

### The 200-779 refusal, and what the workaround costs

Confirmed on the real operator, on **both** shared arrays at once:

```
ERROR: [HLS 200-779] Non-shared array 'Kp_l' failed dataflow checking:
       it can only have a single reader and a single writer.
ERROR: [HLS 200-779] Non-shared array 'Qp_l' failed dataflow checking: ...
```

The forced workaround costs more than the duplication. v2 → v11 is 75 → 211
BRAM18, and only about 32 of that is the two arrays copied by hand. The rest is
Vitis **ping-pong buffering every dataflow channel**: each 8,192-word array goes
from 16 to 32 BRAM18 with its `Words` column unchanged at 8,192.

```
 75 BRAM18   v2, sequential
107 BRAM18   + manual duplication of Kp and Qp (forced by 200-779)
211 BRAM18   + automatic ping-pong on every channel
```

At one lane that 2.8× bought 0.8% (1,073,364 → 1,064,986 cycles). At sixteen
lanes (v14) it is better spent — 49,185 cycles — but the design no longer fits.

**Read `BRAM_18K`, never `Words`, as the storage figure for any dataflow
variant.** The parser prints a caution to this effect.

### Expert-tailored banking still did not produce a legal schedule

v13 and v14 bank each array on the dimension its unrolled access actually varies
over: `Kp` and `V` on dim 1 because `kv` unrolls `n`; `Qp` on dim 2 and `SV` on
dim 1 because `num` unrolls `d`. One factor on one dimension cannot serve both
ops, so this is already more care than a pragma sweep would find. It still was
not enough:

```
WARNING: [HLS 200-885] II Violation in module 'op_kv'  (loop KV_D_KV_V):
         unable to schedule load 'V_11_load' / 'Kp_11_load_2'
WARNING: [HLS 200-885] II Violation in module 'op_num' (loop NM_N_NM_V):
         unable to schedule load 'SV_12_load'
```

This is the finding that survives from the original claim 1 in its narrow,
defensible form: **port realizability is a distinct constraint, and HLS's
per-array pragma vocabulary cannot express its solution.** HLS detects the
conflict and reports it; what it cannot do is choose a banking and a schedule
together such that the conflict does not arise.

### The recommended idiom is the worst thing you can do

`complete dim=2` is what Xilinx's own matmul examples use. Without a matching
unroll it produces 64 memories that still serve one access per cycle:

| | BRAM18 | latency |
|---|---:|---:|
| v2 pipeline only | 75 | 1,073,364 |
| v3 + cyclic 4 dim=2 | 75 | 1,110,345 |
| v4 + complete dim=2 | 275 | 1,114,441 |

3.7× the BRAM, 3.8% *slower*, and over device capacity. Stage 1's lesson holds
on the real workload: **the pragma sweep must include the empty set**, and here
the near-empty set wins outright — v1, with no pragmas at all, is 2× faster than
the pipelined v2, having partitioned into 133 banks unprompted.

---

## 8. Honest limits

* **One workload, one size.** Linear attention at N=128, Df=Dv=64. Nothing here
  shows the ratios hold at other N, other Df, or on another operator.
* **The fastest HLS points were never placed or routed.** v4, v5, v7, v13 and
  v14 exceed the part. Their numbers are csynth estimates for designs that do
  not exist. Sufficient to establish they do not fit; not post-route figures.
* **Latency ratios inherit our own caveat.** Measured HLS cycles against a
  *modelled* 70,941-cycle makespan; BarrierFlow's 114.1 MHz is an
  out-of-context floor whose critical path includes a test XOR tree.
* **Memory systems only.** HLS's designs include synthesized arithmetic;
  BarrierFlow's do not. This is why BRAM, not LUT or DSP, carries the argument.
* **"Production HLS flow" means Vitis HLS alone.** HIDA, ScaleHLS and Stream-HLS
  remain uninstallable here.


## 11. Running it

Needs Vitis HLS 2024.1; no Vivado round.

```bat
cd C:\BarrierFlow\baselines/vitis_hls
call C:\Xilinx\Vivado\2024.1\settings64.bat
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

vitis_hls -f run_probe.tcl  > probe_run.log  2>&1
python parse_probe.py

vitis_hls -f run_linear.tcl > linear_run.log 2>&1
python parse_linear.py
```

Subsets via `set PROBE_VARIANTS=3 4 5` or `set LA_VARIANTS=13 14`; clear with
`set PROBE_VARIANTS=` afterwards or a later full run is silently restricted.
Both parsers re-read reports already on disk, so re-running them after a parser
change costs seconds and no synthesis.

---
