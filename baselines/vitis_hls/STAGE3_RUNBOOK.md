# Stage 3 — multi-query attention through the HLS harness

**Runbook for the Windows machine.** Everything here is built and checked; the
Windows session runs it and copies results back.

Stage 2 measured linear attention, whose shared-read fork is **2-way**. This is
the same experiment on a fork that is **H-way**, and the H axis is the point.

---

## 1. Why this run exists

Two compilers have now been read at source (`../baselines/hida/`,
`../baselines/stream_hls/`). Both answer "two operations read one array" the same
way — **duplicate the array, once per reader, without pricing it**:

| tool | pass | trigger | action |
|---|---|---|---|
| HIDA | `EliminateMultiConsumer` | `consumers.size() >= 2` | one buffer per consumer + copies |
| Stream-HLS | `SingleStoreMultipleLoads` | `loadOps.size() > 1` | one **full-size** alloc per load |

Reading source shows the *mechanism*. It cannot show the *cost*. This run does,
on a workload where every head reads the same `SV` and `sK`:

```
kv    : SV = Kp^T @ V          shared, computed once
ksum  : sK = sum(Kp, axis=0)   shared
per head h:  num_h = Qp_h @ SV      <-- ALL H heads read SV
             den_h = Qp_h @ sK      <-- ALL H heads read sK
proj  : out = acc_0 + ... + acc_{H-1}
```

**Dimensions are N=64, Df=Dv=32 — not stage 2's 128/64/64.** These are the
dimensions BarrierFlow's measured multiquery point used, so H=2 compares
like-for-like against round v10 rather than against a re-scaled design.

### Read this before planning the sweep: which part, at which H

BarrierFlow's planner was run at every head count on both device targets before
this harness shipped.

| part | H | legal | design BRAM | mem BRAM36 | pools |
|---|---:|---|---:|---:|---:|
| `xc7a100t` | 2 | **yes** | 114 / 135 | 32 | 2 |
| `xc7a100t` | 3 | **no** | 292 / 135 | 176 | 10 |
| `xc7a100t` | 4 | **no** | 358 / 135 | 192 | 12 |
| `xc7a200t` | 3 | **yes** | 164 / 365 | 48 | 2 |
| `xc7a200t` | 4 | **yes** | 214 / 365 | 64 | 3 |

**The H axis is clean, on a part with headroom.** Memory cost is 32 / 48 / 64
BRAM36 at H = 2 / 3 / 4 — **+16 per head**, which is one extra 16-bank pool
holding that head's `inv` tensor. And the number that matters for this
comparison:

> `SV` and `sK` stay in **one pool at R=2 replicas at every H.** Two replicas
> serve four heads, because 4 heads × 16 requests = 64 = 2 replicas × 16 banks
> × 2 ports. **BarrierFlow never makes one copy per reader.**

That is the contrast with `EliminateMultiConsumer` and
`SingleStoreMultipleLoads`, stated in numbers rather than in source.

**On `xc7a100t`, H ≥ 3 is INFEASIBLE** — the planner returns no design rather
than an over-budget one. Note carefully what the 10- and 12-pool plans in those
rows are: **failed search states, not the planner's preferred shape.** Given
headroom it consolidates the same workload into 2–3 pools; under a budget it
cannot meet it splits pools trying to shed port pressure, each split costs a
16-tile floor, and it ends infeasible. Do not describe that fragmentation as an
H-scaling property of the method — it is what failure looks like on a part that
is too small.

So the sweep splits in two:

* **`xc7a100t`, H ∈ {1, 2}** — measured on BarrierFlow's side (round v10).
  H=1 is the control: one head, no shared-read fork, so Vitis HLS `DATAFLOW`
  should work *without* duplication. H=2 is the smallest fork that forces it.
  The head count at which HLS stops being able to express the concurrency is
  located exactly between these two.
* **`xc7a200t`, H ∈ {2, 3, 4}** — the H axis proper. BarrierFlow's figures here
  are **predicted, not measured**; label them so wherever they appear.

### The second result, which needs no comparison at all

At H ≥ 3 on the 100t, BarrierFlow **reports infeasibility**. Vitis HLS will
happily return csynth numbers for the same configurations — designs using
200+ BRAM36 on a 135-BRAM36 part, which cannot be placed and which csynth does
not flag. One tool says no; the other says yes and is wrong.

That asymmetry is worth recording, and it is why the H=4 sweep on the 100t is
still worth running even though neither side fits: the *shape of the failure*
differs.

## 2. What to copy to the Windows machine

Into the existing `baselines/vitis_hls/` folder:

```
multiquery_attention.cpp     the workload, 14 variants x 4 head counts
multiquery_attention.h       dimensions and variant decode
run_multiquery.tcl           the driver
parse_multiquery.py          the report reader
check_dataflow.py            pre-flight: catches [HLS 200-779] before Vivado does
mq_bf_reference.json         BarrierFlow's numbers, so no Python core is needed
STAGE3_RUNBOOK.md            this file
```

`parse_probe.py` is already there from stage 1 and is reused unchanged.
Nothing else is needed — no solver, no NumPy, no BarrierFlow package.

---

## 3. The steps

**Every step clears `MQ_*` first and writes its own log.** A leftover
`MQ_HEADS_LIST` from a previous step silently changes what the next one sweeps —
that happened on the first attempt, and the H∈{1,2} sweep was never run as a
result.

### Step 0 — pre-flight (seconds, no Vivado)

```bat
cd <repo>\baselines/vitis_hls
python check_dataflow.py
```

Must print `PASS: no unexpected 200-779 refusals`. This models the DATAFLOW
single-reader/single-writer rule that a C++ compiler cannot, and it is the check
that was missing when the first version shipped. If it fails, **stop** — every
dataflow variant will be refused and the run is wasted.

### Step 1 — 100t, H ∈ {1, 2}  (~60–100 min)

```bat
set MQ_PART=
set MQ_VARIANTS=
set MQ_HEADS_LIST=
vitis_hls -f run_multiquery.tcl > mq_run_100t_h12.log 2>&1
```

Defaults to `xc7a100tcsg324-1` and H ∈ {1, 2}. 28 syntheses. Variants 5, 13 and
14 are the slow ones; variant 10 fails fast at H=2 and is supposed to.

### Step 2 — 100t, H = 4, the refusal point (~30–50 min)

```bat
set MQ_VARIANTS=
set MQ_HEADS_LIST=4
vitis_hls -f run_multiquery.tcl > mq_run_100t_h4.log 2>&1
set MQ_HEADS_LIST=
```

Neither tool fits here — that is the point (§1).

### Step 3 — parse the 100t tree

```bat
python parse_multiquery.py --work work_multiquery_xc7a100tcsg324_1
```

Writes `multiquery_results.md` / `.json`.

### Step 4 — the 200t, the H axis proper (~90–150 min)

**Check free disk first — the first attempt died here** with
`LLVM ERROR: IO failure on output stream` partway through H=4, after allocating
3.6 GB. Allow ~20 GB.

```bat
set MQ_VARIANTS=
set MQ_PART=xc7a200tfbg484-1
set MQ_HEADS_LIST=2 3 4
vitis_hls -f run_multiquery.tcl > mq_run_200t.log 2>&1
set MQ_PART=
set MQ_HEADS_LIST=
python parse_multiquery.py --work work_multiquery_xc7a200tfbg484_1 ^
       --md multiquery_results_200t.md --json multiquery_results_200t.json
```

### Step 5 — copy back

```
multiquery_results.md / .json
multiquery_results_200t.md / .json
mq_run_*.log                            (gzip — they run to a few MB)
```

Keep the `work_multiquery_*` trees until the numbers have been checked.

---

### If you already ran the first attempt: what actually needs redoing

The fix changed **only** the two dataflow structures. Preprocessing confirms
variants 1–9, 12 and 13 are byte-identical to what already ran, so **those
results stand and need not be repeated.**

| already run | keep | redo |
|---|---|---|
| 100t H=4, variants 1–14 | v1–v9, v12, v13 (11 OK) and v10's refusal | **v11, v14** |
| 200t H=2 and H=3, variants 1–14 | v1–v9, v12, v13 and v10 | **v11, v14** |
| 200t H=4 | nothing — it died on disk | **all of it** |
| 100t H ∈ {1,2} | nothing — only the 3-variant quick run happened | **all of it** |

So the minimal catch-up is:

```bat
set MQ_VARIANTS=11 14
set MQ_HEADS_LIST=4
vitis_hls -f run_multiquery.tcl > mq_run_100t_h4_fix.log 2>&1

set MQ_PART=xc7a200tfbg484-1
set MQ_HEADS_LIST=2 3
vitis_hls -f run_multiquery.tcl > mq_run_200t_fix.log 2>&1
set MQ_PART=
set MQ_VARIANTS=
set MQ_HEADS_LIST=
```

then Step 1 (never run) and the H=4 part of Step 4 (died), then re-parse both
trees. The re-parse picks up old and new projects together, because each lands
in its own `proj_h<H>_v<V>` directory.

---

## 4. What each variant is for

| v | variant | what it answers |
|---|---|---|
| 1 | A0 monolithic, **no pragmas at all** | stage 1 found the empty pragma set often wins; it is swept, not assumed |
| 2 | A1 pipeline only | the baseline idiom, and the fair headline |
| 3 | A2 + cyclic factor=4 dim=2 | the natural first guess |
| 4 | A3 + complete dim=2 | the idiom Xilinx's own matmul examples use |
| 5 | A4 + complete + unroll 8 | throughput at any price |
| 6 | A5 **both forks fused by hand** | the shared reads vanish by CSE — the honest threat to the framing |
| 7 | A6 fused + complete dim=2 | fused, at throughput |
| 8 | B1 inputs as interfaces | HLS cannot re-bank what it does not own |
| 9 | B2 interfaces + complete | same, with the partition attempted |
| 10 | **C1 DATAFLOW, SV and sK shared** | **expect `[HLS 200-779]`** — the refusal is the result |
| 11 | **C2 DATAFLOW, SV and sK duplicated H ways** | **the headline.** The price of H-way concurrency |
| 12 | D1 flat pool layout | can HLS bank a flat pool by itself? |
| 13 | A7 16 lanes, tailored cyclic-16 + unroll 16 | matches BarrierFlow's 16-bank pools |
| 14 | **C3 16 lanes + dataflow + H-way duplication** | **the true head-to-head** |

The comparison lives in **v11 and v14 across H**. Everything else is context
that stops a reviewer asking "did you try…?".

---

## 5. What the answer looks like

The run has produced a result if each of these can be filled in:

1. **At H=1, does `DATAFLOW` with a shared `SV` (v10) synthesize?** It should:
   one head means one reader. If it does, and at H=2 the same variant is refused
   with `[HLS 200-779]`, that is the duplication boundary located exactly.
2. **At H=2, what does the workaround cost?** v11 and v14 against v2, in BRAM36,
   compared against BarrierFlow's measured 32.
3. **At H=4 on the 100t, what does Vitis HLS report?** Whatever it is, it is a
   number for a design that cannot be placed — while BarrierFlow returns
   INFEASIBLE. Record both.
4. **On the 200t, how does v11/v14 grow with H against 32 / 48 / 64?**
   BarrierFlow adds +16 BRAM36 per head — one pool for that head's `inv` — while
   holding `SV` at **two** replicas whether there are two heads or four. Every
   HLS route to the same concurrency has to carry one `SV` per head. If that
   difference shows up as a slope, the source-level finding has a measured
   consequence.

Three possible outcomes on (2) and (4), all publishable:

* **The workaround costs more than banking, and grows with H.** The expected
  result, and the one that gives the source-level finding a measured
  consequence.
* **It costs more but does not grow.** Then the claim narrows to the constant —
  still worth reporting.
* **Vitis HLS finds something clever and the gap closes.** Then it is written up
  the way stage 2's withdrawn claim was. Stage 1 already cost us one claim and
  the project is better for it.

Do not adjust the harness to reach a particular outcome. Every variant computes
an identical function (verified — §6), so the only thing a rerun can change is
the pragma set, and the pragma set is what is being measured.

## 6. What is checked locally, and what the first attempt missed

Run on Linux before anything reaches Vivado:

* **56/56 compile** — all 14 variants × H ∈ {1,2,3,4} against a stub `ap_fixed`.
* **56/56 produce bit-identical output** — every variant at a given H returns
  exactly the same 2,048 values, so "you wrote the baseline to lose" is answered
  by construction: only pragmas and array declarations differ.
* **All 4 head counts match a NumPy reference** derived from
  `multiquery_attention.py`'s docstring, to 1.4e-13.
* **`check_dataflow.py` passes** — see below.
* The parser runs end-to-end on replayed reports, including the refusal path and
  the missing-`Available`-row path.

### The gap the first attempt exposed

The first version shipped with the first three checks green and **still lost
three variants on the Windows machine.** Every head's `Qp_h` is read by both
`num_h` and `den_h`; under `#pragma HLS dataflow` that is two readers of one
array, which Vitis HLS refuses with `[HLS 200-779]` — and which g++ compiles
without complaint, because it is perfectly valid C++.

Syntax and semantics were verified. **Synthesizability was not.** That is a
different property and it needed its own check.

`check_dataflow.py` is that check. It preprocesses the real source (so g++
resolves every `#if MQ_*` rather than the checker re-implementing them),
recovers each helper's signature to learn which parameters are read and which
are written, and counts readers and writers per array in each dataflow top
level. It is verified the way `preflight.py` is: by reintroducing the exact bug
that shipped and confirming it is caught — it names `Q0_a` … `Q3_a`, one writer
and two readers each, across all 12 affected variant/head combinations.

It also asserts something the plain rule does not: that in variant 10 the arrays
left shared are **exactly `SV` and `sK`**. Without that, the refusal message
names `Kp_l` and every `Q` too, and stops being evidence about the H-way fork
specifically. `Kp` is now forked in variant 10 for that reason.

## 7. Comparing against BarrierFlow — the caveats that must survive

From `../HLS_BASELINE.md` §4, unchanged and still binding:

* **BRAM and port-legality are the comparable columns.** LUT and DSP are not:
  BarrierFlow's figures are the memory system only, with compute engines
  modelled rather than synthesized. LUT is printed to catch arrays migrating
  out of BRAM into LUTRAM — low BRAM with a large LUT jump has not saved memory.
* **BarrierFlow's latency is a model figure**, its F_max an out-of-context floor.
* **H=2's BarrierFlow row is measured** (round v10, post-route). **H=4's is
  predicted** by the planner — no Vivado run exists for it. The BRAM model has
  been exact for ten consecutive rounds, which is why the prediction is
  quotable, but it must be labelled as a prediction everywhere it appears.
  `mq_bf_reference.json` records `"measured": true/false` per head count and the
  parser prints the provenance in the row label.
* A design over 100% of the device was **never placed or routed**. Its figures
  are csynth estimates for something that does not exist — decisive about fit,
  and nothing more.

---

## 8. If something goes wrong

**`source not found`** — the TCL looks beside itself. Run it from
`baselines/vitis_hls/`, or pass the full path to `-f`.

**Every variant fails immediately** — check `-std=c++14` survived, and that
`ap_fixed.h` is on the include path (it comes with Vitis HLS; stages 1 and 2
needed no extra flags).

**Variant 10 "fails"** — that is the expected result. It should emit
`[HLS 200-779]` naming a shared array. The parser reports it as `REFUSED`, not
as an error. If it *succeeds*, that is a genuine finding and more interesting
than the rest of the sweep — say so.

**H=4 runs out of memory or takes hours on v5/v13/v14** — those unroll by 16
over four heads. Drop them (`set MQ_VARIANTS=1 2 3 4 6 7 8 9 10 11 12`) and note
which were skipped; v11 alone carries the headline.

**The parser prints `no projects under work_multiquery`** — it is looking for
`proj_h<H>_v<V>` directories. Point it at the right tree with `--work`.
