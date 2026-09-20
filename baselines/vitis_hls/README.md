# Vitis HLS baseline

The evidence behind §V-H and Table V. Vitis HLS 2024.1,
`xc7a100tcsg324-1`, 10 ns target, 26 syntheses.

| File | What it is |
|---|---|
| `FINDINGS.md` | the results, the headline comparison, and the honest limits |
| `linear_attention.cpp` / `.h` | stage 2 — the full workload, 14 pragma variants |
| `probe_shared_read.cpp` | stage 1 — the targeted three-concurrent-reader probe |
| `linear_results.json` / `.md` | parsed stage-2 results |
| `probe_results.json` / `.md` | parsed stage-1 results |
| `parse_linear.py`, `parse_probe.py` | the parsers that produced them |
| `check_dataflow.py` | models `[HLS 200-779]`; needs no vendor tool |
| `*_run*.log.gz` | raw `vitis_hls` transcripts |
| `multiquery_attention.cpp` / `.h` | the multi-head source `check_dataflow.py` analyses; see below |

Method and rationale: [`../../docs/HLS_BASELINE.md`](../../docs/HLS_BASELINE.md).

## The comparison, in one line

BRAM and port legality are the comparable columns. **LUT is not** — BarrierFlow's
compute datapaths are modelled rather than built, so its LUT figure is the
memory system's and the HLS figure is a whole design.

## The `DATAFLOW` refusal, checked without a vendor tool

`multiquery_attention.cpp` is a multi-head variant written so that several
consumers read one array under `#pragma HLS dataflow` — the case §V-H says
Vitis HLS refuses outright with `[HLS 200-779]`. `check_dataflow.py` models
that rule: it preprocesses the source with `g++`, recovers each helper's
signature from const-ness, and counts readers and writers per array, so the
refusal can be reproduced on any machine with a C++ compiler and no Xilinx
installation.

```bash
python check_dataflow.py            # all variants, all head counts
python check_dataflow.py --verbose  # per-array reader/writer counts
```

Variant 10 exists in order to *be* refused — `SV` and `sK` are deliberately
shared across all heads — and the checker asserts that the refusal names
exactly those two arrays and nothing else.

## Which variants count as "fitting", and why

"Fits" means **BRAM36 ≤ 135 and DSP ≤ 240**. Seven of the fourteen variants
fit. Their slowdowns against BarrierFlow's 70,941 cycles span
**15.0–15.7×** — the best is 15.0×, and no fitting variant is faster.

Two of those seven, **B1 (v8)** and **B2 (v9)**, pass their input arrays as
*interfaces* rather than materializing them on chip. Their BRAM counts (14 and
42) therefore measure a different thing from every other row: the arrays exist,
but off-chip. They are legitimate designs and are reported in full, but they are
**not footprint-comparable**, so the memory–time products quoted in the paper
are taken over the five comparable fitting variants (v2, v3, v6, v11, v12),
where the best is 40.8 M against BarrierFlow's 2.3 M.

`linear_results.md` states this in the footprint-decomposition note, and lists
every variant's per-memory breakdown so the exclusion can be checked.

## What this baseline does not claim

Vitis HLS *does* resolve contention within one function. Given three concurrent
readers of one array with no pragma it re-banks the array unprompted, holds
II=1, and beats the pragma an experienced user would write. The limit it runs
into is concurrency, not analysis: two processes reading one array under
`DATAFLOW` is refused outright (`[HLS 200-779]`). `FINDINGS.md` §5 and the
paper's §V-H both state this.
