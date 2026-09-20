# Baselines

Three comparisons, answering three different questions.

## `vitis_hls/` — a production HLS flow, measured

Vitis HLS 2024.1 on the same operator, part and clock: linear attention at
N=128, Df=Dv=64, fourteen variants with byte-identical arithmetic differing only
in pragmas, plus a targeted three-reader probe. 26 syntheses.

This is the only baseline that was **run**. It produces Table V.

- `FINDINGS.md` — the results and what they do and do not show
- `../../docs/HLS_BASELINE.md` — method, and the claims the comparison cannot support
- `check_dataflow.py` — models the `[HLS 200-779]` single-reader/single-writer
  rule; runs without any vendor tool
- `*_results.json` / `*_results.md` — parsed results
- `STAGE3_RUNBOOK.md` — the multi-query extension (not used in the paper)

## `hida/` and `stream_hls/` — the two closest compilers, read

Neither was built or run. A throughput comparison against tools whose backend
*is* Vitis HLS would measure backend quality rather than the research question,
so instead the decision point the paper cares about — what each tool does when
two operations a graph scheduler overlapped read one buffer — was located in the
source and quoted verbatim.

Each directory carries the exact revision examined, the file and line range of
every excerpt, and shell commands that reproduce the negative results (the
greps that find no port or BRAM term in the solver). See `../THIRD_PARTY.md` for
licensing.

**What this kind of evidence can and cannot settle** is stated in each
directory's README and in the paper's Limitations: these are source-level
findings at a named revision, and each would expire if either tool began pricing
replication.
