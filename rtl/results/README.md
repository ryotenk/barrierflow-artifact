# Archived synthesis results

One directory per Vivado round.  The parsed tables are kept as JSON, which is
what the cost model is fitted to and what `EXPERIMENTS.md` quotes; the raw
per-module Vivado utilisation reports are kept beside them as `reports.tar.gz`,
because they are the evidence but there are several hundred of them and they
are only ever read through the parser.

    tar xzf reports.tar.gz          # to inspect the raw reports

| Round | Contents |
|---|---|
| `v0_topology_check` | first three pools, the round that found the fabric model was ~89x under |
| `v1_calibration`    | first real sweep; banks x replicas x nreq, fixed depth and width |
| `v2_calibration`    | 158 points adding depth, width and the runs axis; the fit in use today |

Regenerate the inputs for a new round with, from the Python core:

    python scripts/generate_rtl.py
