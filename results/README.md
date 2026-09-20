# Raw synthesis results

Vivado 2024.1, `xc7a100tcsg324-1`, 10 ns constraint, out-of-context per pool,
through `route_design`.

## `designs/` — the six designs of Table IV

Eleven pools across six designs. For each design:

- `predictions_<design>.json` — what the compiler's cost models predicted
  **before** synthesis: BRAM36 tiles, interconnect LUTs, pool geometry
  (`banks`, `replicas`, `nreq`, `routing`).
- `topology_check_<design>.json` — the emitted pool topology, checked against
  the plan.
- `reports/` — Vivado's own utilization, hierarchy and timing reports, one set
  per pool, post-synthesis (`*.util.rpt`) and post-route (`*_pl.*`).

To check the exactness claim of §V-C, compare each pool's `bram36` in
`predictions_*.json` against the `Block RAM Tile` row of the corresponding
`reports/bf_h_<design>_pool_<n>_pl.util.rpt`. The delta is zero on all eleven.

Table IV's totals, per pool, are tabulated in `../docs/EXPERIMENTS.md` §7.1–7.2.

## `router_sweep/` — the 66-geometry calibration

The crossbar-versus-rotation sweep behind §V-E, and the calibration set the
interconnect model was fitted on. 515 reports. The eleven design pools in
`designs/` are **held out** of this fit — none appears in any fit set, which is
what makes the 2.9% median error of §V-C a held-out figure rather than a
training error.

Read `../docs/EXPERIMENTS.md` §6 for the model form and §6.4 for the per-pool
error table.

## Where the *fit* set lives

The interconnect cost model was fitted on the two calibration sweeps archived in
[`../rtl/results/`](../rtl/results/) (`v1_calibration`, `v2_calibration` — 158
points across banks, replicas, request slots, depth, width and runs). Raw
reports there are kept as `reports.tar.gz`; the parsed JSON beside them is what
the model consumes.

Neither `designs/` nor `router_sweep/` appears in that fit set. That separation
is what makes the 2.9% median error of §V-C a held-out figure, and it can be
checked directly: compare the geometries in `rtl/results/v2_calibration/` with
the eleven pools in `designs/predictions_*.json`.

## A note on the report files

These are unedited Vivado output, with one exception: the `Host` field in each
report header has been replaced with `anonymized`. Nothing else was changed —
the Windows paths in the `Command` headers are the tool's own record of how each
report was produced, and doctoring them would cost more in evidential value than
it buys.
