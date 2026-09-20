# Cycle-accurate replay of real memory traffic

Drives the synthesized pool RTL with the per-cycle request vectors a real
schedule actually produces, and asks the hardware's own telemetry whether they
were servable.

The pool benches in `../rtl/tb` test 33 configurations whose access
patterns this project invented. This tests the traffic of the designs the
compiler actually emits.

## Result

All six designs, all eleven pools, every router mode:

| design | pool | router | B | R | nreq | dealt | cycles | requests |
|---|---|---|---:|---:|---:|---|---:|---:|
| dense | pool_0 | rotate | 16 | 1 | 32 | – | 1,828 | 35,008 |
| linear | pool_0 | rotate | 16 | 1 | 32 | – | 10,004 | 110,912 |
| linear | pool_1 | rotate | 1 | 1 | 2 | – | 576 | 640 |
| linear8 | pool_0 | rotate | 8 | 1 | 16 | – | 19,998 | 103,872 |
| linear8 | pool_1 | rotate | 8 | 1 | 8 | – | 1,024 | 8,192 |
| multiquery | pool_0 | rotate | 16 | 1 | 32 | – | 842 | 20,000 |
| multiquery | pool_1 | rotate | 16 | 1 | 16 | – | 128 | 2,048 |
| nystrom | pool_0 | rotate | 16 | 1 | 32 | – | 864 | 18,176 |
| nystrom | pool_1 | rotate | 16 | 1 | 16 | – | 128 | 2,048 |
| synth4br | pool_0 | rotate | 4 | 2 | 16 | **yes** | 128 | 2,048 |
| synth4br | pool_1 | **crossbar** | 2 | 1 | 4 | – | 128 | 512 |

**11/11 pools pass. 35,648 active cycles, 303,456 requests, 0 unmapped.**

Per pool, per cycle, the RTL reported:

* `bank_overflow` low — no bank was asked for more than its ports;
* `pattern_violation` low — the structured router's promise held;
* `rvalid` on every issued read;
* read data matching what was written to that address, through the real banked
  and rotated datapath.

## What this establishes, and what it does not

**Does:** the port-realizability claim, confirmed in hardware on real traffic by
an implementation independent of the analysis that produced it. The Python
checker says every cycle fits; the RTL's own telemetry agrees, across every
router mode the project emits — rotation, crossbar, and static per-source
dealing.

**Does not: the makespan.** The trace is *derived from* the schedule, so
counting its cycles would be circular. This shows the memory system can sustain
the schedule, not that the schedule is achievable end to end with real compute
engines. Those are out of scope, so the paper's must-have item 5 —
"cycle-accurate simulation for every final point" — is satisfied for the memory
half and openly unmet for the compute half.

## How it works

`gen_trace.py` compiles a design (~7 minutes; no disk cache, because a compiled
graph holds closures and does not pickle — the traces are the artefact instead)
and writes one trace per pool.

Slot layout is read from `RoutingPlan.windows` rather than recomputed. The two
would otherwise be free to disagree, and a disagreement appears in hardware as a
pattern violation that looks exactly like a real defect. That is the failure
mode that cost this project two synthesis rounds, so the generator counts
`unmapped_requests` and reports it loudly; it is the check that caught
`routing_plan`'s one-bank path returning no window map, silently dropping all
640 requests of linear attention's `inv` pool.

`tb_replay.cpp` prefills every address the trace will read, then replays it
cycle by cycle. `run_replay.sh` takes the DUT geometry from the trace header and
`nreq` from `predictions_<design>.json`, so the replayed pool is the geometry
that was actually synthesized rather than a second opinion about it.

## Running it

```sh
python cycle_replay/gen_trace.py <design>          # --force to recompile
bash   cycle_replay/run_replay.sh <design> [verilator]
```

Designs: `linear linear8 dense multiquery nystrom synth4br`.
