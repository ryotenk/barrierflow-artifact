# RTL

```
rtl/        hand-written, parameterised: the pool, its routers, the BRAM wrapper
syn/        GENERATED — one harness per design, plus the Vivado batch scripts
tb/         Verilator testbenches, 32 configurations
results/    topology checks emitted alongside synthesis
RTL_MANIFEST.json
```

## Hand-written (`rtl/`)

| Module | Role |
|---|---|
| `bf_pool.sv` | the pool: banks, replicas, request routing, arbitration |
| `bf_banked_mem.sv` | the banked array |
| `bf_barrel_rotate.sv` | the barrel-rotation router, O(log B) stages |
| `bf_tdp_bram.sv` | true dual-port block-RAM wrapper |
| `bf_bank_probe.sv` | `bank_overflow` / `pattern_violation` assertions |
| `bf_pkg.sv` | shared parameters and types |

`bf_bank_probe.sv` is what makes the cycle-accurate replay of §V-G an
independent check: the hardware reports its own port violations, so the replay
is not scored by the analysis that produced the schedule.

## Generated (`syn/`)

**Do not edit.** Every file here is written by
`../compiler/scripts/generate_rtl.py`. Run `syn/preflight.py` before any Vivado
batch.

## Simulation

```bash
tb/run_verilator.sh <path-to-verilator>    # 32 configurations
```
