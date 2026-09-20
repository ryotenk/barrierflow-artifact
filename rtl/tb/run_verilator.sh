#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Verilator regression for the pool RTL.
#
# Every configuration here is one the planner can actually emit, plus the
# deliberately-illegal ones the "trust but assert" checks have to catch.  The
# same numbers are passed twice -- as -G parameter overrides to Verilator and
# as -D defines to the C++ bench -- so the bench and the DUT cannot disagree
# about what geometry is under test.
#
#   ROUTING  0=crossbar  1=rotate  2=stride
#   Trailing field DS=1 deals reads to replicas by source (bf_pool DEAL_STATIC).
#
# Usage:  tb/run_verilator.sh [path-to-verilator]
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
VERILATOR=${1:-verilator}
OUT=${VL_OBJ_DIR:-/tmp/bf_vl}
mkdir -p "$OUT"

# WIDTH DEPTH BANKS REPLICAS NREQ BANK_FN POLICY ROUTING RUNS STRIDE0 STRIDE1 PIPE DEAL_STATIC
CONFIGS=(
  "32 256   1  1  1  0 0 0 1 1 1 0"
  # One bank with replication supplying the bandwidth. The structured router
  # only has 2*BANKS = 2 slots here, so a pool like this must be routed by the
  # general path; preflight rejects the alternative and this proves the RTL.
  "32 256   1  4  8  0 1 0 1 1 1 0"
  "32 256   1  2  4  0 2 0 1 1 1 0"
  "32 256   2  1  4  0 0 0 1 1 1 0"
  "32 512   4  1  8  0 0 0 1 1 1 0"
  "32 512   4  2  8  1 1 0 1 1 1 0"
  "32 1024  8  1 16  0 0 0 1 1 1 0"
  "32 1024  8  2 16  1 2 0 1 1 1 0"
  "32 1024 16  1 16  0 0 0 1 1 1 0"
  "32 512   4  1  4  0 0 1 1 1 1 0"
  "32 1024  8  1  8  0 0 1 1 1 1 0"
  "32 1024 16  1 16  0 0 1 1 1 1 0"
  "32 1024  8  1 16  0 0 1 2 1 1 0"
  # ---- stride router: STRIDE=1 must reproduce rotate exactly --------------
  "32 1024  8  1  8  0 0 2 1 1 1 0"
  "32 1024 16  1 16  0 0 2 1 1 1 0"
  # ---- odd strides: the case the rotation router could not take -----------
  "32 1024  8  1  8  0 0 2 1 3 1 0"
  "32 1024 16  1 16  0 0 2 1 3 1 0"
  "32 4096 16  1 16  0 0 2 1 65 1 0"   # Kp read transposed at a padded pitch
  "32 4096 16  1 16  0 0 2 1 5  1 0"
  "32 2048  8  1 16  0 0 2 2 3 5 0"    # two runs, different strides
  "32 4096 16  1 32  0 0 2 2 65 1 0"   # padded transpose + a unit-stride reader
  "32 2048  8  2 16  1 2 2 1 3 1 0"
  # ---- pipelined bank inputs: same answers, one more cycle ----------------
  "32 1024 16  1 32  0 0 1 2 1 1 1"
  "32 1024  8  1 16  0 0 0 1 1 1 1"
  "32 1024 16  1 16  0 0 2 1 3 1 1"
  "32 512   4  2  8  0 2 0 1 1 1 1"    # pipelined crossbar + broadcast writes
  # ---- static per-source dealing: the pool synth4br could not route -------
  # More co-active sources than one memory has run windows, so the general
  # path needs a crossbar; dealt by source, each replica gets whole lane
  # vectors and routes by rotation.  NREQ = REPLICAS * 2 * BANKS in each.
  "32 512   4  2 16  0 1 1 2 1 1 0 1"
  "32 512   4  2 16  0 2 1 2 1 1 0 1"
  "32 1024  8  2 32  0 1 1 2 1 1 0 1"
  "32 512   4  4 32  0 1 1 2 1 1 0 1"
  "32 1024  8  2 32  0 1 2 2 3 1 0 1"
  "32 512   4  2 16  0 1 1 2 1 1 1 1"
)

pass=0; fail=0
for cfg in "${CONFIGS[@]}"; do
  read -r W D B R N FN POL ROUT RUNS S0 S1 PIPE DS <<< "$cfg"
  PIPE=${PIPE:-0}
  DS=${DS:-0}
  tag="W${W}_D${D}_B${B}_R${R}_N${N}_F${FN}_P${POL}_RT${ROUT}_RN${RUNS}_S${S0}-${S1}_PL${PIPE}_DS${DS}"
  dir="$OUT/$tag"
  rm -rf "$dir"
  # The pip-wheel Verilator ships an empty CFG_CXXFLAGS_PCH_I, so its
  # generated makefile passes a nonexistent .h.fast/.h.slow to the linker.
  # Blanking the two make variables disables precompiled headers entirely.
  "$VERILATOR" --cc --exe --build -j 0 -Wall -Wno-fatal \
    -MAKEFLAGS "VK_PCH_I_FAST= VK_PCH_I_SLOW=" \
    --Mdir "$dir" -o "sim" \
    -CFLAGS "-DWIDTH=$W -DDEPTH=$D -DBANKS=$B -DREPLICAS=$R -DNREQ=$N \
             -DBANK_FN=$FN -DPOLICY=$POL -DROUTING=$ROUT -DRUNS=$RUNS \
             -DSTRIDE0=$S0 -DSTRIDE1=$S1 -DPIPELINE_REQ=$PIPE \
             -DDEAL_STATIC=$DS" \
    -GWIDTH="$W" -GDEPTH="$D" -GBANKS="$B" -GREPLICAS="$R" -GNREQ="$N" \
    -GBANK_FN="$FN" -GPOLICY="$POL" -GROUTING="$ROUT" -GRUNS="$RUNS" \
    -GSTRIDE0="$S0" -GSTRIDE1="$S1" -GPIPELINE_REQ="$PIPE" \
    -GDEAL_STATIC="$DS" \
    --top-module bf_pool \
    "$ROOT/rtl/bf_pkg.sv" "$ROOT/rtl/bf_tdp_bram.sv" \
    "$ROOT/rtl/bf_barrel_rotate.sv" "$ROOT/rtl/bf_banked_mem.sv" \
    "$ROOT/rtl/bf_pool.sv" "$ROOT/tb/tb_bf_pool.cpp" \
    > "$dir.build.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "BUILD FAIL $tag  (see $dir.build.log)"; fail=$((fail+1)); continue
  fi
  if "$dir/sim" > "$dir.run.log" 2>&1; then
    echo "PASS $tag"; pass=$((pass+1))
  else
    echo "FAIL $tag"; sed -n '1,40p' "$dir.run.log"; fail=$((fail+1))
  fi
done
echo "----------------------------------------"
echo "verilator: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
