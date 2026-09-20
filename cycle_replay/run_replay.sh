#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Replay one design's memory traces through the pool RTL under Verilator.
#
# The pool geometry comes from the trace header, so the DUT built here is the
# same geometry the planner emitted -- there is no second place to keep it in
# step.
#
# Usage:  run_replay.sh <design> [path-to-verilator]
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")"
DESIGN=${1:?usage: run_replay.sh <design> [verilator]}
VERILATOR=${2:-verilator}
RTL=../rtl/rtl
OUT=${VL_OBJ_DIR:-/tmp/bf_replay}
mkdir -p "$OUT"

pass=0; fail=0
for trace in traces/${DESIGN}_pool_*.trace; do
  [ -e "$trace" ] || { echo "no traces for $DESIGN -- run gen_trace.py first"; exit 2; }
  meta=$(head -1 "$trace" | cut -c3-)
  get() { python3 -c "import json,sys;print(json.loads(sys.argv[1])[sys.argv[2]])" "$meta" "$1"; }

  POOL=$(get pool_id); B=$(get banks); R=$(get replicas); N=$(get nreq)
  W=$(get word_width); D=$(get physical_depth); DS=$(get deal_static)
  RUNS=$(get runs); ROUTE=$(get routing); BF=$(get bank_function)
  S0=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['strides'][0])" "$meta")
  S1=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['strides'][1])" "$meta")

  case "$ROUTE" in crossbar) RT=0;; rotate) RT=1;; stride) RT=2;; *) RT=0;; esac
  case "$BF" in xor_fold) FN=1;; *) FN=0;; esac
  [ "$DS" = "True" ] && DSV=1 || DSV=0
  # A replicated pool holding a read-only mirror; matches what the planner sets.
  if [ "$R" -gt 1 ]; then POL=1; else POL=0; fi

  tag="${DESIGN}_${POOL}"
  dir="$OUT/$tag"; rm -rf "$dir"
  echo "=== $tag: $ROUTE b=$B r=$R nreq=$N depth=$D deal_static=$DSV ==="

  "$VERILATOR" --cc --exe --build -j 0 -Wall -Wno-fatal \
    -MAKEFLAGS "VK_PCH_I_FAST= VK_PCH_I_SLOW=" \
    --Mdir "$dir" -o "sim" \
    -CFLAGS "-DWIDTH=$W -DDEPTH=$D -DBANKS=$B -DREPLICAS=$R -DNREQ=$N \
             -DBANK_FN=$FN -DPOLICY=$POL -DROUTING=$RT -DRUNS=$RUNS \
             -DSTRIDE0=$S0 -DSTRIDE1=$S1 -DPIPELINE_REQ=0 -DDEAL_STATIC=$DSV -O2" \
    -GWIDTH="$W" -GDEPTH="$D" -GBANKS="$B" -GREPLICAS="$R" -GNREQ="$N" \
    -GBANK_FN="$FN" -GPOLICY="$POL" -GROUTING="$RT" -GRUNS="$RUNS" \
    -GSTRIDE0="$S0" -GSTRIDE1="$S1" -GPIPELINE_REQ=0 -GDEAL_STATIC="$DSV" \
    --top-module bf_pool \
    "$RTL/bf_pkg.sv" "$RTL/bf_tdp_bram.sv" "$RTL/bf_barrel_rotate.sv" \
    "$RTL/bf_banked_mem.sv" "$RTL/bf_pool.sv" tb_replay.cpp \
    > "$dir.build.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "  BUILD FAIL (see $dir.build.log)"; fail=$((fail+1)); continue
  fi
  if "$dir/sim" "$trace"; then pass=$((pass+1)); else fail=$((fail+1)); fi
done
echo "----------------------------------------"
echo "replay: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
