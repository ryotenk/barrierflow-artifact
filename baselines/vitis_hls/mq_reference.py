#!/usr/bin/env python3
"""
mq_reference.py -- regenerate mq_bf_reference.json for the stage-3 comparison.

Runs BarrierFlow's planner on multi-query attention at each head count and
records what it produces, so parse_multiquery.py has reference numbers without
needing the solver.

This runs on the LINUX side (it needs the Python core, networkx and OR-Tools).
The Windows session only consumes the JSON it writes.

    python mq_reference.py 2 4          # ~6 min for H=2, longer for H=4
    python mq_reference.py 4 --merge    # add H=4 to the existing file

IMPORTANT -- provenance.  What this script produces is a PREDICTION: the
planner's own BRAM and LUT figures, not a Vivado measurement.  For H=2 a
measured post-route figure already exists (round v10, EXPERIMENTS.md s7.1) and
the file ships with it; this script will not overwrite a measured entry unless
--force is given.  Anything it writes is marked `"measured": false`.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "compiler")
REF = os.path.join(HERE, "mq_bf_reference.json")

sys.path.insert(0, CORE)
sys.path.insert(0, os.path.join(CORE, "scripts"))


def plan(heads, N=64, Df=32, Dv=32, target_name="xc7a100t"):
    from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
    from barrierflow.models.resource_model import TARGETS
    from barrierflow.backend.schedule_json import emit_schedule_json
    from generate_rtl import optimize_with_streaming

    target = TARGETS[target_name]
    t0 = time.time()
    res, graph, applied = optimize_with_streaming(
        build_multiquery_attention_graph, target, heads=heads, N=N, Df=Df, Dv=Dv)
    sched = emit_schedule_json(graph, res.memory_plan, target,
                              solver_status=res.solver_status)
    pools, bram36, words = [], 0, 0
    for m in sched["memories"]:
        tiles = int(m.get("bram_tiles") or 0)
        bram36 += tiles
        words += int(m["physical_depth"])
        pools.append({
            "pool_id": m["pool_id"],
            "banks": m["banks"], "replicas": m["replicas"],
            "nreq": m.get("peak_requests"), "routing": m.get("routing"),
            "bram36": tiles, "depth": m["physical_depth"], "width": m["word_width"],
            "tensors": [t["name"] for t in m.get("tensors", [])],
        })
    return {
        "provenance": "predicted by the planner, NOT measured",
        "measured": False,
        "bram36": bram36,
        "bram18_equiv": bram36 * 2,
        "lut": int(res.resource_usage.lut),
        "fmax_mhz": None,
        "makespan_cycles": int(res.makespan),
        "pool_words": words,
        "legal": bool(res.converged),
        "streamed": len(applied) if applied else 0,
        "pools": pools,
        "solve_seconds": round(time.time() - t0, 1),
        "note": [
            "Planner output. No Vivado run exists for this head count.",
            "The BRAM model has been exact for ten consecutive rounds, which is",
            "why the prediction is quotable -- but label it as a prediction.",
            "LUT here is the memory system's, from the interconnect cost model.",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heads", nargs="+", type=int)
    ap.add_argument("--merge", action="store_true",
                    help="keep head counts already in the file (default)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite entries marked measured:true -- almost never right")
    args = ap.parse_args()

    doc = json.load(open(REF)) if os.path.exists(REF) else {"heads": {}}
    doc.setdefault("heads", {})

    for h in args.heads:
        key = str(h)
        existing = doc["heads"].get(key)
        if existing and existing.get("measured") and not args.force:
            print("H={}: keeping the MEASURED entry ({}); --force to overwrite"
                  .format(h, existing.get("provenance")))
            continue
        print("H={}: planning...".format(h), flush=True)
        entry = plan(h)
        doc["heads"][key] = entry
        print("H={}: bram36={} lut={} makespan={} pools={} legal={} ({}s)".format(
            h, entry["bram36"], entry["lut"], entry["makespan_cycles"],
            len(entry["pools"]), entry["legal"], entry["solve_seconds"]), flush=True)
        for p in entry["pools"]:
            print("    {:<10} B={:<3} R={} nreq={:<3} {:<9} bram={:<3} {}x{}  {}".format(
                p["pool_id"], p["banks"], p["replicas"], p["nreq"], p["routing"],
                p["bram36"], p["depth"], p["width"], p["tensors"]), flush=True)
        doc.get("pending", {}).pop(key, None)

    if not doc.get("pending"):
        doc.pop("pending", None)
    with open(REF, "w") as f:
        json.dump(doc, f, indent=2)
    print("\nwrote {}".format(REF))
    return 0


if __name__ == "__main__":
    sys.exit(main())
