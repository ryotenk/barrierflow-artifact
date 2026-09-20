#!/usr/bin/env python3
"""Regenerate every synthesis input in the sibling ``rtl`` tree.

One command per round, so the RTL a Vivado run measures is always the RTL the
current planner emits.  Writes, into ``rtl/syn/``:

  * ``bf_harness_<design>.sv``      one out-of-context top per pool
  * ``predictions_<design>.json``   what the model says each pool will cost
  * ``run_topology_check_<d>.tcl``  the Vivado script that measures it
  * the calibration sweep, whose whole job is to falsify the cost model

Designs are named the way the results tables name them, and each one pins the
lane options it was measured at -- ``linear`` is the published 16-lane point,
``linear8`` the one that actually fits an XC7A100T.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from barrierflow.backend.rtl_emit import (default_rtl_root, emit_all,
                                          emit_calibration_sweep)
from barrierflow.backend.schedule_json import emit_schedule_json
from barrierflow.models.resource_model import TARGETS
from barrierflow.solver.optimize import optimize_with_streaming

from barrierflow.experiments.linear_attention import build_linear_attention_graph
from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
from barrierflow.experiments.dense_attention import build_dense_attention_graph
from barrierflow.experiments.nystrom_attention import build_nystrom_attention_graph
from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join

DESIGNS = {
    "linear":     (build_linear_attention_graph, dict(lane_options=[1, 2, 4, 8, 16])),
    "linear8":    (build_linear_attention_graph, dict(lane_options=[1, 2, 4, 8])),
    "multiquery": (build_multiquery_attention_graph, {}),
    "dense":      (build_dense_attention_graph, {}),
    "nystrom":    (build_nystrom_attention_graph, {}),
    "synth4br":   (build_synthetic_fork_join,
                   dict(num_branches=4, work_per_branch=512, shared_tensor_size=512)),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("designs", nargs="*", default=sorted(DESIGNS),
                    help="which designs to emit (default: all)")
    ap.add_argument("--part", default="xc7a100tcsg324-1")
    ap.add_argument("--target", default="xc7a100t")
    ap.add_argument("--no-calibration", action="store_true")
    args = ap.parse_args()

    target = TARGETS[args.target]
    outdir = default_rtl_root() / "syn"
    results = Path("results")
    results.mkdir(exist_ok=True)

    for name in (args.designs or sorted(DESIGNS)):
        builder, kwargs = DESIGNS[name]
        res, graph, applied = optimize_with_streaming(builder, target, **kwargs)
        sched = emit_schedule_json(graph, res.memory_plan, target,
                                   solver_status=res.solver_status)
        sched["design"] = name
        sched["target"] = args.target
        path = results / f"schedule_{name}.json"
        path.write_text(json.dumps(sched, indent=2), encoding="utf-8")
        man = emit_all(path, outdir, part=args.part)
        modes = {}
        for p in man["pools"]:
            modes[p["routing"]] = modes.get(p["routing"], 0) + 1
        print(f"{name:<12} makespan={res.makespan:<8} legal={res.converged} "
              f"bram={res.resource_usage.bram:<4} lut={res.resource_usage.lut:<7} "
              f"pools={len(man['pools'])} "
              f"({', '.join(f'{n} {m}' for m, n in sorted(modes.items()))})"
              + (f" streamed={len(applied)}" if applied else ""))

    if not args.no_calibration:
        man = emit_calibration_sweep(outdir, part=args.part)
        print(f"calibration  {len(man['pools'])} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
