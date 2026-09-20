#!/usr/bin/env python3
"""Emit a per-cycle memory request trace for one design, per pool.

The point of this is to drive the *synthesized RTL* with the traffic a real
schedule actually produces, rather than with the 33 configurations the pool
benches invent.  What it validates is the project's central claim -- that every
cycle's memory demand fits the ports -- against an independent implementation:
the RTL's own ``bank_overflow`` and ``pattern_violation`` telemetry.

What it does NOT validate is the makespan.  The trace is derived from the
schedule, so "it took 70,941 cycles" would be circular.  This shows the memory
system can sustain the schedule, not that the schedule is achievable end to end.

Slot layout is read from ``RoutingPlan.windows`` rather than recomputed.  The
two would otherwise be free to disagree, and a disagreement shows up in
hardware as a pattern violation that looks exactly like a real defect -- which
is the failure mode that cost this project two synthesis rounds.

Usage:
    gen_trace.py <design> [--out DIR] [--cache DIR] [--max-cycles N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent / "compiler"
sys.path.insert(0, str(CORE))

from barrierflow.analysis.routing import _grouped_requests, routing_plan  # noqa: E402
from barrierflow.models.resource_model import TARGETS  # noqa: E402
from barrierflow.solver.memory_planner import get_alias_offsets  # noqa: E402
from barrierflow.solver.optimize import optimize_with_streaming  # noqa: E402

from barrierflow.experiments.linear_attention import build_linear_attention_graph
from barrierflow.experiments.dense_attention import build_dense_attention_graph
from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
from barrierflow.experiments.nystrom_attention import build_nystrom_attention_graph
from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join

DESIGNS = {
    "linear":     (build_linear_attention_graph, dict(lane_options=[1, 2, 4, 8, 16])),
    "linear8":    (build_linear_attention_graph, dict(lane_options=[1, 2, 4, 8])),
    "dense":      (build_dense_attention_graph, {}),
    "multiquery": (build_multiquery_attention_graph, {}),
    "nystrom":    (build_nystrom_attention_graph, {}),
    "synth4br":   (build_synthetic_fork_join,
                   dict(num_branches=4, work_per_branch=512, shared_tensor_size=512)),
}


def compile_design(name: str):
    """Compile the design.  Roughly seven minutes.

    The result is deliberately not cached to disk: a compiled graph holds
    closures (``RateModel.from_access_pattern``) and does not pickle.  Caching
    happens one level up instead -- the traces themselves are the artefact, and
    ``main`` skips the compile when they already exist.
    """
    builder, kwargs = DESIGNS[name]
    res, graph, _applied = optimize_with_streaming(builder, TARGETS["xc7a100t"], **kwargs)
    return res, graph


def slot_of(source, lane: int, plan, banks: int) -> int | None:
    """Which request slot carries `lane` of `source`.

    Structured routing: window w owns slots [w*banks, (w+1)*banks), and lane k
    of a source in that window is slot w*banks + k.  Under static dealing the
    same arithmetic holds with w // 2 the replica and w % 2 the port, because
    replica r is wired to slots [r*2*banks, (r+1)*2*banks).
    """
    windows = dict(plan.windows)
    if source not in windows:
        return None
    return windows[source] * banks + lane


def emitted_geometry(design: str) -> dict:
    """nreq and replication policy as the *emitted harness* uses them.

    Deliberately read from ``predictions_<design>.json`` rather than recomputed
    from the plan. nreq is decided at emit time (peak demand, clamped, raised to
    the router's slot count) and the replay has to match the geometry that was
    actually synthesized, not a second opinion about it.
    """
    pred = (Path(__file__).resolve().parent.parent / "rtl" / "syn"
            / f"predictions_{design}.json")
    out = {}
    with pred.open() as fh:
        for pool in json.load(fh)["pools"]:
            out.setdefault(pool["pool_id"], pool)
    return out


def build_trace(graph, res, pool_id: str, max_cycles: int | None, geom: dict):
    mem = res.memory_plan
    plan = mem.pool_plans[pool_id]
    tensors = sorted(t for t, p in mem.pool_assignments.items() if p == pool_id)
    offsets = get_alias_offsets(mem.alias_allocations)
    banks = max(1, int(plan.banks))

    route = routing_plan(graph, tensors, banks, offsets,
                         plan.bank_function, replicas=int(plan.replicas))
    grouped, ok = _grouped_requests(graph, tensors, offsets)

    rows, dropped, structured = [], 0, route.mode != "crossbar"
    for cycle in sorted(grouped):
        if max_cycles is not None and cycle > max_cycles:
            break
        reqs = []
        if structured:
            for source, addrs in grouped[cycle].items():
                for lane, addr in enumerate(addrs):
                    s = slot_of(source, lane, route, banks)
                    if s is None:
                        dropped += 1
                        continue
                    reqs.append((s, addr, 1 if source[2] == "W" else 0))
        else:
            # Crossbar: no windows. Slots are filled in a deterministic order;
            # the router ranks them itself, so only the count matters.
            s = 0
            for source in sorted(grouped[cycle]):
                for addr in grouped[cycle][source]:
                    reqs.append((s, addr, 1 if source[2] == "W" else 0))
                    s += 1
        if reqs:
            rows.append((cycle, reqs))

    g = geom.get(pool_id, {})
    meta = dict(pool_id=pool_id, banks=banks,
                replicas=int(plan.replicas),
                nreq=int(g.get("nreq") or route.slots),
                routing=route.mode, runs=int(route.runs),
                strides=list(route.strides), deal_static=bool(route.deal_static),
                word_width=int(plan.word_width),
                physical_depth=int(plan.physical_depth),
                bank_function=plan.bank_function,
                replication_policy=g.get("replication_policy"),
                patterns_understood=bool(ok),
                active_cycles=len(rows),
                total_requests=sum(len(r) for _, r in rows),
                unmapped_requests=dropped)
    return meta, rows


def write_trace(meta: dict, rows, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write("# " + json.dumps(meta) + "\n")
        for cycle, reqs in rows:
            fh.write(f"C {cycle} {len(reqs)} " +
                     " ".join(f"{s}:{a}:{w}" for s, a, w in reqs) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("design", choices=sorted(DESIGNS))
    ap.add_argument("--out", default=str(Path(__file__).parent / "traces"))
    ap.add_argument("--force", action="store_true",
                    help="recompile even if traces exist")
    ap.add_argument("--max-cycles", type=int, default=None)
    args = ap.parse_args()

    outdir = Path(args.out)
    existing = sorted(outdir.glob(f"{args.design}_pool_*.trace"))
    if existing and not args.force:
        print(f"{args.design}: {len(existing)} trace(s) already present, skipping "
              f"the ~7 minute compile. Use --force to regenerate.")
        for t in existing:
            with t.open() as fh:
                meta = json.loads(fh.readline()[2:])
            print(f"  {meta['pool_id']}: {meta['routing']:8} b={meta['banks']:<3} "
                  f"r={meta['replicas']} nreq={meta['nreq']:<3} "
                  f"cycles={meta['active_cycles']:<7} requests={meta['total_requests']}")
        return 0

    res, graph = compile_design(args.design)
    print(f"{args.design}: makespan={res.makespan} "
          f"pools={list(res.memory_plan.pool_plans)}")

    geom = emitted_geometry(args.design)
    for pool_id in res.memory_plan.pool_plans:
        meta, rows = build_trace(graph, res, pool_id, args.max_cycles, geom)
        out = Path(args.out) / f"{args.design}_{pool_id}.trace"
        write_trace(meta, rows, out)
        flag = ""
        if meta["unmapped_requests"]:
            flag = f"  *** {meta['unmapped_requests']} UNMAPPED ***"
        if not meta["patterns_understood"]:
            flag += "  *** patterns not fully understood ***"
        print(f"  {pool_id}: {meta['routing']:8} b={meta['banks']:<3} "
              f"r={meta['replicas']} nreq={meta['nreq']:<3} "
              f"cycles={meta['active_cycles']:<7} "
              f"requests={meta['total_requests']}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
