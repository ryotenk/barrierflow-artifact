#!/usr/bin/env python3
"""Measure the compiler's own cost -- the data behind Table III of the paper.

Reports, per design: operation and tensor counts, the largest CP-SAT model
built, how many times CP-SAT was called, how much of the wall time it took, how
many schedule/memory alternations ran to a fixed point, and the end-to-end wall
time including cost-model evaluation and RTL emission.

Nothing in the library is modified.  ``cp_model.CpSolver.Solve`` is wrapped for
the duration of the run, so the numbers describe the shipped code path.

    python scripts/measure_compiler_cost.py                  # all six designs
    python scripts/measure_compiler_cost.py synth4br dense   # a subset
    python scripts/measure_compiler_cost.py --json cost.json

METHOD NOTE.  Run this on **one core**, otherwise the wall-time column measures
the machine rather than the compiler.  CP-SAT is already pinned to a single
seeded worker inside the solver (see ``cpsat_oracle._ortools_solve``), so the
CP-SAT column is reproducible; the wall-time column is not, and should be
quoted as the order of magnitude it is.  Expect roughly 20 minutes for all six.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from barrierflow.models.resource_model import TARGETS          # noqa: E402
from barrierflow.solver.optimize import optimize_with_streaming  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_rtl import DESIGNS                                # noqa: E402


class Counter:
    """Accumulates CP-SAT statistics across one design's compile."""

    def __init__(self) -> None:
        self.calls = 0
        self.seconds = 0.0
        self.max_vars = 0
        self.max_cons = 0

    def note(self, model, elapsed: float) -> None:
        self.calls += 1
        self.seconds += elapsed
        try:
            proto = model.Proto()
            self.max_vars = max(self.max_vars, len(proto.variables))
            self.max_cons = max(self.max_cons, len(proto.constraints))
        except Exception:      # a solver backend without a protobuf model
            pass


def instrument():
    """Wrap CpSolver.Solve; returns (counter_holder, restore)."""
    from ortools.sat.python import cp_model

    holder = {"c": Counter()}
    original = cp_model.CpSolver.Solve

    def wrapped(self, model, *a, **kw):
        t0 = time.perf_counter()
        try:
            return original(self, model, *a, **kw)
        finally:
            holder["c"].note(model, time.perf_counter() - t0)

    cp_model.CpSolver.Solve = wrapped
    return holder, lambda: setattr(cp_model.CpSolver, "Solve", original)


def measure(name, target):
    builder, kwargs = DESIGNS[name]
    holder, restore = instrument()
    holder["c"] = Counter()
    try:
        t0 = time.perf_counter()
        res, graph, _applied = optimize_with_streaming(builder, target, **kwargs)
        wall = time.perf_counter() - t0
    finally:
        restore()
    c = holder["c"]
    return {
        "design": name,
        "ops": len(graph.operations),
        "tensors": len(graph.tensors),
        "model_vars": c.max_vars,
        "model_cons": c.max_cons,
        "cpsat_calls": c.calls,
        "cpsat_seconds": round(c.seconds, 2),
        "iterations": res.iterations,
        "converged": bool(res.converged),
        "wall_seconds": round(wall, 1),
        "makespan": int(res.makespan),
    }


def render(rows):
    out = [
        "| Workload | ops | tensors | model (var/con) | CP-SAT calls | "
        "CP-SAT time | iters | wall time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            "| `%s` | %d | %d | %s / %s | %d | %.1f s | %d | %.1f s |"
            % (r["design"], r["ops"], r["tensors"],
               format(r["model_vars"], ","), format(r["model_cons"], ","),
               r["cpsat_calls"], r["cpsat_seconds"], r["iterations"],
               r["wall_seconds"]))
    tc = sum(r["cpsat_seconds"] for r in rows)
    tw = sum(r["wall_seconds"] for r in rows)
    calls = sum(r["cpsat_calls"] for r in rows)
    out += [
        "",
        "CP-SAT: **%.1f s across %d calls**, %.2f%% of %.1f s total wall time."
        % (tc, calls, 100.0 * tc / tw if tw else 0.0, tw),
        "Alternations to a fixed point: %s."
        % ", ".join("%s=%d" % (r["design"], r["iterations"]) for r in rows),
    ]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="*", default=sorted(DESIGNS),
                    help="designs to measure (default: all)")
    ap.add_argument("--target", default="xc7a100t")
    ap.add_argument("--json", default=None, help="also write raw results here")
    args = ap.parse_args()

    target = TARGETS[args.target]
    rows = []
    for name in args.designs:
        if name not in DESIGNS:
            sys.exit("unknown design %r; known: %s" % (name, sorted(DESIGNS)))
        print("measuring %s ..." % name, flush=True)
        r = measure(name, target)
        rows.append(r)
        print("  ops=%d tensors=%d model=%d/%d calls=%d cpsat=%.2fs "
              "iters=%d wall=%.1fs" % (r["ops"], r["tensors"], r["model_vars"],
              r["model_cons"], r["cpsat_calls"], r["cpsat_seconds"],
              r["iterations"], r["wall_seconds"]), flush=True)

    print()
    print(render(rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print("\nwrote %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
