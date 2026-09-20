#!/usr/bin/env python3
"""Scaling and portability study (evaluation plan §28.3).

Three questions the single-point baseline tables cannot answer:

1. Does the same design compile across devices, or is the result an artifact of
   one part's BRAM budget?
2. Does BarrierFlow still reach the DAG lower bound as branch count grows, once
   the device is large enough not to be the binding constraint?
3. Does it hold up as sequence length grows?

Run:  python scripts/scaling_study.py
"""
from barrierflow.models.resource_model import TARGETS
from barrierflow.solver.optimize import optimize
from barrierflow.verify.golden import verify_physical_memory_mapping, simulate_memory_plan
from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
from barrierflow.experiments.linear_attention import build_linear_attention_graph
from barrierflow.analysis.critical_path import compute_asap

def ceiling(g):
    for n, op in g.operations.items():
        g.set_schedule(n, min(range(len(op.configs)), key=lambda i: op.configs[i].latency), 0)
    a = compute_asap(g)
    seq = sum(g.get_operation(n).config.latency for n in g.operations)
    cp = max(a[n] + g.get_operation(n).config.latency for n in a)
    g.clear_schedule()
    return seq, cp

print("=== alternate devices, multi-query H=2 ===")
for tname in ("xc7a100t", "xc7z020", "xc7a200t"):
    t = TARGETS[tname]
    g = build_multiquery_attention_graph(heads=2, N=64, Df=32, Dv=32)
    seq, cp = ceiling(g)
    r = optimize(g, t, max_iterations=10, timeout_s=60, solver_backend="ortools")
    ok = verify_physical_memory_mapping(g, r.memory_plan) and not simulate_memory_plan(g, r.memory_plan)
    print(f"  {tname:9} bram_max={t.bram_max:4} dsp_max={t.dsp_max:4} -> makespan={r.makespan:7} "
          f"(bound {cp}) bram={r.resource_usage.bram:4} dsp={r.resource_usage.dsp:4} "
          f"status={r.solver_status} verified={ok}")

print("\n=== head scaling on xc7a200t (bigger device) ===")
t = TARGETS["xc7a200t"]
for h in (2, 3, 4):
    g = build_multiquery_attention_graph(heads=h, N=64, Df=32, Dv=32)
    seq, cp = ceiling(g)
    r = optimize(g, t, max_iterations=10, timeout_s=60, solver_backend="ortools")
    ok = verify_physical_memory_mapping(g, r.memory_plan) and not simulate_memory_plan(g, r.memory_plan)
    print(f"  H={h}: seq={seq:6} bound={cp:6} bf={r.makespan:6} "
          f"speedup={seq/r.makespan:.3f}x ceiling={seq/cp:.3f}x eff={cp/r.makespan:.3f} "
          f"bram={r.resource_usage.bram:4}/{t.bram_max} verified={ok}")

print("\n=== sequence-length scaling, linear attention (xc7a100t) ===")
t = TARGETS["xc7a100t"]
for N in (32, 64, 128):
    g = build_linear_attention_graph(N, 32, 32)
    seq, cp = ceiling(g)
    r = optimize(g, t, max_iterations=10, timeout_s=60, solver_backend="ortools")
    ok = verify_physical_memory_mapping(g, r.memory_plan) and not simulate_memory_plan(g, r.memory_plan)
    print(f"  N={N:4}: seq={seq:7} bound={cp:7} bf={r.makespan:7} eff={cp/r.makespan:.3f} "
          f"bram={r.resource_usage.bram:4} status={r.solver_status} verified={ok}")
