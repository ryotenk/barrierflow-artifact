"""Ablation drivers for RQ3 and RQ4 (§28.5).

RQ3 -- "How much capacity is recovered by lifetime aliasing?"  Compare naive
distinct buffers against BarrierFlow aliasing *under the same schedule*, so the
aliasing effect is isolated from the scheduling effect.

RQ4 -- "Is joint optimization necessary?"  Compare three points that differ
only in what is allowed to vary:

    compute-only : pick lanes/schedule first, then plan memory once for it
    memory-only  : hold the ASAP fastest-config schedule, let memory adapt
    joint        : the alternating optimizer, free to move both

The evaluation plan asks these questions in this order; without drivers they
could not be answered at all.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Any

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.models.resource_model import (
    FPGATarget, TARGETS, compute_resource_usage, check_budget,
)
from barrierflow.analysis.critical_path import compute_asap
from barrierflow.solver.optimize import optimize, fastest_config_index
from barrierflow.solver.memory_planner import plan_memory
from barrierflow.solver.cpsat_oracle import solve_schedule_detailed
from barrierflow.solver.alias_allocator import allocate_aliases, AliasAllocation


# ── RQ3: lifetime aliasing ────────────────────────────────────────────────

@dataclass
class AliasAblation:
    pool_words_aliased: int
    pool_words_distinct: int
    words_saved: int
    percent_saved: float
    bram_aliased: int
    bram_distinct: int
    bram_saved: int


def _apply_fastest_asap(graph: BarrierFlowGraph) -> None:
    graph.clear_schedule()
    for name, op in graph.operations.items():
        graph.set_schedule(name, fastest_config_index(op), 0)
    for name, start in compute_asap(graph).items():
        graph.set_schedule(name, graph.get_operation(name).selected_config, start)


def aliasing_ablation(graph: BarrierFlowGraph, target: FPGATarget | None = None) -> AliasAblation:
    """RQ3: words and BRAM tiles recovered by aliasing, at a fixed schedule."""
    from barrierflow.models.memory_library import tile_cost

    target = target or TARGETS["xc7a100t"]
    _apply_fastest_asap(graph)
    mem = plan_memory(graph, target)

    aliased_words = distinct_words = 0
    bram_aliased = bram_distinct = 0
    for pid, plan in mem.pool_plans.items():
        tensors = [t for t, p in mem.pool_assignments.items() if p == pid]
        # Aliased: the packed footprint the allocator actually produced.
        aliased_words += plan.physical_depth
        bram_aliased += plan.bram
        # Distinct: every tensor gets its own address range, same topology.
        naive_depth = sum(graph.get_tensor(t).depth for t in tensors)
        distinct_words += naive_depth
        bram_distinct += tile_cost(plan.word_width, naive_depth, plan.banks,
                                   plan.replicas, plan.memory_class)

    saved = max(0, distinct_words - aliased_words)
    pct = (100.0 * saved / distinct_words) if distinct_words else 0.0
    return AliasAblation(aliased_words, distinct_words, saved, pct,
                         bram_aliased, bram_distinct, max(0, bram_distinct - bram_aliased))


# ── RQ4: joint vs staged optimisation ─────────────────────────────────────

@dataclass
class OptPoint:
    name: str
    makespan: int
    bram: int
    dsp: int
    feasible: bool
    detail: str


def _naive_memory(graph: BarrierFlowGraph):
    """One unbanked, unreplicated pool per tensor -- the do-nothing topology."""
    from barrierflow.models.memory_library import make_bram_plan
    from barrierflow.solver.memory_planner import MemoryPlanResult

    from barrierflow.analysis.port_pressure import compute_peak_demand, compute_peak_concurrent_demand

    assignments, plans, aliases, total = {}, {}, [], 0
    for i, (t_name, tensor) in enumerate(graph.tensors.items()):
        pid = f"tensor_{i}"
        peak_r, peak_w = compute_peak_demand(graph, [t_name])
        plan = make_bram_plan(word_width=tensor.word_width, physical_depth=tensor.depth,
                              nreq=max(1, int(compute_peak_concurrent_demand(graph, [t_name]))))
        assignments[t_name] = pid
        plans[pid] = plan
        aliases.append(AliasAllocation(t_name, pid, 0, tensor.depth))
        total += plan.bram
    return MemoryPlanResult(
        pool_assignments=assignments, pool_plans=plans,
        tensor_plans={t: plans[p] for t, p in assignments.items()},
        alias_allocations=aliases, total_bram=total, total_lutram=0,
        is_feasible=True, certificates=[],
    )


def _score(graph, mem, target, name, detail) -> OptPoint:
    usage = compute_resource_usage(graph, mem)
    ok, viol = check_budget(usage, target)
    from barrierflow.experiments.run_baselines import _full_plan_violations
    v = _full_plan_violations(graph, mem)
    return OptPoint(name, graph.makespan, usage.bram, usage.dsp,
                    bool(ok and v == 0 and mem.is_feasible),
                    f"{detail}; violations={v}; budget={viol or 'OK'}")


def joint_ablation(
    graph_builder: Callable[..., BarrierFlowGraph],
    target: FPGATarget | None = None,
    solver_backend: str = "auto",
    **kwargs: Any,
) -> dict[str, OptPoint]:
    """RQ4: compute-only vs memory-only vs joint optimisation."""
    target = target or TARGETS["xc7a100t"]
    out: dict[str, OptPoint] = {}

    # compute-only: the memory topology is frozen at the naive layout (one
    # unbanked, unreplicated pool per tensor).  Only lanes and start times may
    # move, so every port conflict must be repaired by serializing.
    g = graph_builder(**kwargs)
    _apply_fastest_asap(g)
    naive = _naive_memory(g)
    solve = solve_schedule_detailed(g, target, naive, timeout_s=60, backend=solver_backend)
    if solve.schedule is not None:
        for name, entry in solve.schedule.items():
            g.set_schedule(name, entry.config_index, entry.start)
    out["compute_only"] = _score(
        g, naive, target, "Compute-only",
        f"memory frozen at one unbanked B=1/R=1 pool per tensor; scheduler free "
        f"(status={solve.status})")

    # memory-only: the schedule is frozen at ASAP with the fastest configs.
    # Only the memory planner may act -- it must split/bank/replicate until
    # that exact schedule is feedable, whatever it costs.
    g = graph_builder(**kwargs)
    _apply_fastest_asap(g)
    mem = plan_memory(g, target)
    out["memory_only"] = _score(
        g, mem, target, "Memory-only",
        "schedule frozen at ASAP fastest configs; memory planner free")

    # joint: the alternating optimizer.
    g = graph_builder(**kwargs)
    res = optimize(g, target, max_iterations=10, timeout_s=60, solver_backend=solver_backend)
    out["joint"] = _score(g, res.memory_plan, target, "Joint",
                          f"alternating optimizer; backend={res.solver_backend}; status={res.solver_status}")
    return out


def format_ablations(alias: AliasAblation, joint: dict[str, OptPoint]) -> str:
    lines = [
        "RQ3 -- lifetime aliasing at a fixed schedule",
        f"  pool words, distinct buffers : {alias.pool_words_distinct}",
        f"  pool words, BarrierFlow alias: {alias.pool_words_aliased}",
        f"  words recovered              : {alias.words_saved} ({alias.percent_saved:.1f}%)",
        f"  BRAM36 tiles recovered       : {alias.bram_saved} "
        f"({alias.bram_distinct} -> {alias.bram_aliased})",
        "",
        "RQ4 -- joint vs staged optimisation",
        f"  {'point':<14} {'makespan':>9} {'BRAM':>6} {'DSP':>5} {'feasible':>9}",
    ]
    for key in ("compute_only", "memory_only", "joint"):
        p = joint[key]
        lines.append(f"  {p.name:<14} {p.makespan:>9} {p.bram:>6} {p.dsp:>5} "
                     f"{'YES' if p.feasible else 'NO':>9}")
    return "\n".join(lines)
