"""Physically consistent baseline comparison framework."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any

from barrierflow.ir.graph import BarrierFlowGraph, ScheduleEntry
from barrierflow.models.resource_model import (
    FPGATarget, TARGETS, ResourceUsage, compute_resource_usage, check_budget,
)
import math

from barrierflow.models.memory_library import make_bram_plan, ReplicationPolicy
from barrierflow.analysis.critical_path import compute_asap
from barrierflow.analysis.port_pressure import (
    compute_peak_demand, compute_peak_concurrent_demand,
    find_port_violations, check_pool_realizability,
)
from barrierflow.solver.optimize import optimize, fastest_config_index
from barrierflow.solver.memory_planner import plan_memory, MemoryPlanResult
from barrierflow.solver.alias_allocator import AliasAllocation


@dataclass
class BaselineResult:
    name: str
    makespan: int
    bram: int | None
    dsp: int | None
    port_violations: int | None
    is_feasible: bool
    schedule: dict[str, ScheduleEntry] | None
    description: str
    resource_usage: ResourceUsage | None = None
    solver_status: str = "N/A"
    solver_backend: str = "N/A"


def _schedule_sequential(graph: BarrierFlowGraph, selections: dict[str, int]) -> None:
    graph.clear_schedule()
    t = 0
    for name in graph.topological_order():
        ci = selections[name]
        graph.set_schedule(name, ci, t)
        t += graph.get_operation(name).configs[ci].latency


def _full_plan_violations(graph: BarrierFlowGraph, mem: MemoryPlanResult) -> int:
    """Number of *distinct* cycles that are not port-realizable.

    Summing per-pool counts double-counts a cycle that is illegal in more than
    one pool, which made the Parallel-Naive column incomparable with the
    single-pool Parallel-Ideal column.  The union is the quantity RQ1 asks for:
    how many cycles of a DAG-legal schedule the hardware cannot execute.
    """
    offsets = {a.tensor_name: a.base_address for a in mem.alias_allocations}
    bad: set[int] = set()
    for pid, plan in mem.pool_plans.items():
        tensors = [t for t, p in mem.pool_assignments.items() if p == pid]
        bad.update(check_pool_realizability(graph, pid, tensors, plan, offsets))
    return len(bad)


def _fit_sequential(graph: BarrierFlowGraph, target: FPGATarget):
    selections = {name: fastest_config_index(op) for name, op in graph.operations.items()}
    for _ in range(64):
        _schedule_sequential(graph, selections)
        mem = plan_memory(graph, target)
        usage = compute_resource_usage(graph, mem)
        violations = _full_plan_violations(graph, mem)
        ok, _ = check_budget(usage, target)
        if mem.is_feasible and violations == 0 and ok:
            return mem, usage, violations

        # Greedily choose one lower-resource/slower config that improves the
        # currently violated global budget or an individually illegal memory plan.
        current_score = (
            violations
            + max(0, usage.dsp - target.dsp_max)
            + max(0, usage.lut - target.lut_max) / 1000
            + max(0, usage.ff - target.ff_max) / 1000
            + 10 * max(0, usage.bram - target.bram_max)
        )
        best = None
        for name, op in graph.operations.items():
            old = selections[name]
            for ci, cfg in enumerate(op.configs):
                if ci == old or cfg.latency < op.configs[old].latency:
                    continue
                trial = dict(selections); trial[name] = ci
                _schedule_sequential(graph, trial)
                tmem = plan_memory(graph, target)
                tu = compute_resource_usage(graph, tmem)
                tv = _full_plan_violations(graph, tmem)
                score = (
                    tv
                    + max(0, tu.dsp - target.dsp_max)
                    + max(0, tu.lut - target.lut_max) / 1000
                    + max(0, tu.ff - target.ff_max) / 1000
                    + 10 * max(0, tu.bram - target.bram_max)
                )
                key = (score, cfg.latency - op.configs[old].latency)
                if score < current_score and (best is None or key < best[0]):
                    best = (key, name, ci)
        if best is None:
            _schedule_sequential(graph, selections)
            mem = plan_memory(graph, target)
            return mem, compute_resource_usage(graph, mem), _full_plan_violations(graph, mem)
        selections[best[1]] = best[2]

    _schedule_sequential(graph, selections)
    mem = plan_memory(graph, target)
    return mem, compute_resource_usage(graph, mem), _full_plan_violations(graph, mem)


def run_sequential(graph: BarrierFlowGraph, target: FPGATarget) -> BaselineResult:
    mem, usage, violations = _fit_sequential(graph, target)
    budget_ok, budget_v = check_budget(usage, target)
    feasible = mem.is_feasible and violations == 0 and budget_ok
    return BaselineResult(
        "Sequential", graph.makespan, usage.bram, usage.dsp, violations, feasible,
        dict(graph.schedule),
        f"Forced sequential schedule; shared physical memory planner. budget={budget_v or 'OK'}.",
        resource_usage=usage,
    )


def _apply_fastest_asap(graph: BarrierFlowGraph) -> None:
    graph.clear_schedule()
    for name, op in graph.operations.items():
        graph.set_schedule(name, fastest_config_index(op), 0)
    asap = compute_asap(graph)
    for name, start in asap.items():
        graph.set_schedule(name, graph.get_operation(name).selected_config, start)


def run_parallel_ideal(graph: BarrierFlowGraph, target: FPGATarget) -> BaselineResult:
    _apply_fastest_asap(graph)
    all_t = list(graph.tensors.keys())
    violations = find_port_violations(graph, all_t, 2)
    peak_r, peak_w = compute_peak_demand(graph, all_t)
    # Resource metrics are deliberately N/A: this is an infinite-port bound.
    return BaselineResult(
        "Parallel-Ideal", graph.makespan, None, None, len(violations), False,
        dict(graph.schedule),
        f"ASAP infinite-port lower bound. peak_R={peak_r:.0f}, peak_W={peak_w:.0f}.",
    )


def run_parallel_naive(graph: BarrierFlowGraph, target: FPGATarget) -> BaselineResult:
    _apply_fastest_asap(graph)
    assignments = {}
    plans = {}
    aliases = []
    total_bram = 0
    for i, (t_name, tensor) in enumerate(graph.tensors.items()):
        pid = f"tensor_{i}"
        peak_r, peak_w = compute_peak_demand(graph, [t_name])
        plan = make_bram_plan(word_width=tensor.word_width, physical_depth=tensor.depth,
                              nreq=max(1, int(compute_peak_concurrent_demand(graph, [t_name]))))
        assignments[t_name] = pid
        plans[pid] = plan
        aliases.append(AliasAllocation(t_name, pid, 0, tensor.depth))
        total_bram += plan.bram
    mem = MemoryPlanResult(
        pool_assignments=assignments, pool_plans=plans,
        tensor_plans={t: plans[p] for t, p in assignments.items()},
        alias_allocations=aliases, total_bram=total_bram, total_lutram=0,
        is_feasible=True, certificates=[],
    )
    violations = _full_plan_violations(graph, mem)
    usage = compute_resource_usage(graph, mem)
    budget_ok, budget_v = check_budget(usage, target)
    feasible = violations == 0 and budget_ok
    return BaselineResult(
        "Parallel-Naive", graph.makespan, usage.bram, usage.dsp, violations, feasible,
        dict(graph.schedule),
        f"ASAP, one unbanked B=1/R=1 pool per tensor. budget={budget_v or 'OK'}.",
        resource_usage=usage,
    )


def _per_tensor_plan(graph: BarrierFlowGraph, chooser) -> MemoryPlanResult:
    """One pool per tensor, geometry chosen by ``chooser(peak_r, peak_w)``.

    No aliasing, no pool sharing, no splitting decisions -- the structure a
    competent engineer writes without the two-graph analysis.
    """
    assignments, plans, aliases, total = {}, {}, [], 0
    for i, (t_name, tensor) in enumerate(graph.tensors.items()):
        if graph.is_streamed(t_name):
            continue
        peak_r, peak_w = compute_peak_demand(graph, [t_name])
        banks, replicas, policy = chooser(peak_r, peak_w)
        pid = f"tensor_{i}"
        plan = make_bram_plan(word_width=tensor.word_width, physical_depth=tensor.depth,
                              banks=banks, replicas=replicas, replication_policy=policy,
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


def _pow2_at_least(x: float, cap: int = 16) -> int:
    b = 1
    while b < x and b < cap:
        b *= 2
    return b


def run_heuristic_bank(graph: BarrierFlowGraph, target: FPGATarget) -> BaselineResult:
    """Bank every tensor to cover its own peak demand. No aliasing, no splitting."""
    _apply_fastest_asap(graph)
    chooser = lambda pr, pw: (_pow2_at_least((pr + pw) / 2.0), 1, None)
    mem = _per_tensor_plan(graph, chooser)
    violations = _full_plan_violations(graph, mem)
    usage = compute_resource_usage(graph, mem)
    budget_ok, budget_v = check_budget(usage, target)
    return BaselineResult(
        "Heuristic-Bank", graph.makespan, usage.bram, usage.dsp, violations,
        violations == 0 and budget_ok, dict(graph.schedule),
        f"Per-tensor pool banked to cover its own peak demand. budget={budget_v or 'OK'}.",
        resource_usage=usage,
    )


def run_heuristic_mirror(graph: BarrierFlowGraph, target: FPGATarget) -> BaselineResult:
    """Mirror every read-only tensor to cover its peak read demand."""
    _apply_fastest_asap(graph)

    def chooser(pr, pw):
        if pw > 0:
            return (_pow2_at_least((pr + pw) / 2.0), 1, None)
        r = min(4, max(1, math.ceil(pr / 2.0)))
        return (1, r, ReplicationPolicy.READ_ONLY if r > 1 else None)

    mem = _per_tensor_plan(graph, chooser)
    violations = _full_plan_violations(graph, mem)
    usage = compute_resource_usage(graph, mem)
    budget_ok, budget_v = check_budget(usage, target)
    return BaselineResult(
        "Heuristic-Mirror", graph.makespan, usage.bram, usage.dsp, violations,
        violations == 0 and budget_ok, dict(graph.schedule),
        f"Per-tensor pool mirrored to cover peak reads. budget={budget_v or 'OK'}.",
        resource_usage=usage,
    )


def run_barrierflow(
    graph_builder: Callable[..., BarrierFlowGraph], target: FPGATarget,
    solver_backend: str = "auto", **builder_kwargs: Any,
) -> BaselineResult:
    """The BarrierFlow row: the compiler as it actually runs.

    This takes the *builder* rather than a graph because several of the
    transformations rewrite the graph -- FIFO conversion changes rates, row-pitch
    padding changes a layout constant -- and each is a candidate evaluated by
    replanning, not a decision that can be made locally.
    ``optimize_with_streaming`` is that portfolio. Running plain ``optimize``
    here reports a compiler with its memory-synthesis passes switched off, which
    was the state of this comparison until round v3 and understated it badly:
    linear attention at 16 lanes came out at 160 BRAM and over budget, where the
    full pipeline reaches 67 at the same makespan.
    """
    from barrierflow.solver.optimize import optimize_with_streaming

    result, graph, _applied = optimize_with_streaming(
        graph_builder, target, solver_backend=solver_backend,
        max_iterations=10, timeout_s=60, **builder_kwargs)
    violations = _full_plan_violations(graph, result.memory_plan)
    budget_ok, budget_v = check_budget(result.resource_usage, target)
    feasible = result.converged and result.memory_plan.is_feasible and violations == 0 and budget_ok
    return BaselineResult(
        "BarrierFlow", result.makespan, result.resource_usage.bram,
        result.resource_usage.dsp, violations, feasible, result.schedule,
        f"Joint optimization; backend={result.solver_backend}; status={result.solver_status}; budget={budget_v or 'OK'}.",
        resource_usage=result.resource_usage, solver_status=result.solver_status,
        solver_backend=result.solver_backend,
    )


def compare_baselines(
    graph_builder: Callable[..., BarrierFlowGraph],
    target: FPGATarget | None = None,
    solver_backend: str = "auto",
    **builder_kwargs: Any,
) -> dict[str, BaselineResult]:
    target = target or TARGETS["xc7a100t"]
    return {
        "sequential": run_sequential(graph_builder(**builder_kwargs), target),
        "parallel_ideal": run_parallel_ideal(graph_builder(**builder_kwargs), target),
        "parallel_naive": run_parallel_naive(graph_builder(**builder_kwargs), target),
        "heuristic_bank": run_heuristic_bank(graph_builder(**builder_kwargs), target),
        "heuristic_mirror": run_heuristic_mirror(graph_builder(**builder_kwargs), target),
        "barrierflow": run_barrierflow(graph_builder, target, solver_backend,
                                       **builder_kwargs),
    }


def print_comparison(results: dict[str, BaselineResult]) -> str:
    header = f"{'Baseline':<20} {'Makespan':>10} {'BRAM':>8} {'DSP':>6} {'Violations':>10} {'Feasible':>8}"
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for key in ("sequential", "parallel_ideal", "parallel_naive",
                "heuristic_bank", "heuristic_mirror", "barrierflow"):
        r = results[key]
        bram = "N/A" if r.bram is None else str(r.bram)
        dsp = "N/A" if r.dsp is None else str(r.dsp)
        vio = "N/A" if r.port_violations is None else str(r.port_violations)
        lines.append(f"{r.name:<20} {r.makespan:>10} {bram:>8} {dsp:>6} {vio:>10} {'YES' if r.is_feasible else 'NO':>8}")
    lines.append(sep)
    seq, bf, ideal = results["sequential"], results["barrierflow"], results["parallel_ideal"]
    if bf.makespan:
        lines.append(f"BarrierFlow speedup vs Sequential: {seq.makespan / bf.makespan:.3f}x")
        lines.append(f"BarrierFlow efficiency vs Ideal: {ideal.makespan / bf.makespan:.3f}")
    if seq.bram is not None and bf.bram is not None:
        lines.append(f"BRAM delta vs Sequential: {bf.bram - seq.bram:+d} tiles")
    lines.append(f"BarrierFlow solver status: {bf.solver_status}")
    lines.append(f"BarrierFlow backend: {bf.solver_backend}")
    return "\n".join(lines)


def run_linear_attention_comparison(N: int = 128, Df: int = 64, Dv: int = 64,
                                    solver_backend: str = "auto",
                                    target: FPGATarget | None = None) -> dict[str, BaselineResult]:
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    results = compare_baselines(
        build_linear_attention_graph, target=target,
        N=N, Df=Df, Dv=Dv, solver_backend=solver_backend
    )
    print(print_comparison(results))
    return results


def run_dense_attention_comparison(N: int = 64, d: int = 32,
                                   solver_backend: str = "auto",
                                   target: FPGATarget | None = None) -> dict[str, BaselineResult]:
    from barrierflow.experiments.dense_attention import build_dense_attention_graph
    results = compare_baselines(build_dense_attention_graph, target=target,
                                N=N, d=d, solver_backend=solver_backend)
    print(print_comparison(results))
    return results


def run_multiquery_comparison(heads: int = 2, N: int = 64, Df: int = 32, Dv: int = 32,
                              solver_backend: str = "auto",
                              target: FPGATarget | None = None) -> dict[str, BaselineResult]:
    from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
    results = compare_baselines(build_multiquery_attention_graph, target=target,
                                heads=heads, N=N, Df=Df, Dv=Dv,
                                solver_backend=solver_backend)
    print(print_comparison(results))
    return results


def run_nystrom_comparison(N: int = 64, d: int = 32, m: int = 16,
                           solver_backend: str = "auto",
                           target: FPGATarget | None = None) -> dict[str, BaselineResult]:
    from barrierflow.experiments.nystrom_attention import build_nystrom_attention_graph
    results = compare_baselines(build_nystrom_attention_graph, target=target,
                                N=N, d=d, m=m, solver_backend=solver_backend)
    print(print_comparison(results))
    return results


def run_synthetic_comparison(num_branches: int = 2, work: int = 4000,
                             shared_size: int = 4096, solver_backend: str = "auto",
                             target: FPGATarget | None = None) -> dict[str, BaselineResult]:
    from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join
    results = compare_baselines(
        build_synthetic_fork_join, target=target, num_branches=num_branches,
        work_per_branch=work, shared_tensor_size=shared_size,
        solver_backend=solver_backend,
    )
    print(print_comparison(results))
    return results
