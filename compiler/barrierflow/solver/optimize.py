"""Alternating schedule-memory optimizer for the BarrierFlow Python core."""
from __future__ import annotations

from dataclasses import dataclass, field

from barrierflow.ir.graph import BarrierFlowGraph, ScheduleEntry
from barrierflow.models.resource_model import (
    FPGATarget, ResourceUsage, compute_resource_usage, check_budget,
)
from barrierflow.analysis.critical_path import compute_asap  # honours stream offsets
from barrierflow.analysis.port_pressure import check_pool_realizability
from barrierflow.analysis.dependence import find_independent_pairs
from barrierflow.solver.overlap_search import estimate_overlap_benefit
from barrierflow.solver.memory_planner import plan_memory, MemoryPlanResult
from barrierflow.solver.cpsat_oracle import solve_schedule_detailed


@dataclass
class OptimizationResult:
    schedule: dict[str, ScheduleEntry]
    memory_plan: MemoryPlanResult
    resource_usage: ResourceUsage
    makespan: int
    iterations: int
    converged: bool
    solver_status: str
    solver_backend: str = "unknown"
    log: list[str] = field(default_factory=list)


def fastest_config_index(op) -> int:
    return min(range(len(op.configs)), key=lambda i: op.configs[i].latency)


def _apply_asap_schedule(graph: BarrierFlowGraph, selections: dict[str, int] | None = None) -> None:
    graph.clear_schedule()
    for name, op in graph.operations.items():
        ci = selections[name] if selections and name in selections else fastest_config_index(op)
        graph.set_schedule(name, ci, 0)
    asap = compute_asap(graph)
    for name, start in asap.items():
        graph.set_schedule(name, graph.get_operation(name).selected_config, start)


def _validate_design(graph: BarrierFlowGraph, mem: MemoryPlanResult, target: FPGATarget):
    # Streamed FIFOs are sized against the schedule that was actually chosen,
    # not the one their candidate assumed, before anything is totalled.
    if graph.streamed_tensors:
        from barrierflow.solver.stream_convert import resize_fifos
        resize_fifos(graph)
    alias_map = {a.tensor_name: a.base_address for a in mem.alias_allocations}
    total_violations = 0
    pool_details = {}
    for pid, plan in mem.pool_plans.items():
        tensors = [t for t, p in mem.pool_assignments.items() if p == pid]
        v = check_pool_realizability(graph, pid, tensors, plan, alias_map)
        if v:
            pool_details[pid] = v
            total_violations += len(v)
    usage = compute_resource_usage(graph, mem)
    budget_ok, budget_violations = check_budget(usage, target)
    legal = mem.is_feasible and total_violations == 0 and budget_ok
    return legal, total_violations, usage, budget_violations, pool_details


def _choose_serialization_pair(graph: BarrierFlowGraph, bad_pools: dict[str, list[int]], mem: MemoryPlanResult):
    if not bad_pools:
        return None
    earliest_pid = min(bad_pools, key=lambda p: bad_pools[p][0])
    cycle = bad_pools[earliest_pid][0]
    tensors = [t for t, p in mem.pool_assignments.items() if p == earliest_pid]
    active = []
    for name, entry in graph.schedule.items():
        if not (entry.start <= cycle < entry.finish):
            continue
        op = graph.get_operation(name)
        cfg = op.configs[entry.config_index]
        rel = cycle - entry.start
        touches = any(cfg.read_rate_for(t).at(rel) > 0 or cfg.write_rate_for(t).at(rel) > 0 for t in tensors)
        if touches:
            active.append(name)
    independent = set(tuple(sorted(p)) for p in find_independent_pairs(graph))
    viable = [
        (a, b)
        for i, a in enumerate(active)
        for b in active[i + 1:]
        if tuple(sorted((a, b))) in independent
    ]
    if not viable:
        return None
    # §16 (choosing the least transformation): when an overlap has to be given
    # up, give up the one worth the least.  estimate_overlap_benefit is the
    # ideal speedup S = (T_A + T_B) / max(T_A, T_B) of running the pair
    # concurrently (eq 29), so serializing the minimum-benefit pair costs the
    # least potential makespan.
    return min(viable, key=lambda p: estimate_overlap_benefit(graph, [p[0]], [p[1]]))


def optimize_with_streaming(
    graph_builder,
    target: FPGATarget,
    solver_backend: str = "auto",
    max_iterations: int = 10,
    timeout_s: int = 300,
    max_fifo_bits: int = 1 << 16,
    **builder_kwargs,
):
    """Optimize with FIFO conversion treated as a candidate, not a default.

    Streaming pins the rate of every operation in a converted region
    (see ``solver/stream_convert``), and that interacts with the *global*
    resource budget: pinning an operation with slack to a wide rate can spend
    the BRAM the critical path needed, forcing a lane downgrade elsewhere that
    costs more than the pipelining saved.  The per-edge benefit test cannot see
    that, because it is local.

    So the choice is made by evaluating it: the materialized design plus one
    streamed design per viable common rate, keeping the best *legal* result.
    Returns ``(OptimizationResult, graph, applied_candidates)``.
    """
    from barrierflow.solver.stream_convert import apply_streaming

    def score(res):
        # Legality, then the objective, then cost -- and cost has to mean both
        # budgets. Ranking the tie-break on BRAM alone is the same mistake the
        # v2 synthesis round found inside the pool planner: the request router
        # is the dominant fabric cost, so a candidate that spends a tile to
        # turn a crossbar into a rotation looks *worse* under a BRAM-only
        # score while being several times cheaper on the device that has to
        # hold it. Both are weighed against their own budget.
        u = res.resource_usage
        return (0 if res.converged else 1, res.makespan,
                u.bram / max(1, target.bram_max) + u.lut / max(1, target.lut_max))

    from barrierflow.models.memory_library import MAX_BANKS
    from barrierflow.solver.pitch_pad import (pad_candidates, pad_row_pitch,
                                              padding_would_help)

    def build(lanes=None, pad: tuple[str, ...] = ()):
        g = graph_builder(**builder_kwargs)
        for t_name in pad:
            pad_row_pitch(g, t_name)
        applied = ([] if lanes is None
                   else apply_streaming(g, max_fifo_bits=max_fifo_bits, lanes=lanes))
        return g, applied

    base_graph, _ = build()
    base = optimize(base_graph, target, max_iterations, timeout_s, solver_backend)
    best = (score(base), base, base_graph, [], None)

    probe = graph_builder(**builder_kwargs)
    rates = sorted({cfg.lanes for op in probe.operations.values() for cfg in op.configs})
    for lanes in rates:
        g, applied = build(lanes)
        if not applied:
            continue
        res = optimize(g, target, max_iterations, timeout_s, solver_backend)
        cand = (score(res), res, g, applied, lanes)
        if cand[0] < best[0]:
            best = cand

    # Row-pitch padding (solver/pitch_pad) is evaluated last and only once,
    # against the winner.  It cannot change any operation's latency -- the
    # padding words are never accessed -- so it cannot change which streaming
    # choice was right; what it changes is whether a transposed read is
    # routable, and that is a memory question decided by replanning.  It is
    # still a *candidate*: the extra words cost tiles, and a design that is
    # tight on BRAM may prefer the crossbar it already fits.
    # Row-pitch padding, evaluated as a small product rather than one step.
    #
    # Two things made a single pass order-dependent, and both bit on Nystrom.
    #
    #   * The natural candidate set is plan-directed -- the tensors whose pool
    #     needs a crossbar in the current best design -- but that can only
    #     nominate tensors the current winner happens to have put in a crossbar
    #     pool. The structural set (every tensor whose row pitch shares a factor
    #     with the bank count) needs only the graph, so it does not move with
    #     the exploration order. Both are tried.
    #   * Padding inherits the winning *streaming* choice, and it should not.
    #     Streaming pins rates to make a FIFO legal; padding changes which
    #     memory plan is cheapest, and the two interact. On Nystrom the fast
    #     design needs padding and *no* streaming, which a pass that carried the
    #     winner's streaming choice forward could never reach.
    #
    # Concretely: 11,467 cycles with the inherited choice, 6,898 without --
    # 1.66x, inside every budget of the part, zero port violations. Padding
    # never changes an operation's latency, so none of these can make the
    # schedule worse; each is accepted only on the portfolio score.
    structural = tuple(sorted(t for t in probe.tensors
                              if padding_would_help(probe, t, MAX_BANKS)))
    plan_directed = tuple(sorted(pad_candidates(best[2], best[1].memory_plan)))
    tried: set[tuple[tuple[str, ...], object]] = set()
    for pads in (plan_directed, structural):
        if not pads:
            continue
        for lanes in (best[4], None):
            if (pads, lanes) in tried:
                continue
            tried.add((pads, lanes))
            g, applied = build(lanes, pads)
            res = optimize(g, target, max_iterations, timeout_s, solver_backend)
            cand = (score(res), res, g, applied, lanes)
            if cand[0] < best[0]:
                best = cand

    return best[1], best[2], best[3]


def optimize(
    graph: BarrierFlowGraph,
    target: FPGATarget,
    max_iterations: int = 10,
    timeout_s: int = 300,
    solver_backend: str = "auto",
) -> OptimizationResult:
    log = ["BarrierFlow alternating optimizer"]
    _apply_asap_schedule(graph)
    log.append(f"ASAP fastest-config makespan={graph.makespan}")

    best = None
    solver_status = "NOT_RUN"
    solver_used = solver_backend
    iterations = 0

    for iteration in range(max_iterations):
        iterations = iteration + 1
        mem = plan_memory(graph, target)
        legal, nviol, usage, budget_v, pool_v = _validate_design(graph, mem, target)
        log.append(
            f"iter={iterations} makespan={graph.makespan} ext_bram={mem.total_bram} "
            f"total_bram={usage.bram} violations={nviol} budget={budget_v or 'OK'}"
        )

        if legal:
            candidate = (graph.makespan, dict(graph.schedule), mem, usage)
            if best is None or candidate[0] < best[0]:
                best = candidate

        # Ask the scheduling backend to improve/repair the current schedule for
        # this exact physical memory topology.
        solve = solve_schedule_detailed(
            graph, target, mem, timeout_s=min(timeout_s, 60), backend=solver_backend
        )
        solver_status = solve.status
        solver_used = solve.backend
        log.append(f"solver={solve.backend}:{solve.status}")

        if solve.schedule is not None:
            old = {(n, e.config_index, e.start) for n, e in graph.schedule.items()}
            for name, entry in solve.schedule.items():
                graph.set_schedule(name, entry.config_index, entry.start)
            new = {(n, e.config_index, e.start) for n, e in graph.schedule.items()}

            # Critical: memory is always replanned for the new schedule before
            # it can be stored as a feasible design point.
            new_mem = plan_memory(graph, target)
            new_legal, new_nviol, new_usage, new_budget_v, _ = _validate_design(graph, new_mem, target)
            log.append(
                f"post-solve makespan={graph.makespan} ext_bram={new_mem.total_bram} "
                f"total_bram={new_usage.bram} violations={new_nviol} budget={new_budget_v or 'OK'}"
            )
            if new_legal:
                candidate = (graph.makespan, dict(graph.schedule), new_mem, new_usage)
                if best is None or candidate[0] < best[0]:
                    best = candidate
            if new == old and new_legal:
                break
            continue

        # If the memory topology itself is illegal and the solver cannot repair
        # it, add one explicit serialization edge between independent conflicting
        # operations and retry. This is a correctness fallback, not an optimality
        # claim.
        pair = _choose_serialization_pair(graph, pool_v, mem)
        if pair is None:
            break
        a, b = pair
        try:
            graph.add_dependence(a, b)
        except (ValueError, KeyError):
            try:
                graph.add_dependence(b, a)
            except (ValueError, KeyError):
                break
        selections = {n: e.config_index for n, e in graph.schedule.items()}
        _apply_asap_schedule(graph, selections)
        log.append(f"serialized {a}/{b}; makespan={graph.makespan}")

    if best is None:
        # Return the current state explicitly as infeasible; do not disguise an
        # over-budget or port-illegal design as a successful result.
        mem = plan_memory(graph, target)
        _, _, usage, budget_v, _ = _validate_design(graph, mem, target)
        return OptimizationResult(
            schedule=dict(graph.schedule), memory_plan=mem, resource_usage=usage,
            makespan=graph.makespan, iterations=iterations, converged=False,
            solver_status=solver_status if solver_status != "NOT_RUN" else "INFEASIBLE",
            solver_backend=solver_used, log=log + [f"INFEASIBLE: {budget_v}"],
        )

    makespan, schedule, mem, usage = best
    for name, entry in schedule.items():
        graph.set_schedule(name, entry.config_index, entry.start)
    legal, _, usage, _, _ = _validate_design(graph, mem, target)
    return OptimizationResult(
        schedule=schedule, memory_plan=mem, resource_usage=usage,
        makespan=makespan, iterations=iterations, converged=legal,
        solver_status=solver_status, solver_backend=solver_used, log=log,
    )
