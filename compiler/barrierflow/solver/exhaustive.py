"""Brute-force optimal schedules for tiny graphs (Milestone 3 / §20).

Both scheduling backends are heuristics *with respect to the full joint
problem*: CP-SAT is exact only for a fixed memory plan, and the outer loop in
`optimize()` alternates between the two.  Milestone 3 does not let that stand
on assertion -- it requires "compare against exhaustive enumeration on tiny
graphs to verify optimality gaps".  This module is that oracle.

It enumerates every (config selection, start vector) pair and keeps the
minimum-makespan one that is simultaneously precedence-legal, budget-legal and
port-realizable under the supplied memory plan.  No candidate start set is
guessed and no schedule shape is assumed.  The only reduction applied is that
start vectors are normalised so ``min(start) == 0``; this is without loss of
generality because every constraint in the model -- precedence, per-cycle port
service, bank occupancy, alias lifetimes -- is invariant under a uniform shift
of all start times.

Intended for graphs of a handful of operations.  ``solve_exhaustive`` reports
whether it actually finished the space (``exhausted``) so a caller can never
mistake a truncated search for a proof.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING, Optional

from barrierflow.analysis.port_pressure import check_pool_realizability
from barrierflow.models.resource_model import check_budget, compute_resource_usage

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph
    from barrierflow.models.resource_model import FPGATarget
    from barrierflow.solver.memory_planner import MemoryPlanResult


@dataclass
class ExhaustiveResult:
    """Outcome of a complete enumeration."""

    makespan: int | None
    selection: dict[str, int] | None
    starts: dict[str, int] | None
    evaluated: int = 0
    exhausted: bool = True
    log: list[str] = field(default_factory=list)


def _legal(graph, target, mem_result) -> bool:
    """Port-realizability plus global resource budget for the current schedule."""
    if mem_result is not None:
        offsets = {a.tensor_name: a.base_address for a in mem_result.alias_allocations}
        for pid, plan in mem_result.pool_plans.items():
            tensors = [t for t, p in mem_result.pool_assignments.items() if p == pid]
            if check_pool_realizability(graph, pid, tensors, plan, offsets):
                return False
    ok, _ = check_budget(compute_resource_usage(graph, mem_result), target)
    return ok


def solve_exhaustive(
    graph: "BarrierFlowGraph",
    target: "FPGATarget",
    mem_result: Optional["MemoryPlanResult"] = None,
    horizon: int | None = None,
    max_evaluations: int = 200_000,
) -> ExhaustiveResult:
    """Return the provably optimal port-realizable schedule, or None.

    Args:
        horizon: Latest admissible start.  Defaults to the makespan of the
            fully sequential schedule under the current config selection, which
            is always achievable and therefore an upper bound on the optimum.
        max_evaluations: Safety valve.  If exceeded, ``exhausted`` is False and
            the returned schedule is only the best one *seen*, not the optimum.
    """
    ops = graph.topological_order()
    if not ops:
        return ExhaustiveResult(0, {}, {}, 0, True, ["empty graph"])

    saved = {n: (e.config_index, e.start) for n, e in graph.schedule.items()}
    best: tuple[int, dict[str, int], dict[str, int]] | None = None
    evaluated = 0
    truncated = False

    config_ranges = [range(len(graph.get_operation(n).configs)) for n in ops]

    for selection_tuple in product(*config_ranges):
        selection = dict(zip(ops, selection_tuple))
        lat = {n: graph.get_operation(n).configs[selection[n]].latency for n in ops}
        seq_total = sum(lat.values())
        limit = seq_total if horizon is None else min(horizon, seq_total)

        # Minimum remaining critical path from each op, for upper-bound pruning.
        tail: dict[str, int] = {}
        for n in reversed(ops):
            succ = graph.successors(n)
            reach = []
            for s in succ:
                offset = graph.stream_offset(n, s)
                # A streamed successor starts `offset` after this op starts,
                # not after it finishes, so it contributes offset + tail[s].
                reach.append(offset + tail[s] - lat[n] if offset is not None
                             else tail[s] + graph.get_delay(n, s))
            tail[n] = lat[n] + max(reach, default=0)

        starts: dict[str, int] = {}

        def dfs(idx: int) -> None:
            nonlocal best, evaluated, truncated
            if truncated:
                return
            if idx == len(ops):
                if min(starts.values()) != 0:
                    return  # not the shift-normalised representative
                makespan = max(starts[n] + lat[n] for n in ops)
                if best is not None and makespan >= best[0]:
                    return
                evaluated += 1
                if evaluated > max_evaluations:
                    truncated = True
                    return
                graph.clear_schedule()
                for n in ops:
                    graph.set_schedule(n, selection[n], starts[n])
                if _legal(graph, target, mem_result):
                    best = (makespan, dict(selection), dict(starts))
                return

            n = ops[idx]
            lb = 0
            for p in graph.predecessors(n):
                lb = max(lb, graph.earliest_start(n, p, starts[p], lat[p]))
            ub = limit
            if best is not None:
                ub = min(ub, best[0] - tail[n])
            for s in range(lb, ub + 1):
                starts[n] = s
                dfs(idx + 1)
                if truncated:
                    return
            starts.pop(n, None)

        dfs(0)
        if truncated:
            break

    graph.clear_schedule()
    for n, (ci, st) in saved.items():
        graph.set_schedule(n, ci, st)

    if best is None:
        return ExhaustiveResult(None, None, None, evaluated, not truncated,
                                ["no port-realizable schedule exists in the enumerated space"])
    return ExhaustiveResult(best[0], best[1], best[2], evaluated, not truncated,
                            [f"optimum {best[0]} after {evaluated} legality evaluations"])


def optimality_gap(
    graph: "BarrierFlowGraph",
    target: "FPGATarget",
    mem_result: Optional["MemoryPlanResult"],
    heuristic_makespan: int,
    **kwargs,
) -> tuple[float | None, ExhaustiveResult]:
    """Return (heuristic / optimum, oracle result). 1.0 means provably optimal."""
    ref = solve_exhaustive(graph, target, mem_result, **kwargs)
    if ref.makespan is None or ref.makespan == 0:
        return None, ref
    return heuristic_makespan / ref.makespan, ref
