from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph, ScheduleEntry
    from barrierflow.models.resource_model import FPGATarget
    from barrierflow.solver.memory_planner import MemoryPlanResult

try:
    from ortools.sat.python import cp_model
    HAS_ORTOOLS = True
except ImportError:
    cp_model = None
    HAS_ORTOOLS = False


@dataclass
class ScheduleSolveResult:
    schedule: dict[str, "ScheduleEntry"] | None
    status: str
    backend: str
    objective: int | None = None
    best_bound: float | None = None


def _ortools_solve(
    graph: "BarrierFlowGraph",
    target: "FPGATarget",
    memory_plan_result: Optional["MemoryPlanResult"],
    timeout_s: int,
) -> ScheduleSolveResult:
    if not HAS_ORTOOLS:
        return ScheduleSolveResult(None, "UNAVAILABLE", "ortools")

    model = cp_model.CpModel()
    max_time = sum(max((c.latency for c in op.configs), default=0) for op in graph.operations.values()) or 1000
    makespan = model.NewIntVar(0, max_time, "makespan")

    op_intervals = {}
    op_config_literals = {}
    for op_name, op in graph.operations.items():
        if not op.configs:
            continue
        start = model.NewIntVar(0, max_time, f"start_{op_name}")
        end = model.NewIntVar(0, max_time, f"end_{op_name}")
        lits = []
        for ci, cfg in enumerate(op.configs):
            lit = model.NewBoolVar(f"sel_{op_name}_{ci}")
            lits.append(lit)
            model.NewOptionalIntervalVar(start, cfg.latency, end, lit, f"op_{op_name}_{ci}")
        model.AddExactlyOne(lits)
        op_intervals[op_name] = (start, end)
        op_config_literals[op_name] = lits

    for u, v in graph.edges:
        if u not in op_intervals or v not in op_intervals:
            continue
        offset = graph.stream_offset(u, v)
        if offset is None:
            # Materialized edge (eq 13): consumer waits for the producer.
            model.Add(op_intervals[u][1] + graph.get_delay(u, v) <= op_intervals[v][0])
        else:
            # Streamed edge (eq 65): consumer trails the producer's first token.
            model.Add(op_intervals[u][0] + offset <= op_intervals[v][0])

    if memory_plan_result:
        from barrierflow.analysis.port_pressure import check_config_pool_legality
        alias_map = {a.tensor_name: a.base_address for a in memory_plan_result.alias_allocations}
        for op_name, op in graph.operations.items():
            for ci, cfg in enumerate(op.configs):
                legal = True
                for pid, plan in memory_plan_result.pool_plans.items():
                    tensors = [t for t, p in memory_plan_result.pool_assignments.items() if p == pid]
                    if not any(t in cfg.read_rate or t in cfg.write_rate for t in tensors):
                        continue
                    if not check_config_pool_legality(graph, op_name, ci, pid, tensors, plan, alias_map):
                        legal = False
                        break
                if not legal:
                    model.Add(op_config_literals[op_name][ci] == 0)

    if memory_plan_result:
        for pid, plan in memory_plan_result.pool_plans.items():
            tensors = [t for t, p in memory_plan_result.pool_assignments.items() if p == pid]
            reads, read_demands, writes, write_demands = [], [], [], []
            for op_name, op in graph.operations.items():
                if op_name not in op_intervals:
                    continue
                start_var = op_intervals[op_name][0]
                for ci, cfg in enumerate(op.configs):
                    lit = op_config_literals[op_name][ci]
                    for t in tensors:
                        for is_read, rate_dict in ((True, cfg.read_rate), (False, cfg.write_rate)):
                            rm = rate_dict.get(t)
                            if rm is None:
                                continue
                            for ps, pe, rate in rm.intervals(cfg.latency):
                                if rate <= 0 or pe <= ps:
                                    continue
                                s = model.NewIntVar(0, max_time, f"ps_{pid}_{op_name}_{ci}_{t}_{int(is_read)}_{ps}")
                                e = model.NewIntVar(0, max_time, f"pe_{pid}_{op_name}_{ci}_{t}_{int(is_read)}_{pe}")
                                model.Add(s == start_var + ps)
                                model.Add(e == start_var + pe)
                                iv = model.NewOptionalIntervalVar(s, pe - ps, e, lit, f"p_{pid}_{op_name}_{ci}_{t}_{int(is_read)}_{ps}")
                                demand = int(round(rate * 1000))
                                if is_read:
                                    reads.append(iv); read_demands.append(demand)
                                else:
                                    writes.append(iv); write_demands.append(demand)

            # One cumulative resource per pool, expressed in the same units the
            # exact checker uses (MemoryPlan.bank_service_ok):
            #     reads + replicas * writes  <=  replicas * banks * ports
            # A read is answered by any one replica; a broadcast write must land
            # in every replica, so it costs `replicas` slots.  For an
            # unreplicated pool this is the plain reads + writes <= ports rule.
            reps = plan.replicas if plan.replicas > 1 else 1
            if writes and not plan.accepts_writes:
                model.Add(0 == 1)  # READ_ONLY mirror cannot accept writes
            elif reads or writes:
                model.AddCumulative(
                    reads + writes,
                    read_demands + [d * reps for d in write_demands],
                    reps * plan.banks * plan.ports_per_bank * 1000,
                )

    # Global resources. Local LUTRAM is represented in LUT primitives.
    dsp_terms = []
    lut_terms = []
    ff_terms = []
    local_bram_terms = []
    for op_name, op in graph.operations.items():
        for ci, cfg in enumerate(op.configs):
            lit = op_config_literals[op_name][ci]
            dsp_terms.append(lit * int(cfg.dsp))
            lut_terms.append(lit * int(cfg.lut + cfg.local_lutram))
            ff_terms.append(lit * int(cfg.ff))
            local_bram_terms.append(lit * int(cfg.local_bram))

    ext_bram = memory_plan_result.total_bram if memory_plan_result else 0
    mem_lut = sum(p.lut for p in memory_plan_result.pool_plans.values()) if memory_plan_result else 0
    model.Add(sum(dsp_terms) <= target.dsp_max)
    model.Add(sum(lut_terms) + mem_lut <= target.lut_max)
    model.Add(sum(ff_terms) <= target.ff_max)
    model.Add(sum(local_bram_terms) + ext_bram <= target.bram_max)

    for start, end in op_intervals.values():
        model.Add(end <= makespan)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(timeout_s)
    # Reproducibility: multi-worker CP-SAT under a wall-clock limit can return
    # different (equally optimal) solutions between runs, which made a released
    # results table depend on machine load.  A single seeded worker makes the
    # answer a function of the model alone.  These models are small enough that
    # optimality is proved well inside the limit.
    solver.parameters.random_seed = 0
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return ScheduleSolveResult(None, status_name, "ortools", best_bound=solver.BestObjectiveBound())

    from barrierflow.ir.graph import ScheduleEntry
    schedule = {}
    for op_name, lits in op_config_literals.items():
        ci = next((i for i, lit in enumerate(lits) if solver.Value(lit)), -1)
        if ci < 0:
            continue
        start = solver.Value(op_intervals[op_name][0])
        finish = solver.Value(op_intervals[op_name][1])
        schedule[op_name] = ScheduleEntry(op_name, ci, start, finish)
    obj = max((e.finish for e in schedule.values()), default=0)
    return ScheduleSolveResult(schedule, status_name, "ortools", obj, solver.BestObjectiveBound())


def _selection_usage(graph, memory_plan_result, selection):
    from barrierflow.models.resource_model import ResourceUsage
    u = ResourceUsage()
    if memory_plan_result:
        for p in memory_plan_result.pool_plans.values():
            u.bram += p.bram
            u.lut += p.lut
    for name, ci in selection.items():
        cfg = graph.get_operation(name).configs[ci]
        u.dsp += cfg.dsp
        u.lut += cfg.lut + cfg.local_lutram
        u.ff += cfg.ff
        u.bram += cfg.local_bram
        u.lutram += cfg.local_lutram
    return u


def _portable_solve(graph, target, memory_plan_result) -> ScheduleSolveResult:
    """Deterministic legality-first fallback for environments without OR-Tools.

    This is not an optimal solver. It is explicitly reported as PORTABLE_FEASIBLE
    and is used only so the analytical core can be validated without the optional
    CP-SAT dependency.
    """
    from barrierflow.ir.graph import ScheduleEntry
    from barrierflow.models.resource_model import check_budget
    from barrierflow.analysis.port_pressure import check_pool_realizability, compute_read_demand, compute_write_demand

    # Start with the fastest configuration that is individually legal for all
    # physical pools it touches. This captures bank conflicts that an aggregate
    # cumulative-capacity constraint cannot express.
    from barrierflow.analysis.port_pressure import check_config_pool_legality
    alias_map = {a.tensor_name: a.base_address for a in (memory_plan_result.alias_allocations if memory_plan_result else [])}
    selection = {}
    legal_config_indices = {}
    for name, op in graph.operations.items():
        legal_cfgs = []
        # Test faster configurations first; retain the legal set so later
        # resource downgrades never select a bank-illegal configuration.
        for ci in sorted(range(len(op.configs)), key=lambda i: op.configs[i].latency):
            cfg = op.configs[ci]
            legal = True
            if memory_plan_result:
                for pid, plan in memory_plan_result.pool_plans.items():
                    tensors = [t for t, p in memory_plan_result.pool_assignments.items() if p == pid]
                    if any(t in cfg.read_rate or t in cfg.write_rate for t in tensors):
                        if not check_config_pool_legality(graph, name, ci, pid, tensors, plan, alias_map):
                            legal = False
                            break
            if legal:
                legal_cfgs.append(ci)
        if not legal_cfgs:
            return ScheduleSolveResult(None, "INFEASIBLE_CONFIG_BANKING", "portable")
        legal_config_indices[name] = legal_cfgs
        selection[name] = legal_cfgs[0]

    # Greedily reduce config resource demand until the full budget fits.
    for _ in range(128):
        usage = _selection_usage(graph, memory_plan_result, selection)
        ok, _ = check_budget(usage, target)
        if ok:
            break
        current_excess = (
            max(0, usage.dsp - target.dsp_max) / max(1, target.dsp_max)
            + max(0, usage.lut - target.lut_max) / max(1, target.lut_max)
            + max(0, usage.ff - target.ff_max) / max(1, target.ff_max)
            + max(0, usage.bram - target.bram_max) / max(1, target.bram_max)
        )
        best = None
        for name, op in graph.operations.items():
            old = selection[name]
            for ci in legal_config_indices[name]:
                cfg = op.configs[ci]
                if ci == old:
                    continue
                trial = dict(selection); trial[name] = ci
                tu = _selection_usage(graph, memory_plan_result, trial)
                excess = (
                    max(0, tu.dsp - target.dsp_max) / max(1, target.dsp_max)
                    + max(0, tu.lut - target.lut_max) / max(1, target.lut_max)
                    + max(0, tu.ff - target.ff_max) / max(1, target.ff_max)
                    + max(0, tu.bram - target.bram_max) / max(1, target.bram_max)
                )
                if excess >= current_excess:
                    continue
                penalty = max(0, cfg.latency - op.configs[old].latency)
                key = (excess, penalty)
                if best is None or key < best[0]:
                    best = (key, name, ci)
        if best is None:
            return ScheduleSolveResult(None, "INFEASIBLE_RESOURCES", "portable")
        selection[best[1]] = best[2]
    else:
        return ScheduleSolveResult(None, "INFEASIBLE_RESOURCES", "portable")

    # ASAP schedule for chosen configs.
    starts = {name: 0 for name in graph.operations}
    topo = graph.topological_order()
    for name in topo:
        pred_end = 0
        for p in graph.predecessors(name):
            pred_end = max(pred_end, graph.earliest_start(
                name, p, starts[p], graph.get_operation(p).configs[selection[p]].latency))
        starts[name] = pred_end

    def apply_schedule():
        for name in topo:
            graph.set_schedule(name, selection[name], starts[name])

    def propagate():
        changed = True
        while changed:
            changed = False
            for name in topo:
                required = 0
                for p in graph.predecessors(name):
                    required = max(required, graph.earliest_start(
                        name, p, starts[p], graph.get_operation(p).configs[selection[p]].latency))
                if starts[name] < required:
                    starts[name] = required
                    changed = True

    apply_schedule()
    alias_map = {a.tensor_name: a.base_address for a in (memory_plan_result.alias_allocations if memory_plan_result else [])}

    for _ in range(128):
        bad_pool = None
        bad_cycle = None
        if memory_plan_result:
            for pid, plan in memory_plan_result.pool_plans.items():
                tensors = [t for t, p in memory_plan_result.pool_assignments.items() if p == pid]
                v = check_pool_realizability(graph, pid, tensors, plan, alias_map)
                if v and (bad_cycle is None or v[0] < bad_cycle):
                    bad_pool, bad_cycle = pid, v[0]
        if bad_cycle is None:
            schedule = {
                name: ScheduleEntry(name, selection[name], starts[name], starts[name] + graph.get_operation(name).configs[selection[name]].latency)
                for name in topo
            }
            return ScheduleSolveResult(schedule, "PORTABLE_FEASIBLE", "portable", max(e.finish for e in schedule.values()))

        tensors = [t for t, p in memory_plan_result.pool_assignments.items() if p == bad_pool]
        active = []
        for name in topo:
            cfg = graph.get_operation(name).configs[selection[name]]
            if not (starts[name] <= bad_cycle < starts[name] + cfg.latency):
                continue
            if any(compute_read_demand(graph, t, bad_cycle) > 0 and name in graph.get_tensor(t).consumers for t in tensors) or \
               any(compute_write_demand(graph, t, bad_cycle) > 0 and graph.get_tensor(t).producer == name for t in tensors):
                active.append(name)

        # A self-conflict cannot be repaired by shifting; the memory planner must
        # bank or the resource-selection loop must choose a lower-rate config.
        if len(active) < 2:
            return ScheduleSolveResult(None, "INFEASIBLE_MEMORY", "portable")

        # Delay the operation with the latest topological position until the
        # other conflicting operations finish. This is conservative but legal.
        chosen = max(active, key=lambda n: topo.index(n))
        other_finish = max(
            starts[n] + graph.get_operation(n).configs[selection[n]].latency
            for n in active if n != chosen
        )
        if other_finish <= starts[chosen]:
            other_finish = starts[chosen] + 1
        starts[chosen] = other_finish
        propagate()
        apply_schedule()

    return ScheduleSolveResult(None, "UNKNOWN", "portable")


def solve_schedule_detailed(
    graph: "BarrierFlowGraph",
    target: "FPGATarget",
    memory_plan_result: Optional["MemoryPlanResult"] = None,
    timeout_s: int = 60,
    backend: str = "auto",
) -> ScheduleSolveResult:
    if backend not in {"auto", "ortools", "portable"}:
        raise ValueError("backend must be auto, ortools, or portable")
    if backend == "ortools":
        if not HAS_ORTOOLS:
            return ScheduleSolveResult(None, "UNAVAILABLE", "ortools")
        return _ortools_solve(graph, target, memory_plan_result, timeout_s)
    if backend == "portable":
        return _portable_solve(graph, target, memory_plan_result)
    if HAS_ORTOOLS:
        return _ortools_solve(graph, target, memory_plan_result, timeout_s)
    return _portable_solve(graph, target, memory_plan_result)


def solve_schedule(
    graph: "BarrierFlowGraph",
    target: "FPGATarget",
    memory_plan_result: Optional["MemoryPlanResult"] = None,
    timeout_s: int = 60,
) -> Optional[dict[str, "ScheduleEntry"]]:
    """Compatibility wrapper returning only the schedule."""
    return solve_schedule_detailed(graph, target, memory_plan_result, timeout_s, backend="auto").schedule


def solve_schedule_with_serialization(
    graph: "BarrierFlowGraph",
    target: "FPGATarget",
    serialize_pairs: list[tuple[str, str]],
    timeout_s: int = 60,
) -> Optional[dict[str, "ScheduleEntry"]]:
    # Clone-by-temporary-edges is intentionally avoided; this compatibility path
    # is only used by older baseline code. Enforce pairs on the graph if absent.
    added = []
    try:
        for a, b in serialize_pairs:
            if (a, b) not in graph.edges:
                graph.add_dependence(a, b)
                added.append((a, b))
        return solve_schedule(graph, target, None, timeout_s)
    finally:
        # Graph has no public remove-edge API; leave explicitly requested
        # serialization in place rather than mutating private state here.
        pass
