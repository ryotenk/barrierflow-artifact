from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict, Counter
import networkx as nx

from barrierflow.ir.graph import BarrierFlowGraph


@dataclass
class MemoryPoolAssignment:
    mapping: dict[str, str]


def compute_read_demand(graph: BarrierFlowGraph, tensor_name: str, cycle: int) -> float:
    demand = 0.0
    tensor = graph.get_tensor(tensor_name)
    for consumer in tensor.consumers:
        entry = graph.get_schedule_entry(consumer)
        if entry.start <= cycle < entry.finish:
            cfg = graph.get_operation(consumer).configs[entry.config_index]
            demand += cfg.read_rate_for(tensor_name).at(cycle - entry.start)
    return demand


def compute_write_demand(graph: BarrierFlowGraph, tensor_name: str, cycle: int) -> float:
    tensor = graph.get_tensor(tensor_name)
    if tensor.producer is None:
        return 0.0
    entry = graph.get_schedule_entry(tensor.producer)
    if entry.start <= cycle < entry.finish:
        cfg = graph.get_operation(tensor.producer).configs[entry.config_index]
        return cfg.write_rate_for(tensor_name).at(cycle - entry.start)
    return 0.0


def compute_pool_demand(graph: BarrierFlowGraph, pool_tensors: list[str], cycle: int) -> tuple[float, float]:
    return (
        sum(compute_read_demand(graph, t, cycle) for t in pool_tensors),
        sum(compute_write_demand(graph, t, cycle) for t in pool_tensors),
    )


def _graph_cache(graph, name: str) -> dict:
    """Return a memo store that lives on ``graph`` itself.

    These caches used to be module-level dicts keyed on ``id(graph)``.  CPython
    reuses the address of a freed object, so an ``id``-keyed entry could be
    served for a *different* graph that happened to be allocated at the same
    address -- returning, for example, a stale "this config is port-legal"
    answer for a graph whose tensors are a different size.  Storing the memo on
    the graph makes the key unforgeable and lets the cache die with the graph
    instead of growing without bound across workloads.
    """
    try:
        store = graph.__dict__.setdefault("_bf_caches", {})
    except AttributeError:
        return {}  # object without a writable __dict__: correct, just uncached
    return store.setdefault(name, {})


def _schedule_signature(graph: BarrierFlowGraph) -> tuple:
    return tuple(sorted((n, e.config_index, e.start, e.finish) for n, e in graph.schedule.items()))

def _get_phase_boundaries(graph: BarrierFlowGraph) -> list[int]:
    cache = _graph_cache(graph, "phase_boundaries")
    key = _schedule_signature(graph)
    cached = cache.get(key)
    if cached is not None:
        return cached
    points: set[int] = {0}
    for entry in graph.schedule.values():
        points.add(entry.start)
        points.add(entry.finish)
        cfg = graph.get_operation(entry.op_name).configs[entry.config_index]
        for rate_dict in (cfg.read_rate, cfg.write_rate):
            for rm in rate_dict.values():
                for cp in rm.change_points(cfg.latency):
                    points.add(entry.start + cp)
    result = sorted(points)
    cache[key] = result
    return result


def compute_peak_demand(graph: BarrierFlowGraph, pool_tensors: list[str]) -> tuple[float, float]:
    points = _get_phase_boundaries(graph)
    peak_r = peak_w = 0.0
    for c in points:
        r, w = compute_pool_demand(graph, pool_tensors, c)
        peak_r = max(peak_r, r)
        peak_w = max(peak_w, w)
    return peak_r, peak_w


def compute_peak_concurrent_demand(graph: BarrierFlowGraph, pool_tensors: list[str]) -> float:
    """Largest number of accesses this pool must serve in any *single* cycle.

    ``compute_peak_demand`` returns the peak read and the peak write
    independently; adding them describes a cycle that may never happen.  The
    router is sized from this figure, and synthesis showed the router is the
    dominant fabric cost, so the difference is not academic -- it decides how
    wide a crossbar gets built.
    """
    points = _get_phase_boundaries(graph)
    peak = 0.0
    for c in points:
        r, w = compute_pool_demand(graph, pool_tensors, c)
        peak = max(peak, r + w)
    return peak


def find_port_violations(graph: BarrierFlowGraph, pool_tensors: list[str], ports: int = 2) -> list[int]:
    """Return every cycle whose aggregate accesses exceed ``ports``."""
    points = _get_phase_boundaries(graph)
    violations: list[int] = []
    for i in range(len(points) - 1):
        start, end = points[i], points[i + 1]
        if start >= end:
            continue
        r, w = compute_pool_demand(graph, pool_tensors, start)
        if r + w > ports:
            violations.extend(range(start, end))
    return violations


def _tensor_request_signature(graph: BarrierFlowGraph, tensor_name: str) -> tuple:
    t = graph.get_tensor(tensor_name)
    # Depth participates in the key: the same op/config over a differently
    # sized tensor produces a different legal address set.
    ops = [("#depth", t.depth, 0, 0)]
    if t.producer and t.producer in graph.schedule:
        e = graph.get_schedule_entry(t.producer)
        ops.append((t.producer, e.config_index, e.start, e.finish))
    for c in t.consumers:
        if c in graph.schedule:
            e = graph.get_schedule_entry(c)
            ops.append((c, e.config_index, e.start, e.finish))
    return tuple(sorted(ops))

def _tensor_actual_requests(graph: BarrierFlowGraph, tensor_name: str) -> dict[int, list[tuple[str, int]]]:
    """Cached logical requests for one tensor: cycle -> [(R/W, logical_addr)]."""
    cache = _graph_cache(graph, "tensor_requests")
    key = (tensor_name, _tensor_request_signature(graph, tensor_name))
    cached = cache.get(key)
    if cached is not None:
        return cached
    out: dict[int, list[tuple[str, int]]] = defaultdict(list)
    tensor = graph.get_tensor(tensor_name)
    if tensor.producer:
        entry = graph.get_schedule_entry(tensor.producer)
        cfg = graph.get_operation(tensor.producer).configs[entry.config_index]
        pat = cfg.write_access.get(tensor_name)
        if pat is not None:
            rm = cfg.write_rate_for(tensor_name)
            for s, e, rate in rm.intervals(cfg.latency):
                if rate <= 0:
                    continue
                for rel in range(s, e):
                    for logical in pat.addresses_at(rel, cfg.lanes):
                        out[entry.start + rel].append(("W", logical))
    for consumer in tensor.consumers:
        entry = graph.get_schedule_entry(consumer)
        cfg = graph.get_operation(consumer).configs[entry.config_index]
        pat = cfg.read_access.get(tensor_name)
        if pat is None:
            continue
        rm = cfg.read_rate_for(tensor_name)
        for s, e, rate in rm.intervals(cfg.latency):
            if rate <= 0:
                continue
            for rel in range(s, e):
                for logical in pat.addresses_at(rel, cfg.lanes):
                    out[entry.start + rel].append(("R", logical))
    cache[key] = out
    return out

def _collect_actual_requests(
    graph: BarrierFlowGraph,
    tensors: list[str],
    alias_offsets: dict[str, int],
) -> tuple[dict[int, list[tuple[str, str, int]]], set[int]]:
    requests: dict[int, list[tuple[str, str, int]]] = defaultdict(list)
    bad_cycles: set[int] = set()
    for t_name in tensors:
        t = graph.get_tensor(t_name)
        base = alias_offsets.get(t_name, 0)
        for cycle, reqs in _tensor_actual_requests(graph, t_name).items():
            for kind, logical in reqs:
                if not (0 <= logical < t.depth):
                    bad_cycles.add(cycle)
                else:
                    requests[cycle].append((kind, t_name, base + logical))
    return requests, bad_cycles

def check_pool_realizability(
    graph: BarrierFlowGraph,
    pool_id: str,
    tensors: list[str],
    plan,
    alias_offsets: dict[str, int],
) -> list[int]:
    """Exact legality check for one physical pool.

    Checks aggregate service capacity, logical/physical address bounds, per-bank
    port occupancy, write/write collisions, read-during-write hazards, and the
    current READ_ONLY replication policy.
    """
    violations: set[int] = set()

    # Aggregate demand catches operations without explicit AccessPatterns.
    points = _get_phase_boundaries(graph)
    for i in range(len(points) - 1):
        start, end = points[i], points[i + 1]
        if start >= end:
            continue
        r, w = compute_pool_demand(graph, tensors, start)
        reps = plan.replicas if plan.replicas > 1 else 1
        # reads + replicas*writes <= replicas*banks*ports  (see bank_service_ok);
        # a READ_ONLY mirror additionally refuses writes outright.
        bad = (w > 0 and not plan.accepts_writes) or \
              (r + reps * w) > reps * plan.banks * plan.ports_per_bank
        if bad:
            violations.update(range(start, end))

    # If a banked pool has a nonzero access rate but no concrete address pattern,
    # the bank distribution cannot be proven. Reject those cycles rather than
    # assuming an ideal mapping. B=1 is fully covered by aggregate capacity.
    if plan.banks > 1:
        for t_name in tensors:
            tensor = graph.get_tensor(t_name)
            if tensor.producer is not None and tensor.producer in graph.schedule:
                entry = graph.get_schedule_entry(tensor.producer)
                cfg = graph.get_operation(tensor.producer).configs[entry.config_index]
                if t_name not in cfg.write_access:
                    rm = cfg.write_rate_for(t_name)
                    for s, e, rate in rm.intervals(cfg.latency):
                        if rate > 0:
                            violations.update(range(entry.start + s, entry.start + e))
            for consumer in tensor.consumers:
                if consumer not in graph.schedule:
                    continue
                entry = graph.get_schedule_entry(consumer)
                cfg = graph.get_operation(consumer).configs[entry.config_index]
                if t_name not in cfg.read_access:
                    rm = cfg.read_rate_for(t_name)
                    for s, e, rate in rm.intervals(cfg.latency):
                        if rate > 0:
                            violations.update(range(entry.start + s, entry.start + e))

    requests, bad_bounds = _collect_actual_requests(graph, tensors, alias_offsets)
    violations.update(bad_bounds)

    bank_depths = plan.bank_depths() if getattr(plan, "physical_depth", 0) else []
    for cycle, reqs in requests.items():
        # A READ_ONLY mirror has no write-coherence mechanism at all.
        if not plan.accepts_writes and any(k == "W" for k, _, _ in reqs):
            violations.add(cycle)

        # Same-address hazards.
        by_addr: dict[int, list[str]] = defaultdict(list)
        for kind, _tensor, addr in reqs:
            by_addr[addr].append(kind)
        for kinds in by_addr.values():
            if kinds.count("W") > 1 or ("W" in kinds and "R" in kinds):
                violations.add(cycle)

        # Physical pool/bank bounds and per-bank service demand.
        bank_reads: Counter[int] = Counter()
        bank_writes: Counter[int] = Counter()
        from barrierflow.models.memory_library import bank_index, local_bank_address
        for kind, _tensor, addr in reqs:
            if addr < 0:
                violations.add(cycle)
                continue
            if getattr(plan, "physical_depth", 0) and addr >= plan.physical_depth:
                violations.add(cycle)
                continue
            bank = bank_index(plan, addr)
            local = local_bank_address(plan, addr)
            if bank_depths and local >= bank_depths[bank]:
                violations.add(cycle)
            (bank_writes if kind == "W" else bank_reads)[bank] += 1

        for bank in set(bank_reads) | set(bank_writes):
            if not plan.bank_service_ok(bank_reads[bank], bank_writes[bank]):
                violations.add(cycle)
                break

    return sorted(violations)


def build_pressure_graph(
    graph: BarrierFlowGraph,
    pool_assignment: MemoryPoolAssignment,
    pool_capacities: dict[str, int] | None = None,
    cycles: list[int] | None = None,
    subset: list[str] | None = None,
) -> nx.Graph:
    """Build the port-pressure graph G_P (§8.4).

    An edge (t_i, t_j) carries weight

        omega = max_tau [ d_i(tau) + d_j(tau) - kappa(pool) ]

    i.e. the worst-case number of accesses by which the pair overruns the
    service capacity of the pool they share.  omega > 0 is exactly the
    condition under which the two tensors cannot cohabit a physical port set.

    ``cycles`` restricts evaluation to a sample of interesting cycles (the
    planner passes the violating ones); ``subset`` restricts it to one pool's
    tensors.  Both keep the O(T^2 * |cycles|) construction affordable inside
    the planner loop.
    """
    gp = nx.Graph()
    tensors = list(graph.tensors.keys()) if subset is None else list(subset)
    gp.add_nodes_from(tensors)
    points = _get_phase_boundaries(graph) if cycles is None else list(cycles)
    pool_capacities = pool_capacities or {}

    for i, ti in enumerate(tensors):
        for tj in tensors[i + 1:]:
            pid = pool_assignment.mapping.get(ti)
            if pid is None or pid != pool_assignment.mapping.get(tj):
                continue
            capacity = pool_capacities.get(pid, 2)
            max_omega = 0.0
            for cycle in points:
                di = compute_read_demand(graph, ti, cycle) + compute_write_demand(graph, ti, cycle)
                dj = compute_read_demand(graph, tj, cycle) + compute_write_demand(graph, tj, cycle)
                max_omega = max(max_omega, max(0.0, di + dj - capacity))
            if max_omega > 0:
                gp.add_edge(ti, tj, weight=max_omega)
    return gp

def check_config_pool_legality(
    graph: BarrierFlowGraph,
    op_name: str,
    config_index: int,
    pool_id: str,
    tensors: list[str],
    plan,
    alias_offsets: dict[str, int],
) -> bool:
    """Return True iff one op/config can access this pool legally in isolation."""
    plan_key = (
        getattr(plan, "memory_class", None), getattr(plan, "banks", None),
        getattr(plan, "replicas", None), getattr(plan, "physical_depth", None),
        getattr(plan, "bank_function", None),
    )
    cache = _graph_cache(graph, "config_legality")
    key = (op_name, config_index, pool_id, tuple(tensors), plan_key,
           tuple(sorted((t, alias_offsets.get(t, 0), graph.get_tensor(t).depth) for t in tensors)))
    if key in cache:
        return cache[key]

    def done(value: bool) -> bool:
        cache[key] = value
        return value

    op = graph.get_operation(op_name)
    cfg = op.configs[config_index]
    bank_depths = plan.bank_depths() if getattr(plan, "physical_depth", 0) else []

    # Only inspect cycles with an actual external-memory access. GEMM compute
    # phases can be tens of thousands of cycles long while their cached operands
    # generate no pool traffic; scanning those zero-rate cycles made portable
    # config selection unnecessarily expensive.
    relevant_cycles: set[int] = set()
    for t_name in tensors:
        for rm in (cfg.read_rate_for(t_name), cfg.write_rate_for(t_name)):
            for start, end, rate in rm.intervals(cfg.latency):
                if rate > 0:
                    relevant_cycles.update(range(start, end))

    for rel in sorted(relevant_cycles):
        reqs: list[tuple[str, int]] = []
        for t_name in tensors:
            t = graph.get_tensor(t_name)
            base = alias_offsets.get(t_name, 0)
            rpat = cfg.read_access.get(t_name)
            rrate = cfg.read_rate_for(t_name).at(rel)
            if rrate > 0 and rpat is None and plan.banks > 1:
                return done(False)
            if rpat is not None and rrate > 0:
                for logical in rpat.addresses_at(rel, cfg.lanes):
                    if not (0 <= logical < t.depth):
                        return done(False)
                    reqs.append(("R", base + logical))
            wpat = cfg.write_access.get(t_name)
            wrate = cfg.write_rate_for(t_name).at(rel)
            if wrate > 0 and wpat is None and plan.banks > 1:
                return done(False)
            if wpat is not None and wrate > 0:
                for logical in wpat.addresses_at(rel, cfg.lanes):
                    if not (0 <= logical < t.depth):
                        return done(False)
                    reqs.append(("W", base + logical))
        if not reqs:
            continue
        if not plan.accepts_writes and any(k == "W" for k, _ in reqs):
            return done(False)
        by_addr: dict[int, list[str]] = defaultdict(list)
        bank_reads: Counter[int] = Counter()
        bank_writes: Counter[int] = Counter()
        for kind, addr in reqs:
            if getattr(plan, "physical_depth", 0) and not (0 <= addr < plan.physical_depth):
                return done(False)
            from barrierflow.models.memory_library import bank_index, local_bank_address
            bank = bank_index(plan, addr)
            local = local_bank_address(plan, addr)
            if bank_depths and local >= bank_depths[bank]:
                return done(False)
            (bank_writes if kind == "W" else bank_reads)[bank] += 1
            by_addr[addr].append(kind)
        if any(kinds.count("W") > 1 or ("W" in kinds and "R" in kinds) for kinds in by_addr.values()):
            return done(False)
        for bank in set(bank_reads) | set(bank_writes):
            if not plan.bank_service_ok(bank_reads[bank], bank_writes[bank]):
                return done(False)
    return done(True)
