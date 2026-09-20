from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from barrierflow.solver.alias_allocator import AliasAllocation, allocate_aliases
from barrierflow.models.memory_library import (
    MemoryPlan, ReplicationPolicy, make_bram_plan, tile_cost, interconnect_lut_cost,
)
from barrierflow.analysis.port_pressure import (
    check_pool_realizability, compute_peak_demand, compute_peak_concurrent_demand,
)
from barrierflow.analysis.routing import (ROUTE_CROSSBAR, RoutingPlan,
                                          crossbar_blame, routing_plan)

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph
    from barrierflow.models.resource_model import FPGATarget


@dataclass
class ConflictCertificate:
    tensor: str
    min_replicas: int
    min_tile_cost: int
    remaining_budget: int
    reason: str


@dataclass
class MemoryPlanResult:
    pool_assignments: dict[str, str]
    pool_plans: dict[str, MemoryPlan]
    tensor_plans: dict[str, MemoryPlan]
    alias_allocations: list[AliasAllocation]
    total_bram: int
    total_lutram: int
    is_feasible: bool
    certificates: list[ConflictCertificate]


def get_alias_offsets(aliases: list[AliasAllocation]) -> dict[str, int]:
    return {a.tensor_name: a.base_address for a in aliases}


def _hotspot_tensors(graph: "BarrierFlowGraph", pid: str, tensors: list[str], plan,
                     violations: list[int], limit: int = 3) -> list[str]:
    """Rank split candidates by weighted degree in the port-pressure graph G_P.

    G_P (§8.4) puts an edge between two tensors sharing a pool with weight

        omega = max_tau [ d_i(tau) + d_j(tau) - kappa(pool) ],

    the number of accesses by which that pair overruns the pool's service
    capacity.  A tensor's weighted degree is therefore exactly how much
    contention evicting it from the pool would relieve -- which is the question
    "which tensor should we split out?" is asking.  Ranking by G_P rather than
    by raw traffic is what makes the least-transformation choice (§16) a
    property of the pressure graph instead of an ad-hoc heuristic.

    G_P is evaluated only at a sample of violating cycles so the O(T^2 |C|)
    construction stays affordable inside the planner loop.  When no pair
    exceeds capacity (the conflict is a bank collision rather than an aggregate
    overrun) omega is zero everywhere and the ranking falls back to traffic.
    """
    from barrierflow.analysis.port_pressure import (
        build_pressure_graph, MemoryPoolAssignment,
        compute_read_demand, compute_write_demand,
    )
    if not violations:
        return list(tensors)[:limit]
    # Earliest, latest, and a few evenly spaced violation cycles.
    idxs = {0, len(violations) - 1}
    for q in (1, 2, 3):
        idxs.add((len(violations) - 1) * q // 4)
    sample = [violations[i] for i in sorted(idxs)]

    capacity = plan.read_capacity if plan.replicas > 1 else plan.banks * plan.ports_per_bank
    gp = build_pressure_graph(
        graph,
        MemoryPoolAssignment({t: pid for t in tensors}),
        pool_capacities={pid: capacity},
        cycles=sample,
        subset=list(tensors),
    )

    scored = []
    for t in tensors:
        omega = sum(d.get("weight", 0.0) for _, _, d in gp.edges(t, data=True))
        traffic = sum(compute_read_demand(graph, t, c) + compute_write_demand(graph, t, c) for c in sample)
        scored.append((omega, traffic, graph.get_tensor(t).depth, t))
    scored.sort(reverse=True)
    hot = [t for omega, traffic, _d, t in scored if omega > 0 or traffic > 0][:limit]
    return hot or [t for *_rest, t in scored[:limit]]


def _pool_layout(graph: "BarrierFlowGraph", pid: str, tensors: list[str], banks: int, replicas: int,
                 bank_function: str = "cyclic_mod",
                 replication_policy: "ReplicationPolicy | None" = None):
    # Logical capacity only needs to be large enough for an unaliased placement;
    # device capacity is checked after geometry-aware BRAM costing.
    logical_capacity = max(1, sum(graph.get_tensor(t).depth for t in tensors))
    aliases = allocate_aliases(graph, tensors, logical_capacity, pool_id=pid)
    depth = max((a.base_address + a.size_words for a in aliases), default=0)
    width = max((graph.get_tensor(t).word_width for t in tensors), default=1)
    # The routing network is sized by the peak simultaneous demand the pool must
    # serve, so the LUT cost has to be computed from it. Synthesis showed this
    # term dominates fabric usage; it is not a rounding correction.
    peak_r, peak_w = compute_peak_demand(graph, tensors) if tensors else (0.0, 0.0)
    # The router is sized by the worst *single* cycle, not by the sum of the
    # separate read and write peaks, which may never coincide.
    peak_c = compute_peak_concurrent_demand(graph, tensors) if tensors else 0.0
    # Which routing network this pool needs is an access-pattern question, and
    # it changes the fabric cost by roughly 9x, so it is decided here and
    # carried in the plan rather than assumed by the backend.
    offsets_pre = get_alias_offsets(aliases)
    route = (routing_plan(graph, tensors, banks, offsets_pre, bank_function,
                          replicas=replicas)
             if tensors else RoutingPlan("rotate"))
    plan = make_bram_plan(
        word_width=width,
        physical_depth=depth,
        banks=banks,
        replicas=replicas,
        # The router lays its run windows out at fixed slot offsets, so a
        # two-window pool needs request slots past ``banks`` even when its peak
        # concurrent demand is lower. Sizing on demand alone would emit
        # hardware that drops the second run's requests without flagging them.
        nreq=max(1, int(peak_c), route.slots),
        routing=route.mode,
        runs=route.runs,
        strides=(route.strides[0], route.strides[1]),
        deal_static=route.deal_static,
        pool_policy="packed" if len(tensors) > 1 else "split",
        replication_policy=(
            (replication_policy or ReplicationPolicy.READ_ONLY) if replicas > 1 else None
        ),
        bank_function=bank_function,
    )
    offsets = get_alias_offsets(aliases)
    violations = check_pool_realizability(graph, pid, tensors, plan, offsets)
    return plan, aliases, violations


def plan_memory(graph: "BarrierFlowGraph", target: "FPGATarget",
                fixed_schedule: bool = True) -> MemoryPlanResult:
    """Plan physical pools using exact candidate legality checks.

    The underlying search is greedy and therefore order-dependent: a repair that
    is legal in one step can be chosen over a cheaper multi-step path, and the
    search never lowers a bank or replica count it has already raised.  Allowing
    written pools to be mirrored (BROADCAST_ON_WRITE) widens the space enough
    that this bites -- an early whole-pool mirror can cost several times what a
    later split would have.

    Rather than pretend the greedy is optimal, run it as a small portfolio: once
    over the full transformation space and once with write-replication withheld,
    then keep the better plan.  Selection prefers a port-realizable plan, then a
    plan that fits the device, then the cheapest measured against *both*
    budgets.  Both runs use the same exact legality checker, so neither can be
    preferred on optimistic evidence.

    This ranking was once suspected of costing Nystrom a factor of 1.66. It was
    not the cause -- planning the ASAP schedule directly overruns both budgets
    under every portfolio run, whatever the budget guiding it. The cause was in
    ``optimize_with_streaming``: row-pitch padding inherited the winning
    streaming choice, so a design wanting padding and no streaming could not be
    reached. Recorded here because the wrong suspect is worth naming.
    """
    if not graph.schedule:
        raise ValueError("Graph must be scheduled before memory planning")

    candidates = [
        _plan_once(graph, target, allow_write_replication=True),
        _plan_once(graph, target, allow_write_replication=False),
    ]
    local_bram = sum(
        int(op.configs[op.selected_config].local_bram)
        for op in graph.operations.values() if op.selected_config is not None
    )

    def rank(res: MemoryPlanResult):
        # Cost is measured against both budgets. Ranking on BRAM alone is the
        # mistake synthesis round v2 found one level down, and it has the same
        # consequence here: it prefers a plan that saves a tile by spending tens
        # of thousands of LUTs on a crossbar.
        total_lut = sum(int(p.lut) for p in res.pool_plans.values())
        return (
            0 if res.is_feasible else 1,
            0 if res.total_bram + local_bram <= target.bram_max else 1,
            0 if total_lut <= target.lut_max else 1,
            (res.total_bram / max(1, target.bram_max)
             + total_lut / max(1, target.lut_max)),
            len(res.pool_plans),
        )

    return min(candidates, key=rank)


def _plan_once(graph: "BarrierFlowGraph", target: "FPGATarget",
               allow_write_replication: bool = True) -> MemoryPlanResult:
    """One greedy pass over the transformation space (see :func:`plan_memory`)."""

    # Streamed tensors (§14) are FIFOs, not pool residents: they are absent
    # from both G_L and G_P and are costed separately in the resource model.
    pools: dict[str, list[str]] = {
        "pool_0": [t for t in graph.tensors if not graph.is_streamed(t)]
    }
    pool_banks: dict[str, int] = {"pool_0": 1}
    pool_replicas: dict[str, int] = {"pool_0": 1}
    pool_bank_functions: dict[str, str] = {"pool_0": "cyclic_mod"}
    pool_policies: dict[str, "ReplicationPolicy | None"] = {"pool_0": None}
    certificates: list[ConflictCertificate] = []
    next_pool_id = 1

    for _iteration in range(max(8, len(graph.tensors) * 8)):
        snapshots = {}
        violating = []
        for pid, tensors in list(pools.items()):
            plan, aliases, violations = _pool_layout(
                graph, pid, tensors, pool_banks[pid], pool_replicas[pid],
                pool_bank_functions[pid], pool_policies[pid]
            )
            snapshots[pid] = (plan, aliases, violations)
            if violations:
                violating.append(pid)

        if not violating:
            break

        made_progress = False
        for pid in violating:
            tensors = pools[pid]
            cur_plan, _cur_aliases, cur_viol = snapshots[pid]
            cur_score = len(cur_viol)
            candidates = []

            # First explore topology-preserving bandwidth transformations. For
            # read-only pools, banking and replication are evaluated jointly:
            # some stride patterns only improve when both change together.
            peak_r, peak_w = compute_peak_demand(graph, tensors)
            bank_opts = sorted(set([pool_banks[pid], 2, 4, 8, 16]))
            rep_opts = sorted(set([pool_replicas[pid], 1, 2, 4]))
            # A written pool may still be mirrored, but only under a coherence
            # policy that defines what a write to a mirror means (§13.1).
            # READ_ONLY is only admissible when the pool takes no writes.
            def policy_for(r):
                if r <= 1:
                    return None
                return (ReplicationPolicy.READ_ONLY if peak_w == 0
                        else ReplicationPolicy.BROADCAST_ON_WRITE)

            if peak_w > 0 and not allow_write_replication:
                rep_opts = [pool_replicas[pid]]

            def enumerate_topologies(use_bound: bool):
                found = []
                for b in bank_opts:
                    if b < pool_banks[pid]:
                        continue
                    for r in rep_opts:
                        if r < pool_replicas[pid] or r > 4:
                            continue
                        # Theorem (eq 27): serving peak_R reads per cycle needs
                        # at least peak_R ports, so any (B,R) whose aggregate
                        # read capacity falls below the replication bound
                        # provably cannot reach zero violations.  Skipping those
                        # is a sound prune of the exact-legality evaluations,
                        # which dominate planner runtime.
                        if use_bound and r < compute_replication_bound(peak_r, b, 2):
                            continue
                        pol = policy_for(r)
                        for bank_fn in (("cyclic_mod",) if b == 1 else ("cyclic_mod", "xor_fold")):
                            if (b, r, bank_fn, pol) == (pool_banks[pid], pool_replicas[pid],
                                                        pool_bank_functions[pid], pool_policies[pid]):
                                continue
                            plan, aliases, viol = _pool_layout(graph, pid, tensors, b, r, bank_fn, pol)
                            if len(viol) < cur_score:
                                found.append((len(viol), plan.bram - cur_plan.bram, "topology",
                                              (b, r, bank_fn, pol), plan, aliases,
                                              plan.bram, plan.lut))
                return found

            candidates.extend(enumerate_topologies(use_bound=True))
            if not candidates:
                # The bound admits no candidate here; fall back to the full
                # enumeration so a partial-progress repair is still reachable.
                candidates.extend(enumerate_topologies(use_bound=False))

            # Everything this pool does not own: the other pools' current cost
            # plus the local tile storage of the selected op configurations.
            # A repair is only useful if the *whole design* still fits.
            other_bram = sum(s[0].bram for p, s in snapshots.items() if p != pid)
            other_lut = sum(s[0].lut for p, s in snapshots.items() if p != pid)
            for op in graph.operations.values():
                if op.selected_config is not None:
                    cfg_o = op.configs[op.selected_config]
                    other_bram += int(cfg_o.local_bram)
                    other_lut += int(cfg_o.lut) + int(cfg_o.local_lutram)

            def overrun(pool_bram: int, pool_lut: int) -> float:
                """Fraction by which this choice would overrun the device.

                Synthesis showed the request-routing network is the dominant
                fabric cost of a banked or mirrored pool -- 23k LUTs for a
                16-bank pool, 67k mirrored four ways, against a 63.4k device.
                Ranking on BRAM alone therefore picks designs that cannot be
                built, so both budgets are weighed.
                """
                return (max(0, other_bram + pool_bram - target.bram_max) / max(1, target.bram_max)
                        + max(0, other_lut + pool_lut - target.lut_max) / max(1, target.lut_max))

            def fits(pool_bram: int, pool_lut: int) -> bool:
                return overrun(pool_bram, pool_lut) == 0.0

            # A zero-violation repair that does not fit the device is not a
            # repair.  Only skip the split scan when a legal *and affordable*
            # topology candidate already exists; otherwise keep looking for a
            # cheaper transformation (a split is often far cheaper than a
            # mirror, which multiplies the whole banked structure by R).
            if len(tensors) > 1 and not any(c[0] == 0 and fits(c[6], c[7]) for c in candidates):
                for t in _hotspot_tensors(graph, pid, tensors, cur_plan, cur_viol, limit=3):
                    remain = [x for x in tensors if x != t]
                    p1, a1, v1 = _pool_layout(graph, pid, remain, pool_banks[pid], pool_replicas[pid],
                                              pool_bank_functions[pid], pool_policies[pid])
                    t_peak_r, t_peak_w = compute_peak_demand(graph, [t])
                    split_policy = (ReplicationPolicy.READ_ONLY if t_peak_w == 0
                                    else ReplicationPolicy.BROADCAST_ON_WRITE)
                    split_r_opts = (1,) if (t_peak_w > 0 and not allow_write_replication) else (1, 2, 4)
                    for split_b in (1, 2, 4, 8, 16):
                        for split_r in split_r_opts:
                            if split_r < compute_replication_bound(t_peak_r, split_b, 2):
                                continue
                            split_pol = None if split_r <= 1 else split_policy
                            for split_fn in (("cyclic_mod",) if split_b == 1 else ("cyclic_mod", "xor_fold")):
                                tmp_pid = f"candidate_{pid}_{t}_{split_b}_{split_r}_{split_fn}"
                                p2, a2, v2 = _pool_layout(graph, tmp_pid, [t], split_b, split_r, split_fn, split_pol)
                                score = len(v1) + len(v2)
                                delta = (p1.bram + p2.bram) - cur_plan.bram
                                if score < cur_score or (score == cur_score and (len(v1) < cur_score or len(v2) < cur_score)):
                                    candidates.append((score, delta, "split",
                                                       (t, remain, split_b, split_r, split_fn, split_pol),
                                                       (p1, p2), (a1, a2),
                                                       p1.bram + p2.bram, p1.lut + p2.lut))

            if not candidates:
                certificates.append(ConflictCertificate(
                    tensor=tensors[0] if tensors else pid,
                    # Theorem (eq 27) evaluated at the pool's current banking.
                    min_replicas=compute_replication_bound(peak_r, pool_banks[pid], 2),
                    min_tile_cost=cur_plan.bram,
                    remaining_budget=target.bram_max - sum(s[0].bram for s in snapshots.values()),
                    reason=f"No legal memory transformation reduces violations in {pid}",
                ))
                continue

            # Affordability ranks *ahead* of violations removed.  A repair that
            # does not fit the device is not a repair: taking a zero-violation
            # mirror that overruns the budget strands the design, whereas taking
            # a cheaper partial repair lets the next iteration finish the job.
            # Among plans that fit, fewest violations wins; then cost.
            candidates.sort(key=lambda x: (
                overrun(x[6], x[7]),
                x[0],
                x[6] + x[7] / max(1, target.lut_max) * target.bram_max,
                x[1],
            ))
            best = candidates[0]
            kind = best[2]
            if kind == "topology":
                b, r, bank_fn, pol = best[3]
                pool_banks[pid] = int(b)
                pool_replicas[pid] = int(r)
                pool_bank_functions[pid] = bank_fn
                pool_policies[pid] = pol
            else:
                tensor, remain, split_b, split_r, split_fn, split_pol = best[3]
                pools[pid] = remain
                new_pid = f"pool_{next_pool_id}"
                next_pool_id += 1
                pools[new_pid] = [tensor]
                pool_banks[new_pid] = split_b
                pool_replicas[new_pid] = split_r
                pool_bank_functions[new_pid] = split_fn
                pool_policies[new_pid] = split_pol
            made_progress = True

        if not made_progress:
            break

    # ---- routing-driven splitting --------------------------------------
    # The loop above splits a pool only to remove a port violation, so a pool
    # can come out legal but expensive.  Synthesis says the request router, not
    # the RAM, dominates a pool's fabric cost, and the router's price is set by
    # how many *sources* touch the pool in one cycle: two fit the structured
    # network, a third forces the general crossbar for the whole pool at
    # roughly five times the LUTs.  So moving one low-bandwidth source -- a
    # broadcast scalar, usually -- into a pool of its own can pay for its own
    # tile many times over.  That trade is invisible to a legality-driven loop,
    # because nothing is illegal; it is taken here, and only when it is both
    # legal and cheaper measured against the device's own budgets.
    def _device_cost(bram: int, lut: int) -> float:
        return (bram / max(1, target.bram_max) + lut / max(1, target.lut_max))

    for _round in range(max(2, len(graph.tensors))):
        improved = False
        for pid in list(pools):
            tensors = pools[pid]
            if len(tensors) < 2:
                continue
            cur_plan, _ca, cur_viol = _pool_layout(
                graph, pid, tensors, pool_banks[pid], pool_replicas[pid],
                pool_bank_functions[pid], pool_policies[pid])
            if cur_viol or cur_plan.routing != ROUTE_CROSSBAR:
                continue
            offsets_cur = get_alias_offsets(_ca)
            blamed = crossbar_blame(graph, tensors, pool_banks[pid], offsets_cur,
                                    pool_bank_functions[pid])
            best = None
            for t, _cycles in blamed[:2]:
                remain = [x for x in tensors if x != t]
                if not remain:
                    continue
                p1, a1, v1 = _pool_layout(
                    graph, pid, remain, pool_banks[pid], pool_replicas[pid],
                    pool_bank_functions[pid], pool_policies[pid])
                if v1:
                    continue
                t_peak_r, t_peak_w = compute_peak_demand(graph, [t])
                for sb in (1, 2, 4, 8, 16):
                    for sr in ((1,) if (t_peak_w > 0 and not allow_write_replication)
                               else (1, 2, 4)):
                        if sr < compute_replication_bound(t_peak_r, sb, 2):
                            continue
                        spol = (None if sr <= 1 else
                                (ReplicationPolicy.READ_ONLY if t_peak_w == 0
                                 else ReplicationPolicy.BROADCAST_ON_WRITE))
                        for sfn in (("cyclic_mod",) if sb == 1
                                    else ("cyclic_mod", "xor_fold")):
                            tmp = f"candidate_route_{pid}_{t}_{sb}_{sr}_{sfn}"
                            p2, a2, v2 = _pool_layout(graph, tmp, [t], sb, sr, sfn, spol)
                            if v2:
                                continue
                            cost = _device_cost(p1.bram + p2.bram, p1.lut + p2.lut)
                            if cost < _device_cost(cur_plan.bram, cur_plan.lut) and (
                                    best is None or cost < best[0]):
                                best = (cost, t, remain, sb, sr, sfn, spol)
            if best is not None:
                _cost, t, remain, sb, sr, sfn, spol = best
                pools[pid] = remain
                new_pid = f"pool_{next_pool_id}"
                next_pool_id += 1
                pools[new_pid] = [t]
                pool_banks[new_pid] = sb
                pool_replicas[new_pid] = sr
                pool_bank_functions[new_pid] = sfn
                pool_policies[new_pid] = spol
                improved = True
        if not improved:
            break

    # §16, least transformation.  The greedy loop above is monotone in banks
    # and replicas -- it may raise them but never lower them -- so a repair
    # taken early can leave a pool over-provisioned once a later split removes
    # the hotspot that justified it.  Walk every pool back to the cheapest
    # topology that is still port-realizable.  This can only reduce BRAM, and
    # only ever accepts a configuration with zero violations, so it cannot
    # trade legality for cost.
    for pid, tensors in pools.items():
        aliases = allocate_aliases(
            graph, tensors, max(1, sum(graph.get_tensor(t).depth for t in tensors)), pool_id=pid
        )
        depth = max((a.base_address + a.size_words for a in aliases), default=0)
        width = max((graph.get_tensor(t).word_width for t in tensors), default=1)
        offsets_min = get_alias_offsets(aliases)
        peak_r, peak_w = compute_peak_demand(graph, tensors)
        peak_c = compute_peak_concurrent_demand(graph, tensors)

        options = []
        for b in (1, 2, 4, 8, 16):
            for r in (1, 2, 4):
                if r < compute_replication_bound(peak_r, b, 2):
                    continue
                if r == 1:
                    pols = [None]
                elif peak_w == 0:
                    pols = [ReplicationPolicy.READ_ONLY]
                elif allow_write_replication:
                    pols = [ReplicationPolicy.BROADCAST_ON_WRITE]
                else:
                    continue
                for pol in pols:
                    for fn in (("cyclic_mod",) if b == 1 else ("cyclic_mod", "xor_fold")):
                        bram_c = tile_cost(width, depth, b, r, "bram_tdp")
                        # Routing depends on the bank function -- xor_fold folds
                        # quotient bits into the index and usually destroys the
                        # progression a structured router needs -- so it has to
                        # be evaluated inside this loop, not once per topology.
                        route_c = routing_plan(graph, tensors, b, offsets_min, fn,
                                               replicas=r)
                        lut_c = interconnect_lut_cost(
                            b, r, 2, max(1, int(peak_c), route_c.slots),
                            width, depth, routing=route_c.mode,
                            deal_static=route_c.deal_static)
                        options.append((bram_c, lut_c, b, r, fn, pol))
        # Cheapest first, weighing fabric against BRAM in device-relative terms
        # so a topology that saves a tile at the cost of tens of thousands of
        # LUTs is not mistaken for an improvement.
        options.sort(key=lambda o: (o[0] / max(1, target.bram_max)
                                    + o[1] / max(1, target.lut_max), o[3], o[2]))

        for _bram, _lut, b, r, fn, pol in options:
            _p, _a, viol = _pool_layout(graph, pid, tensors, b, r, fn, pol)
            if not viol:
                pool_banks[pid], pool_replicas[pid] = b, r
                pool_bank_functions[pid], pool_policies[pid] = fn, pol
                break

    final_pool_plans: dict[str, MemoryPlan] = {}
    final_tensor_plans: dict[str, MemoryPlan] = {}
    final_assignments: dict[str, str] = {}
    all_aliases: list[AliasAllocation] = []
    total_bram = 0
    legal = True

    for pid, tensors in pools.items():
        plan, aliases, violations = _pool_layout(
            graph, pid, tensors, pool_banks[pid], pool_replicas[pid],
            pool_bank_functions[pid], pool_policies[pid]
        )
        # Theorem (eq 27) is a necessary condition: assert the accepted plan
        # actually satisfies the bound it was searched under.
        if not violations and plan.replicas > 1:
            peak_r, _ = compute_peak_demand(graph, tensors)
            assert plan.replicas >= compute_replication_bound(peak_r, plan.banks, plan.ports_per_bank), (
                f"{pid}: accepted R={plan.replicas} below replication bound for peak_R={peak_r}"
            )
        final_pool_plans[pid] = plan
        all_aliases.extend(aliases)
        total_bram += plan.bram
        if violations:
            legal = False
            certificates.append(ConflictCertificate(
                tensor=tensors[0] if tensors else pid,
                min_replicas=plan.replicas,
                min_tile_cost=plan.bram,
                remaining_budget=target.bram_max - total_bram,
                reason=f"Final physical-memory violation in {pid}: {len(violations)} cycles",
            ))
        for t in tensors:
            final_assignments[t] = pid
            final_tensor_plans[t] = plan

    if total_bram > target.bram_max:
        legal = False
        certificates.append(ConflictCertificate(
            tensor="system", min_replicas=1, min_tile_cost=total_bram,
            remaining_budget=target.bram_max - total_bram,
            reason="External BRAM budget exceeded",
        ))

    # Deduplicate certificates deterministically.
    uniq = {}
    for c in certificates:
        uniq[(c.tensor, c.reason)] = c

    return MemoryPlanResult(
        pool_assignments=final_assignments,
        pool_plans=final_pool_plans,
        tensor_plans=final_tensor_plans,
        alias_allocations=all_aliases,
        total_bram=total_bram,
        total_lutram=0,
        is_feasible=legal,
        certificates=list(uniq.values()),
    )


def plan_memory_for_overlap(graph: "BarrierFlowGraph", target: "FPGATarget", overlap_ops: list[str]) -> MemoryPlanResult:
    return plan_memory(graph, target, fixed_schedule=True)


def compute_replication_bound(peak_read_demand: float, banks: int, ports_per_bank: int = 2) -> int:
    if banks <= 0 or ports_per_bank <= 0:
        return 1
    return max(1, math.ceil(peak_read_demand / (banks * ports_per_bank)))


def compute_split_bound(total_demand: float, ports_per_pool: int = 2) -> int:
    if ports_per_pool <= 0:
        return 1
    return max(1, math.ceil(total_demand / ports_per_pool))
