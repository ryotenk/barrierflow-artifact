"""Choosing the request-routing network for a pool (§24.5).

Synthesis round v0 showed the routing network, not the RAM, dominates a pool's
fabric cost: 21,552 LUTs for a 16-bank pool serving 16 requests, against zero
for the block RAMs themselves.  The general crossbar is O(banks x nreq) muxes
because it must handle an arbitrary permutation of requests onto banks.

Most accesses are not arbitrary.  What makes a cheap network possible is not
that addresses are consecutive, but that the *bank offsets between lanes are
fixed at compile time* -- only the common base moves at runtime.  An access at
a constant stride ``S`` has exactly that property: lane ``k`` lands in bank
``(S_0 + k*d) mod B`` with ``d = S mod B`` fixed, so the network is a constant
permutation (wiring) in front of one barrel rotation, O(log B) stages instead
of an O(B) mux tree.  Unit stride is the ``d = 1`` case, where the permutation
is the identity.

The permutation only exists when ``d`` is invertible mod ``B``; for power-of-two
``B`` that means an odd stride.  An even stride collapses the access onto
``B/gcd(S,B)`` distinct banks and no network can separate it -- that is a
banking problem, not a routing one.

Requests are grouped by *source* -- one operation's lane vector on one tensor --
because that is the unit the hardware wires as a run.  Two sources may share a
run window only if they are never active in the same cycle, which makes the
assignment a two-colouring of the co-activity graph.

The compiler is the only party that can tell the difference, because it holds
the access patterns.  This module makes that call; the RTL then *asserts* it
rather than trusting it (``pattern_violation``), which is the §24.3 rule.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from math import gcd
from dataclasses import dataclass
from typing import TYPE_CHECKING

from barrierflow.analysis.port_pressure import _collect_actual_requests

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph

ROUTE_CROSSBAR = "crossbar"
ROUTE_ROTATE = "rotate"
ROUTE_STRIDE = "stride"

# A rotation network is instantiated per bank port, so a pool serving two
# independent runs -- one per port -- costs the same fabric as one serving a
# single run. Two is therefore free; beyond two there are no ports left and the
# general crossbar is the only option.
MAX_RUNS = 2

# Bound on the search over per-component orientations when two-colouring the
# co-activity graph. Real pools have a handful of sources; anything past this
# is not worth proving and falls back to the crossbar.
_MAX_COMPONENTS = 12


@dataclass(frozen=True)
class RoutingPlan:
    """How a pool's requests reach its banks."""

    mode: str                    # crossbar | rotate | stride
    runs: int = 1                # run windows in use (1 or 2)
    # Address stride wired into each run window, already reduced mod banks --
    # that residue is the whole of what the permutation depends on, and it is
    # what bf_banked_mem computes from its STRIDE parameter.
    strides: tuple[int, ...] = (1, 1)
    # Request slots the hardware must provide. Run window g occupies slots
    # [g*banks, g*banks + len), so a pool with a second window needs slots past
    # ``banks`` even when its peak concurrent demand is lower -- the windows sit
    # at fixed offsets, and a slot the RTL does not have is a request it
    # silently drops rather than flags.
    slots: int = 1
    # Deal reads to replicas by source rather than by bank-hit rank. Only
    # meaningful with replicas, and it is what lets a pool read by more sources
    # than one memory has run windows still route structurally: each replica is
    # wired to its own window pair and sees whole lane vectors. See
    # ``bf_pool.sv``'s DEAL_STATIC.
    deal_static: bool = False
    # Replicas the plan was proved for. A static-dealt plan is only valid at
    # this count, because the slot-to-replica wiring is part of the proof.
    replicas: int = 1
    # source -> run window index, as *this* plan assigned it. Anything that
    # needs to know which slots a source occupies must read it from here rather
    # than recompute it: the two would be free to disagree, and a disagreement
    # shows up as a pattern violation in hardware that looks like a real defect.
    # Window w occupies slots [w*banks, (w+1)*banks); under static dealing
    # w // 2 is the replica and w % 2 the port. Empty for the crossbar, which
    # has no windows.
    windows: tuple[tuple[tuple, int], ...] = ()

    @property
    def is_structured(self) -> bool:
        return self.mode != ROUTE_CROSSBAR


CROSSBAR_PLAN = RoutingPlan(ROUTE_CROSSBAR, 1, (1, 1))


def _peak_requests(graph: "BarrierFlowGraph", tensors: list[str],
                   alias_offsets: dict[str, int]) -> int:
    """Most physical requests this pool sees in any one cycle."""
    grouped, _ok = _grouped_requests(graph, tensors, alias_offsets)
    return max((sum(len(a) for a in srcs.values()) for srcs in grouped.values()),
               default=0)


def _bank_of(addr: int, banks: int, bank_function: str) -> int:
    """Mirror of memory_library.bank_index without needing a MemoryPlan."""
    if banks <= 1:
        return 0
    mask = banks - 1
    if bank_function == "xor_fold":
        logb = banks.bit_length() - 1
        return ((addr & mask) ^ ((addr >> logb) & mask)) & mask
    return addr & mask


def _grouped_requests(
    graph: "BarrierFlowGraph",
    tensors: list[str],
    alias_offsets: dict[str, int],
) -> tuple[dict[int, dict[tuple[str, str, str], list[int]]], bool]:
    """``cycle -> {(op, tensor, kind): [physical addresses in lane order]}``.

    Lane order is preserved because it is what the hardware wires: slot *k* of a
    run window is fed by lane *k* of that access, and the whole cheap-routing
    argument is about the offsets between those lanes.
    """
    out: dict[int, dict[tuple[str, str, str], list[int]]] = defaultdict(dict)
    ok = True
    for t_name in tensors:
        tensor = graph.get_tensor(t_name)
        base = alias_offsets.get(t_name, 0)

        endpoints = []
        if tensor.producer:
            endpoints.append((tensor.producer, "W"))
        endpoints.extend((c, "R") for c in tensor.consumers)

        for op_name, kind in endpoints:
            if op_name not in graph.schedule:
                continue
            entry = graph.get_schedule_entry(op_name)
            cfg = graph.get_operation(op_name).configs[entry.config_index]
            patterns = cfg.write_access if kind == "W" else cfg.read_access
            pat = patterns.get(t_name)
            if pat is None:
                # No concrete pattern: the offsets cannot be proven constant.
                rate = (cfg.write_rate_for(t_name) if kind == "W"
                        else cfg.read_rate_for(t_name))
                for _s, _e, r in rate.intervals(cfg.latency):
                    if r > 0:
                        ok = False
                        break
                continue
            rate = (cfg.write_rate_for(t_name) if kind == "W"
                    else cfg.read_rate_for(t_name))
            for s, e, r in rate.intervals(cfg.latency):
                if r <= 0:
                    continue
                for rel in range(s, e):
                    addrs = pat.addresses_at(rel, cfg.lanes)
                    if any(not (0 <= a < tensor.depth) for a in addrs):
                        ok = False
                        continue
                    # A broadcast reads one address through many lanes; it is
                    # one physical request, and dict.fromkeys keeps lane order.
                    uniq = list(dict.fromkeys(base + a for a in addrs))
                    out[entry.start + rel][(op_name, t_name, kind)] = uniq
    return out, ok


def _source_stride(vectors: list[list[int]]) -> int | None | bool:
    """The one address stride this source uses, ``None`` if it is a singleton.

    Returns ``False`` when the source has no single constant stride, which
    disqualifies it from structured routing.
    """
    stride: int | None = None
    for addrs in vectors:
        if len(addrs) <= 1:
            continue
        deltas = {b - a for a, b in zip(addrs, addrs[1:])}
        if len(deltas) != 1:
            return False
        d = deltas.pop()
        if d == 0:
            return False
        if stride is None:
            stride = d
        elif stride != d:
            return False
    return stride


def _banks_form_progression(addrs: list[int], stride: int, banks: int,
                            bank_function: str) -> bool:
    """Do these addresses land in banks the router can reach without a search?

    The router places lane *k* in bank ``(bank(a_0) + k*d) mod B``.  For
    cyclic_mod that is arithmetic; xor_fold folds quotient bits back into the
    index and generally breaks it, so the property is *checked* rather than
    assumed -- the same condition the RTL's ``pattern_violation`` enforces.
    """
    d = stride % banks
    first = _bank_of(addrs[0], banks, bank_function)
    seen = set()
    for k, a in enumerate(addrs):
        b = _bank_of(a, banks, bank_function)
        if b != (first + k * d) % banks or b in seen:
            return False
        seen.add(b)
    return True


def _two_colour(sources: list[tuple], conflicts: set[frozenset],
                strides: dict[tuple, int | None]) -> tuple[int, ...] | None:
    """Assign each source a run window, or ``None`` if no assignment works.

    Sources that are ever co-active must land in different windows, so this is
    a bipartiteness test.  A component's two sides can be swapped freely, and
    each window carries a single wired stride, so the orientations are searched
    to find one whose windows are stride-homogeneous.
    """
    index = {s: i for i, s in enumerate(sources)}
    adj: list[list[int]] = [[] for _ in sources]
    for pair in conflicts:
        a, b = tuple(pair)
        adj[index[a]].append(index[b])
        adj[index[b]].append(index[a])

    side = [-1] * len(sources)
    components: list[list[int]] = []
    for start in range(len(sources)):
        if side[start] != -1:
            continue
        side[start] = 0
        stack, comp = [start], [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if side[v] == -1:
                    side[v] = 1 - side[u]
                    comp.append(v)
                    stack.append(v)
                elif side[v] == side[u]:
                    return None          # odd cycle: not two-colourable
        components.append(comp)

    if len(components) > _MAX_COMPONENTS:
        return None

    for flips in itertools.product((0, 1), repeat=len(components)):
        window = [0] * len(sources)
        for comp, flip in zip(components, flips):
            for u in comp:
                window[u] = side[u] ^ flip
        wired: list[int | None] = [None, None]
        ok = True
        for u, s in enumerate(sources):
            st = strides[s]
            if st is None:               # singleton: fits any wired stride
                continue
            w = window[u]
            if wired[w] is None:
                wired[w] = st
            elif wired[w] != st:
                ok = False
                break
        if ok:
            return tuple(window)
    return None


def _deal_by_source(
    sources: list[tuple],
    cycles: list[list[tuple]],
    strides: dict[tuple, int | None],
    replicas: int,
) -> tuple[dict[tuple, int], list[int]] | None:
    """Assign each source a global run window, or ``None`` if impossible.

    With *R* replicas there are ``2R`` windows -- two per replica -- so a pool
    read by more sources than the two a single memory offers can still be
    routed structurally, provided they spread across mirrors. Window *w*
    belongs to replica ``w // 2``, and its wired stride is ``wired[w % 2]``,
    because every replica is the same module instantiated *R* times and its two
    ports carry STRIDE0 and STRIDE1.

    So a source's stride restricts *which* windows it may occupy -- and when
    both ports end up carrying the same stride, that restriction vanishes and
    any of the ``2R`` will do. Co-active sources must then land in different
    windows, which is a list-colouring: greedy, most-constrained first, giving
    up rather than searching. A pool that defeats greedy falls back to the
    crossbar, which is correct for any pattern.
    """
    if replicas < 2:
        return None

    fixed = sorted({d for d in strides.values() if d is not None})
    if len(fixed) > MAX_RUNS:
        return None
    # Both ports carry the same stride when there is only one; that is what
    # makes every window available to every source in the common case.
    wired = (list(fixed) * MAX_RUNS)[:MAX_RUNS] if fixed else [1] * MAX_RUNS

    total = MAX_RUNS * replicas
    allowed: dict[tuple, list[int]] = {}
    for src in sources:
        d = strides[src]
        ws = [w for w in range(total) if d is None or wired[w % MAX_RUNS] == d]
        if not ws:
            return None
        allowed[src] = ws

    conflict: dict[tuple, set[tuple]] = {s: set() for s in sources}
    for live in cycles:
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                conflict[a].add(b)
                conflict[b].add(a)

    window: dict[tuple, int] = {}
    # Most-constrained first: fewest legal windows, then most conflicting.
    for src in sorted(sources, key=lambda s: (len(allowed[s]), -len(conflict[s]), s)):
        taken = {window[o] for o in conflict[src] if o in window}
        pick = next((w for w in allowed[src] if w not in taken), None)
        if pick is None:
            return None
        window[src] = pick

    return window, wired


def routing_plan(
    graph: "BarrierFlowGraph",
    tensors: list[str],
    banks: int,
    alias_offsets: dict[str, int],
    bank_function: str = "cyclic_mod",
    replicas: int = 1,
) -> RoutingPlan:
    """The cheapest network that provably serves this pool's traffic.

    Conservative by construction: anything the compiler cannot prove -- a
    scattered pattern, a run longer than the bank count, a stride that shares a
    factor with the bank count, more co-active sources than run windows, an
    out-of-bounds address -- falls back to the crossbar, which is correct for
    any pattern.
    """
    banks = max(1, int(banks))
    if banks <= 1:
        # One bank: nothing to distribute, but the structured router's slot
        # layout still caps at 2*banks = 2 requests, because run window g
        # occupies slots [g*banks, (g+1)*banks). A pool with more concurrent
        # requests than that -- which happens when replication, not banking,
        # supplies the bandwidth -- must use the general path, where the rank
        # handles any slot count. With one bank that path is a two-way select
        # and the cost model prices it as such, so this is free.
        peak = _peak_requests(graph, tensors, alias_offsets)
        if peak > 2:
            return RoutingPlan(ROUTE_CROSSBAR, 1, (1, 1), max(1, peak),
                               replicas=int(replicas))
        # Still assign windows. With one bank a window is a single slot, so
        # source order decides which of the two ports serves it -- and anything
        # replaying this pool's traffic needs that mapping as much as a
        # sixteen-bank pool does. Omitting it here silently dropped every
        # request of linear attention's `inv` pool.
        one_grouped, _ok1 = _grouped_requests(graph, tensors, alias_offsets)
        one_sources = sorted({s for srcs in one_grouped.values() for s in srcs})
        return RoutingPlan(ROUTE_ROTATE, 1, (1, 1), max(1, peak),
                           replicas=int(replicas),
                           windows=tuple((s, i) for i, s in enumerate(one_sources)
                                         if i < MAX_RUNS))

    grouped, ok = _grouped_requests(graph, tensors, alias_offsets)
    if not ok:
        return CROSSBAR_PLAN

    vectors: dict[tuple, list[list[int]]] = defaultdict(list)
    conflicts: set[frozenset] = set()
    cycles: list[list[tuple]] = []
    # With replicas there are 2*REPLICAS run windows rather than 2, so a pool
    # can carry more co-active sources than one memory has ports -- provided
    # they can be dealt across mirrors by source. That is decided below; here
    # the cap is only on what could possibly fit.
    max_live = MAX_RUNS * max(1, int(replicas))
    for _cycle, srcs in grouped.items():
        live = [s for s, a in srcs.items() if a]
        if len(live) > max_live:
            return CROSSBAR_PLAN
        for s in live:
            if len(srcs[s]) > banks:
                return CROSSBAR_PLAN     # a run cannot outgrow the bank count
            vectors[s].append(srcs[s])
        # Every pair live in the same cycle conflicts. This used to be written
        # as `if len(live) == 2`, which was equivalent only because more than
        # MAX_RUNS live sources returned the crossbar above; once replicas
        # raised that cap, a cycle with four sources recorded *no* conflicts at
        # all and _two_colour would happily colour a clique. Preflight caught
        # the resulting plan -- nreq past the slots the router has -- but the
        # analysis must not produce it in the first place.
        for a, b in itertools.combinations(sorted(live), 2):
            conflicts.add(frozenset((a, b)))
        if len(live) > 1:
            cycles.append(sorted(live))

    if not vectors:
        return RoutingPlan(ROUTE_ROTATE, 1, (1, 1))

    strides: dict[tuple, int | None] = {}
    for s, vecs in vectors.items():
        st = _source_stride(vecs)
        if st is False:
            return CROSSBAR_PLAN
        if st is not None:
            # An even stride cannot be inverted mod a power-of-two bank count,
            # so no permutation network reaches every bank.  Only the residue
            # matters, so it is what gets carried forward.
            d = st % banks
            if gcd(d, banks) != 1:
                return CROSSBAR_PLAN
            if not all(_banks_form_progression(v, st, banks, bank_function)
                       for v in vecs if len(v) > 1):
                return CROSSBAR_PLAN
            st = d
        strides[s] = st

    sources = sorted(vectors)
    window = _two_colour(sources, conflicts, strides)
    if window is None:
        # More co-active sources than one memory has run windows, or a
        # conflict graph that will not two-colour. With mirrors there is a
        # second way through: deal by source, one window pair per replica.
        dealt = _deal_by_source(sources, cycles, strides, int(replicas))
        if dealt is None:
            return CROSSBAR_PLAN
        _assign, wired = dealt
        mode = ROUTE_ROTATE if wired == [1, 1] else ROUTE_STRIDE
        # The RTL wires replica r to slots [r*2*banks, (r+1)*2*banks), so the
        # pool must provide the whole rectangle -- a slot the hardware does not
        # have is a request it drops rather than flags.
        return RoutingPlan(mode, MAX_RUNS, (wired[0], wired[1]),
                           MAX_RUNS * banks * int(replicas),
                           deal_static=True, replicas=int(replicas),
                           windows=tuple(sorted(_assign.items(), key=lambda kv: kv[1])))

    wired = [1, 1]
    used = set()
    span = [0, 0]
    for u, s in enumerate(sources):
        used.add(window[u])
        span[window[u]] = max(span[window[u]], max(len(v) for v in vectors[s]))
        if strides[s] is not None:
            wired[window[u]] = strides[s]
    runs = 2 if len(used) > 1 else 1
    slots = (banks + span[1]) if runs > 1 else span[0]
    # Unit stride in both windows is the plain rotation; it costs the same but
    # is worth naming, because it is the case that needs no permutation at all.
    mode = ROUTE_ROTATE if wired == [1, 1] else ROUTE_STRIDE
    return RoutingPlan(mode, runs, (wired[0], wired[1]), max(1, slots),
                       replicas=int(replicas),
                       windows=tuple((s, int(window[u])) for u, s in enumerate(sources)))


def crossbar_blame(
    graph: "BarrierFlowGraph",
    tensors: list[str],
    banks: int,
    alias_offsets: dict[str, int],
    bank_function: str = "cyclic_mod",
) -> list[tuple[str, int]]:
    """Which tensors are responsible for this pool needing a crossbar.

    A pool has two run windows.  A third source touching it in the same cycle
    forces the general network for the *whole* pool -- and v2 synthesis put
    that at roughly five times the fabric of the structured one, so the third
    source is often paying for itself several times over in muxes it does not
    need.  Moving it into a pool of its own is then cheaper than the tile it
    saves by staying, which is a trade the legality loop never gets to see
    because the pool is already legal.

    Returns ``(tensor, cycles)`` worst first, counting only the cycles where
    dropping that tensor would bring the source count back within the windows.
    """
    banks = max(1, int(banks))
    if banks <= 1:
        return []
    grouped, _ok = _grouped_requests(graph, tensors, alias_offsets)
    blame: dict[str, int] = defaultdict(int)
    for _cycle, srcs in grouped.items():
        live = [s for s, a in srcs.items() if a]
        if len(live) <= MAX_RUNS:
            continue
        by_tensor: dict[str, int] = defaultdict(int)
        for _op, t_name, _kind in live:
            by_tensor[t_name] += 1
        for t_name, n in by_tensor.items():
            if len(live) - n <= MAX_RUNS:
                blame[t_name] += 1
    return sorted(blame.items(), key=lambda kv: (-kv[1], kv[0]))


# --------------------------------------------------------------------------
# Compatibility surface for callers that only need the earlier answers.
# --------------------------------------------------------------------------
def pool_run_count(
    graph: "BarrierFlowGraph",
    tensors: list[str],
    banks: int,
    alias_offsets: dict[str, int],
    bank_function: str = "cyclic_mod",
) -> int | None:
    """Run windows this pool needs, or None when it needs the crossbar."""
    plan = routing_plan(graph, tensors, banks, alias_offsets, bank_function)
    return None if plan.mode == ROUTE_CROSSBAR else plan.runs


def pool_routing_mode(
    graph: "BarrierFlowGraph",
    tensors: list[str],
    banks: int,
    alias_offsets: dict[str, int],
    bank_function: str = "cyclic_mod",
) -> str:
    return routing_plan(graph, tensors, banks, alias_offsets, bank_function).mode
