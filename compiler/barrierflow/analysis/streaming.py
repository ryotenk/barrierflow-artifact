"""Streaming / FIFO conversion legality and sizing (§14).

If a producer and its consumer traverse a tensor in the *same order*, the
materialized array can become a FIFO.  The precedence constraint then relaxes
from the strong form of eq 13,

    s_v  >=  f_u                                   (consumer waits for producer)

to eq 65,

    s_v + F^R_{v,t}  >=  s_u + F^W_{u,t} + L_fifo  (consumer trails producer)

and the intermediate is never materialized at all -- which removes it from both
G_L and G_P.  The preconditions are correspondingly strict: same traversal
order, a single consumer, no re-reads, and enough FIFO depth to absorb the rate
mismatch between the two.

Scope note (§14, "Scope discipline").  Stream-HLS already develops graph
pipelining and shared-buffer-to-FIFO analysis.  Streaming is implemented here as
an *optional orthogonal transformation*, not as a claimed contribution, and it
is off by default so that the port-realizability results are measured on the
materialized-array regime the two-graph analysis is actually about.

Everything below is decided from the exact ``AccessPattern``s, never assumed:
the order check compares the real address sequences, and the depth is the real
maximum backlog.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph

# Cycles between a token being written and being visible at the read side.
FIFO_LATENCY = 1


@dataclass
class StreamCandidate:
    """A convertible edge, with the offset and depth that make it legal."""
    producer: str
    consumer: str
    tensor: str
    offset: int          # s_consumer - s_producer  (eq 65)
    fifo_depth: int      # words the FIFO must hold
    word_width: int

    @property
    def fifo_bits(self) -> int:
        return self.fifo_depth * self.word_width


def _address_sequence(cfg, tensor: str, writing: bool) -> list[int] | None:
    """Flatten an access pattern into the order its addresses are touched."""
    pattern = (cfg.write_access if writing else cfg.read_access).get(tensor)
    if pattern is None:
        return None
    rate = cfg.write_rate_for(tensor) if writing else cfg.read_rate_for(tensor)
    seq: list[int] = []
    for start, end, r in rate.intervals(cfg.latency):
        if r <= 0:
            continue
        for rel in range(start, end):
            seq.extend(pattern.addresses_at(rel, cfg.lanes))
    return seq


def _cumulative(cfg, tensor: str, writing: bool) -> list[tuple[int, int]]:
    """(relative cycle, cumulative count) after each active cycle."""
    pattern = (cfg.write_access if writing else cfg.read_access).get(tensor)
    rate = cfg.write_rate_for(tensor) if writing else cfg.read_rate_for(tensor)
    out: list[tuple[int, int]] = []
    total = 0
    for start, end, r in rate.intervals(cfg.latency):
        if r <= 0:
            continue
        for rel in range(start, end):
            total += len(pattern.addresses_at(rel, cfg.lanes))
            out.append((rel, total))
    return out


def is_stream_compatible(
    graph: "BarrierFlowGraph", producer: str, consumer: str, tensor: str,
    producer_config: int = 0, consumer_config: int = 0,
) -> tuple[bool, str]:
    """Exact legality test for converting edge (producer, consumer, tensor)."""
    t = graph.get_tensor(tensor)
    if t.is_input or t.is_output:
        return False, "primary input/output must be materialized"
    if t.producer != producer:
        return False, f"{producer} does not produce {tensor}"
    if list(t.consumers) != [consumer]:
        return False, f"needs exactly one consumer, has {t.consumers}"

    pcfg = graph.get_operation(producer).configs[producer_config]
    ccfg = graph.get_operation(consumer).configs[consumer_config]
    writes = _address_sequence(pcfg, tensor, writing=True)
    reads = _address_sequence(ccfg, tensor, writing=False)
    if writes is None or reads is None:
        return False, "no concrete access pattern on one side"
    if len(set(writes)) != len(writes):
        return False, "producer writes an address more than once"
    if len(set(reads)) != len(reads):
        return False, "consumer re-reads an address"
    if writes != reads:
        return False, "producer and consumer traversal orders differ"
    return True, "ok"


def stream_plan(
    graph: "BarrierFlowGraph", producer: str, consumer: str, tensor: str,
) -> StreamCandidate | None:
    """Offset and FIFO depth valid for *every* configuration pair, or None.

    The scheduler is free to pick any lane count for either endpoint, and the
    offset and depth both depend on that choice: a 16-lane producer feeding a
    1-lane consumer backs up sixteen times faster than a rate-matched pair.  A
    plan computed for one configuration would therefore be unsound as soon as
    the solver picked another.  So the edge is only convertible if it is legal
    under all pairs, and the offset and depth taken are the worst case over
    them -- conservative, but valid whatever the solver selects.
    """
    prod_op = graph.get_operation(producer)
    cons_op = graph.get_operation(consumer)
    worst_offset = None
    worst_depth = 0
    for pi in range(len(prod_op.configs)):
        for ci in range(len(cons_op.configs)):
            single = _stream_plan_for_configs(graph, producer, consumer, tensor, pi, ci)
            if single is None:
                return None      # illegal under some selection => not convertible
            worst_offset = single.offset if worst_offset is None else max(worst_offset, single.offset)
            worst_depth = max(worst_depth, single.fifo_depth)
    if worst_offset is None:
        return None
    return StreamCandidate(producer, consumer, tensor, worst_offset,
                           max(1, worst_depth), graph.get_tensor(tensor).word_width)


def _stream_plan_for_configs(
    graph: "BarrierFlowGraph", producer: str, consumer: str, tensor: str,
    producer_config: int, consumer_config: int,
) -> StreamCandidate | None:
    """Offset and depth for one specific (producer, consumer) configuration."""
    ok, _ = is_stream_compatible(graph, producer, consumer, tensor,
                                 producer_config, consumer_config)
    if not ok:
        return None

    pcfg = graph.get_operation(producer).configs[producer_config]
    ccfg = graph.get_operation(consumer).configs[consumer_config]
    w = _cumulative(pcfg, tensor, writing=True)
    r = _cumulative(ccfg, tensor, writing=False)
    if not w or not r:
        return None

    # write_cycle[k] = producer-frame cycle at which the k-th token is written.
    write_cycle: list[int] = [0]
    prev = 0
    for rel, cum in w:
        write_cycle.extend([rel] * (cum - prev))
        prev = cum
    total_written = prev

    # The consumer needs its k-th token by its own cycle `rel`.  Mapping into
    # the producer's frame, s_v - s_u = offset must satisfy
    #     rel + offset >= write_cycle[k] + FIFO_LATENCY
    # for every read event, so the offset is the largest such requirement.
    # Solved directly rather than by iterating, so cycles are never confused
    # with token counts.
    offset = w[0][0] + FIFO_LATENCY - r[0][0]
    for rel, cum in r:
        if cum > total_written:
            return None  # consumer reads more tokens than the producer writes
        offset = max(offset, write_cycle[cum] + FIFO_LATENCY - rel)

    # Depth is the largest write-minus-read backlog, both in the producer frame.
    read_cum_at: dict[int, int] = {}
    for rel, cum in r:
        read_cum_at[rel + offset] = cum
    depth = 0
    consumed = 0
    events = sorted(set([c for c, _ in [(x[0], 0) for x in w]] + list(read_cum_at)))
    written = 0
    w_iter = dict(w)
    for cycle in events:
        if cycle in w_iter:
            written = w_iter[cycle]
        if cycle in read_cum_at:
            consumed = read_cum_at[cycle]
        depth = max(depth, written - consumed)

    return StreamCandidate(producer, consumer, tensor, offset,
                           max(1, depth), graph.get_tensor(tensor).word_width)


def stream_candidates(graph: "BarrierFlowGraph") -> list[StreamCandidate]:
    """Every edge in the graph that could legally become a FIFO."""
    out: list[StreamCandidate] = []
    for tensor_name, t in graph.tensors.items():
        if t.producer is None or len(t.consumers) != 1:
            continue
        cand = stream_plan(graph, t.producer, t.consumers[0], tensor_name)
        if cand is not None:
            out.append(cand)
    return out


def fifo_cost(depth: int, word_width: int) -> tuple[int, int]:
    """(BRAM36 tiles, LUTs) for a FIFO of this geometry.

    Small FIFOs go to distributed RAM, which is what a synthesis tool does with
    a shallow one; deep ones are charged as a block RAM at the real geometry.
    """
    from barrierflow.models.memory_library import tile_cost
    bits = depth * word_width
    if bits <= 4096:
        return 0, (bits + 63) // 64
    return tile_cost(word_width, depth, 1, 1, "bram_tdp"), 0


def scheduled_fifo_depth(graph: "BarrierFlowGraph", tensor: str) -> int | None:
    """Depth a streamed tensor's FIFO needs under the *actual* schedule.

    ``stream_plan`` sizes a FIFO assuming the consumer starts at exactly the
    eq-65 minimum offset.  The scheduler is only bound by that as a *lower*
    bound, and a consumer with other predecessors routinely starts later -- at
    which point the producer runs ahead and the real backlog exceeds the
    planned depth.  This recomputes the requirement from the start times and
    configurations that were actually selected.
    """
    plan = getattr(graph, "streamed_tensors", {}).get(tensor)
    if plan is None:
        return None
    if plan.producer not in graph.schedule or plan.consumer not in graph.schedule:
        return None

    pe = graph.get_schedule_entry(plan.producer)
    ce = graph.get_schedule_entry(plan.consumer)
    pcfg = graph.get_operation(plan.producer).configs[pe.config_index]
    ccfg = graph.get_operation(plan.consumer).configs[ce.config_index]

    timeline: dict[int, list[int]] = {}
    for rel, cum in _cumulative(pcfg, tensor, writing=True):
        timeline.setdefault(pe.start + rel, [0, 0])[0] = cum
    for rel, cum in _cumulative(ccfg, tensor, writing=False):
        timeline.setdefault(ce.start + rel, [0, 0])[1] = cum
    if not timeline:
        return None

    written = consumed = depth = 0
    for cycle in sorted(timeline):
        w, r = timeline[cycle]
        if w:
            written = w
        if r:
            consumed = r
        depth = max(depth, written - consumed)
    return max(1, depth)
