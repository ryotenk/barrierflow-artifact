"""Applying streaming / FIFO conversion to a graph (§14).

`analysis/streaming.py` decides what is legal and how deep the FIFO must be;
this module performs the rewrite.

**Streaming pins the endpoint rates.**  The offset of eq 65 and the FIFO depth
both depend on the lane counts at each end -- a 16-lane producer feeding a
1-lane consumer backs up sixteen times faster than a rate-matched pair -- so a
plan computed for one configuration is unsound the moment the solver picks
another.  Rather than take the worst case over all pairs (which is so
conservative that no edge ever converts) or add a cross-operation configuration
constraint to three different schedulers, conversion *commits* the operations in
a streamed component to a single common lane count.  That is what building a
streaming dataflow region means in hardware: producer and consumer run at a
chosen matched rate behind a FIFO sized for it.

The cost is real and is stated plainly: those operations lose their lane
freedom, so streaming trades away part of the joint search space.  This is why
it is opt-in, and why §14 ("Scope discipline") argues it should not be the
primary result.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from barrierflow.analysis.streaming import (
    StreamCandidate, is_stream_compatible, _stream_plan_for_configs,
)

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph


def _raw_candidates(graph: "BarrierFlowGraph") -> list[tuple[str, str, str]]:
    """(producer, consumer, tensor) triples worth examining."""
    out = []
    for tensor_name, t in graph.tensors.items():
        if t.producer is None or len(t.consumers) != 1:
            continue
        out.append((t.producer, t.consumers[0], tensor_name))
    return out


def _lane_index(op, lanes: int) -> int | None:
    for i, cfg in enumerate(op.configs):
        if cfg.lanes == lanes:
            return i
    return None


def apply_streaming(
    graph: "BarrierFlowGraph",
    max_fifo_bits: int = 1 << 16,
    lanes: int | None = None,
) -> list[StreamCandidate]:
    """Convert every eligible edge, pinning the streamed region to one rate.

    Args:
        max_fifo_bits: reject a candidate whose FIFO would be so deep it is
            really the original buffer under another name.
        lanes: force a particular common lane count; otherwise the count that
            converts the most edges is chosen (ties broken toward wider).

    Returns the candidates actually applied.  The graph is left untouched if
    none are.
    """
    triples = _raw_candidates(graph)
    if not triples:
        return []

    involved = {p for p, _, _ in triples} | {c for _, c, _ in triples}
    lane_sets = [{cfg.lanes for cfg in graph.get_operation(n).configs} for n in involved]
    common = set.intersection(*lane_sets) if lane_sets else set()
    if lanes is not None:
        common &= {lanes}
    if not common:
        return []

    best: tuple[int, int, list[StreamCandidate]] | None = None
    for cand_lanes in sorted(common, reverse=True):
        chosen: list[StreamCandidate] = []
        for producer, consumer, tensor in triples:
            pi = _lane_index(graph.get_operation(producer), cand_lanes)
            ci = _lane_index(graph.get_operation(consumer), cand_lanes)
            if pi is None or ci is None:
                continue
            ok, _ = is_stream_compatible(graph, producer, consumer, tensor, pi, ci)
            if not ok:
                continue
            plan = _stream_plan_for_configs(graph, producer, consumer, tensor, pi, ci)
            if plan is None or plan.fifo_bits > max_fifo_bits:
                continue
            # Only worth it if the consumer starts earlier than the
            # materialized rule would allow.
            materialized = (graph.get_operation(producer).configs[pi].latency
                            + graph.get_delay(producer, consumer))
            if plan.offset >= materialized:
                continue
            chosen.append(plan)
        # Most edges converted wins; on a tie take the widest rate, which is
        # the fastest streamed region.  Whether that rate is *affordable* is a
        # global question -- pinning an operation with slack can spend the BRAM
        # the critical path needed -- and is settled by
        # ``optimize_with_streaming``, which prices every rate including "do
        # not stream at all".  This function deliberately answers only the
        # local question.
        if chosen and (best is None or (len(chosen), cand_lanes) > (len(best[2]), best[1])):
            best = (cand_lanes, cand_lanes, chosen)

    if best is None:
        return []

    cand_lanes, _, applied = best
    # Commit the streamed region to the chosen rate, then install the edges.
    pinned = {c.producer for c in applied} | {c.consumer for c in applied}
    for name in pinned:
        op = graph.get_operation(name)
        idx = _lane_index(op, cand_lanes)
        op.configs = [op.configs[idx]]
        op.selected_config = None
    for c in applied:
        graph.set_stream_edge(c.producer, c.consumer, c.offset, tensor=c.tensor, plan=c)
    return applied


def streaming_summary(applied: list[StreamCandidate]) -> str:
    if not applied:
        return "no edges converted to FIFOs"
    lines = [f"{len(applied)} edge(s) converted to FIFOs:"]
    for c in applied:
        lines.append(
            f"  {c.producer} -> {c.consumer} carrying {c.tensor}: "
            f"depth={c.fifo_depth} words x {c.word_width}b "
            f"({c.fifo_bits} bits), start offset {c.offset}"
        )
    return "\n".join(lines)


def resize_fifos(graph: "BarrierFlowGraph") -> dict[str, tuple[int, int]]:
    """Re-size every streamed FIFO against the schedule that was chosen.

    Must run before resources are totalled: a consumer delayed by some other
    predecessor lets the producer run ahead, so the backlog can exceed the
    depth the candidate was sized for.  Growing the FIFO here keeps the design
    correct and makes the extra storage visible to the budget check, rather
    than leaving an under-sized FIFO that would overflow in hardware.

    Returns ``{tensor: (old_depth, new_depth)}`` for the ones that changed.
    """
    from barrierflow.analysis.streaming import scheduled_fifo_depth

    changed: dict[str, tuple[int, int]] = {}
    for tensor, plan in graph.streamed_tensors.items():
        if plan is None:
            continue
        needed = scheduled_fifo_depth(graph, tensor)
        if needed is not None and needed != plan.fifo_depth:
            changed[tensor] = (plan.fifo_depth, needed)
            plan.fifo_depth = needed
    return changed
