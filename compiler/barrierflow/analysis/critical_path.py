from __future__ import annotations

from typing import Optional
from barrierflow.ir.graph import BarrierFlowGraph

def _get_op_latency(graph: BarrierFlowGraph, op_name: str) -> int:
    op = graph.get_operation(op_name)
    if op.selected_config is not None:
        return op.config.latency
    return min(cfg.latency for cfg in op.configs)

def compute_asap(graph: BarrierFlowGraph) -> dict[str, int]:
    """
    Compute ASAP schedule times for all operations.
    s_v^ASAP = max_{(u,v)} (s_u^ASAP + tau_u + Delta_uv)
    """
    asap = {}
    for node in graph.topological_order():
        preds = graph.predecessors(node)
        if not preds:
            asap[node] = 0
        else:
            max_start = 0
            for pred in preds:
                start = graph.earliest_start(
                    node, pred, asap[pred], _get_op_latency(graph, pred)
                )
                if start > max_start:
                    max_start = start
            asap[node] = max_start
    return asap

def compute_alap(graph: BarrierFlowGraph, deadline: Optional[int] = None) -> dict[str, int]:
    """
    Compute ALAP schedule times.
    s_u^ALAP = min_{(u,v)} (s_v^ALAP - tau_u - Delta_uv)
    """
    asap = compute_asap(graph)
    if deadline is None:
        deadline = max((asap[u] + _get_op_latency(graph, u) for u in asap), default=0)
    
    alap = {}
    for node in reversed(graph.topological_order()):
        succs = graph.successors(node)
        tau_u = _get_op_latency(graph, node)
        if not succs:
            alap[node] = deadline - tau_u
        else:
            min_start = float('inf')
            for succ in succs:
                offset = graph.stream_offset(node, succ)
                if offset is not None:
                    start = alap[succ] - offset
                else:
                    start = alap[succ] - tau_u - graph.get_delay(node, succ)
                if start < min_start:
                    min_start = start
            alap[node] = min_start
    return alap

def compute_slack(graph: BarrierFlowGraph) -> dict[str, int]:
    """
    Compute slack(o) = s_o^ALAP - s_o^ASAP
    """
    asap = compute_asap(graph)
    alap = compute_alap(graph)
    return {u: alap[u] - asap[u] for u in asap}

def critical_path(graph: BarrierFlowGraph) -> list[str]:
    """
    Return operations with zero slack.
    """
    slack = compute_slack(graph)
    return [u for u, s in slack.items() if s == 0]

def critical_path_length(graph: BarrierFlowGraph) -> int:
    """
    Return the makespan of the ASAP schedule.
    """
    asap = compute_asap(graph)
    return max((asap[u] + _get_op_latency(graph, u) for u in asap), default=0)
