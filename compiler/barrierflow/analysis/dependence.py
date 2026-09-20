from __future__ import annotations

import networkx as nx

from barrierflow.ir.graph import BarrierFlowGraph

def compute_transitive_closure(graph: BarrierFlowGraph) -> nx.DiGraph:
    """
    Compute the transitive closure of the dataflow graph.
    """
    return nx.transitive_closure(graph.dag)

def are_independent(graph: BarrierFlowGraph, op_a: str, op_b: str) -> bool:
    """
    Check if two operations are independent.
    Returns True if op_a does not reach op_b AND op_b does not reach op_a.
    """
    tc = compute_transitive_closure(graph)
    return not tc.has_edge(op_a, op_b) and not tc.has_edge(op_b, op_a)

def find_independent_pairs(graph: BarrierFlowGraph) -> list[tuple[str, str]]:
    """
    Find all pairs of independent operations in the graph.
    """
    ops = list(graph.operations.keys())
    tc = compute_transitive_closure(graph)
    independent_pairs = []
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            u, v = ops[i], ops[j]
            if not tc.has_edge(u, v) and not tc.has_edge(v, u):
                independent_pairs.append((u, v))
    return independent_pairs

def find_antichains(graph: BarrierFlowGraph) -> list[list[str]]:
    """
    Find maximal pairwise-independent sets of operations (antichains).
    """
    return list(nx.algorithms.dag.antichains(graph.dag))
