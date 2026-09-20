from __future__ import annotations

import networkx as nx
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph

@dataclass
class ForkJoinRegion:
    """Fork-join region and antichain discovery (§19.2)."""
    fork_op: str
    join_op: str
    branches: list[list[str]]

def find_fork_join_regions(graph: BarrierFlowGraph) -> list[ForkJoinRegion]:
    """Find fork-join regions in the graph (§19.2)."""
    regions = []
    
    # Fork = node with out-degree > 1
    forks = [n for n in graph.dag.nodes if graph.dag.out_degree(n) > 1]
    
    # Join = nearest common post-dominator
    reversed_dag = graph.dag.reverse(copy=False)
    
    # We need a single sink to compute post-dominators
    # Assuming the graph has a unique sink or we add a dummy one
    sinks = [n for n in reversed_dag.nodes if reversed_dag.in_degree(n) == 0]
    
    # For a real implementation, handle multiple sinks appropriately
    if not sinks:
        return []
        
    dummy_sink = "__dummy_sink__"
    temp_graph = reversed_dag.copy()
    for s in sinks:
        temp_graph.add_edge(dummy_sink, s)
        
    try:
        # networkx immediate_dominators returns dict node -> dominator
        idoms = nx.immediate_dominators(temp_graph, dummy_sink)
    except nx.NetworkXError:
        return []
    
    for fork in forks:
        join = idoms.get(fork)
        if join and join != dummy_sink and join != fork:
            # Found a fork-join pair.
            # Now find branches: paths from fork to join
            branches = []
            for succ in graph.dag.successors(fork):
                # simplified branch extraction
                # just find nodes reachable from succ that can reach join
                # This is a heuristic for actual branches
                branch = set()
                queue = [succ]
                visited = set([fork])
                while queue:
                    curr = queue.pop(0)
                    if curr == join:
                        continue
                    if curr not in visited:
                        visited.add(curr)
                        branch.add(curr)
                        queue.extend(list(graph.dag.successors(curr)))
                if branch:
                    branches.append(list(branch))
                    
            if len(branches) > 1:
                regions.append(ForkJoinRegion(fork, join, branches))
                
    return regions

def rank_overlap_candidates(graph: BarrierFlowGraph, regions: list[ForkJoinRegion]) -> list[ForkJoinRegion]:
    """Rank overlap candidates by priority (§19.2).
    
    Priority: critical-path proximity, shared-tensor count, potential makespan reduction.
    """
    # Simply returning the regions for now, a full implementation would score them
    # based on the heuristics provided.
    
    def score(region):
        # placeholder scoring
        return len(region.branches)
        
    return sorted(regions, key=score, reverse=True)

def estimate_overlap_benefit(graph: BarrierFlowGraph, ops_a: list[str], ops_b: list[str]) -> float:
    """Estimate overlap benefit (§19.2, eq 29 and 30).
    
    S_ideal = (T_A + T_B) / max(T_A, T_B)
    delta_T_max = min(T_A, T_B)
    """
    # Estimate latency of branch A and B
    # A rough estimate is the sum of fastest configs
    t_a = sum(graph.get_operation(op).fastest_config().latency for op in ops_a if op in graph.operations)
    t_b = sum(graph.get_operation(op).fastest_config().latency for op in ops_b if op in graph.operations)
    
    if t_a == 0 and t_b == 0:
        return 0.0
        
    if t_a == 0 or t_b == 0:
        return 1.0
        
    s_ideal = (t_a + t_b) / max(t_a, t_b)
    # delta_t_max = min(t_a, t_b)
    
    return float(s_ideal)
