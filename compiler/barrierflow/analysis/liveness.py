from __future__ import annotations

import networkx as nx
from barrierflow.ir.graph import BarrierFlowGraph

def compute_lifetimes(graph: BarrierFlowGraph) -> dict[str, tuple[int, int]]:
    """
    Compute tensor lifetimes L_t = [lambda_t^-, lambda_t^+).
    lambda_t^- = finish time of producer (eq 15)
    lambda_t^+ = max_u lastRead(u, t) where lastRead(u, t) = s_u + last_read[t] (eq 17-18)
    """
    if not graph.schedule:
        raise ValueError("Graph must be fully scheduled to compute lifetimes.")
        
    lifetimes = {}
    for t_name, tensor in graph.tensors.items():
        # lambda_t^-
        if tensor.producer is None:
            start_time = 0
            prod_last_write = 0
        else:
            prod_entry = graph.get_schedule_entry(tensor.producer)
            op = graph.get_operation(tensor.producer)
            if getattr(op, 'configs', None):
                cfg = op.configs[prod_entry.config_index]
                first_write = cfg.first_write_for(t_name)
                last_write = cfg.last_write_for(t_name)
            else:
                first_write = 0
                last_write = prod_entry.finish - prod_entry.start
                
            start_time = prod_entry.start + first_write
            prod_last_write = prod_entry.start + last_write
            
        # lambda_t^+
        end_time = prod_last_write
        if tensor.is_output:
            end_time = float('inf')
        elif not tensor.consumers:
            end_time = prod_last_write
        else:
            for consumer in tensor.consumers:
                cons_entry = graph.get_schedule_entry(consumer)
                op = graph.get_operation(consumer)
                s_u = cons_entry.start
                
                if getattr(op, 'configs', None):
                    cfg = op.configs[cons_entry.config_index]
                    last_rd = s_u + cfg.last_read_for(t_name)
                else:
                    last_rd = cons_entry.finish
                    
                if last_rd > end_time:
                    end_time = last_rd
                    
        lifetimes[t_name] = (start_time, end_time)
        
    return lifetimes

def lifetimes_overlap(lt_a: tuple[int, int], lt_b: tuple[int, int]) -> bool:
    """
    Check if two lifetimes overlap.
    [a^-, a^+) ∩ [b^-, b^+) != empty
    """
    a_start, a_end = lt_a
    b_start, b_end = lt_b
    return max(a_start, b_start) < min(a_end, b_end)

def interference_graph_from_lifetimes(
    lifetimes: dict[str, tuple[int, int]],
    subset: list[str] | None = None,
) -> nx.Graph:
    """Build G_L (eq 24) from an already-computed lifetime map.

    Exposed separately so a caller that already holds ``lifetimes`` does not
    have to recompute them just to obtain the graph.
    """
    names = list(lifetimes.keys()) if subset is None else [t for t in subset if t in lifetimes]
    gl = nx.Graph()
    gl.add_nodes_from(names)
    for i, t1 in enumerate(names):
        for t2 in names[i + 1:]:
            if lifetimes_overlap(lifetimes[t1], lifetimes[t2]):
                gl.add_edge(t1, t2)
    return gl


def build_interference_graph(graph: BarrierFlowGraph) -> nx.Graph:
    """
    Build interference graph G_L where edge exists iff lifetimes overlap.
    """
    return interference_graph_from_lifetimes(compute_lifetimes(graph))

def find_aliasable_pairs(graph: BarrierFlowGraph) -> list[tuple[str, str]]:
    """
    Find pairs of tensors with disjoint lifetimes (complement of G_L).
    """
    gl = build_interference_graph(graph)
    tensors = list(graph.tensors.keys())
    pairs = []
    for i in range(len(tensors)):
        for j in range(i + 1, len(tensors)):
            if not gl.has_edge(tensors[i], tensors[j]):
                pairs.append((tensors[i], tensors[j]))
    return pairs
