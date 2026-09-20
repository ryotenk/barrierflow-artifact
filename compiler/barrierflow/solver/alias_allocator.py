from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph

@dataclass
class AliasAllocation:
    """Best-fit temporal-spatial packing allocation (§10.2)."""
    tensor_name: str
    pool_id: str
    base_address: int
    size_words: int

def allocate_aliases(graph: BarrierFlowGraph, pool_tensors: list[str], pool_capacity: int, pool_id: str = "pool_0") -> list[AliasAllocation]:
    """Allocate aliases using best-fit temporal-spatial packing (§10.2).
    
    2D rectangle packing: time axis = lifetime, address axis = tensor size.
    Non-overlap condition eq 34: R_{t_i} ∩ R_{t_j} = ∅.
    """
    from barrierflow.analysis.liveness import (
        compute_lifetimes, interference_graph_from_lifetimes,
    )

    allocations = []

    lifetimes = compute_lifetimes(graph)
    # G_L (eq 24): an edge means two tensors are simultaneously live and so may
    # not share addresses.  The packer consults G_L directly -- the lifetime
    # interference graph is the structure that decides aliasing, rather than a
    # parallel re-derivation of the same overlap predicate.  (This also drops a
    # second, discarded compute_lifetimes() call per allocation.)
    g_l = interference_graph_from_lifetimes(lifetimes, subset=list(pool_tensors))

    # Best-fit decreasing heuristic: sort tensors by size descending
    sorted_tensors = sorted(pool_tensors, key=lambda t: graph.get_tensor(t).depth if t in graph.tensors else 0, reverse=True)
    
    # 2D Rectangle Packing (First-Fit in Address Space)
    # X-axis = Time (Lifetimes), Y-axis = Address Space
    
    # Store placed rectangles as (tensor_name, base_address, size)
    placed: list[tuple[str, int, int]] = []

    for t_name in sorted_tensors:
        if t_name not in graph.tensors:
            continue

        tensor = graph.get_tensor(t_name)
        # Addressable words, not logical elements: a padded row pitch spreads
        # the rows over more words than the tensor has values.
        size = tensor.depth

        # Address ranges may only collide with tensors this one does NOT
        # interfere with in G_L.
        time_overlaps = []
        for p_name, p_addr, p_size in placed:
            if g_l.has_edge(t_name, p_name):
                time_overlaps.append((p_addr, p_addr + p_size))
                
        # Sort overlapping address intervals
        time_overlaps.sort()
        
        # Find lowest valid base_address
        base_address = 0
        for p_addr, p_end_addr in time_overlaps:
            if base_address + size <= p_addr:
                break # Found a gap large enough
            base_address = max(base_address, p_end_addr)
            
        if base_address + size > pool_capacity:
            raise ValueError(f"Pool capacity {pool_capacity} exceeded. Cannot fit tensor {t_name} of size {size} at base {base_address}.")
            
        alloc = AliasAllocation(
            tensor_name=t_name,
            pool_id=pool_id,
            base_address=base_address,
            size_words=size
        )
        allocations.append(alloc)
        placed.append((t_name, base_address, size))
        
    return allocations

def compute_alias_savings(graph: BarrierFlowGraph, allocations: list[AliasAllocation]) -> int:
    """Compute words saved by aliasing."""
    if not allocations:
        return 0
        
    total_unaliased = sum(alloc.size_words for alloc in allocations)
    # The max address + size used in the pool gives the footprint
    pool_footprints = {}
    for alloc in allocations:
        end_addr = alloc.base_address + alloc.size_words
        if alloc.pool_id not in pool_footprints or end_addr > pool_footprints[alloc.pool_id]:
            pool_footprints[alloc.pool_id] = end_addr
            
    total_aliased = sum(pool_footprints.values())
    
    return max(0, total_unaliased - total_aliased)
