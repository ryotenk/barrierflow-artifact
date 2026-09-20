from __future__ import annotations
import math

def compute_duration(work: int, lanes: int, overhead: int = 0) -> int:
    """Compute task duration tau = ceil(W/p) + delta (eq 11)."""
    return math.ceil(work / lanes) + overhead

def compute_utilization(work: int, lanes: int, duration: int) -> float:
    """Compute utilization eta = W / (p * tau) (eq 12 equivalent)."""
    if duration == 0 or lanes == 0:
        return 0.0
    return work / (lanes * duration)

def compute_work_gemm(M: int, N: int, K: int) -> int:
    """Compute MACs for GEMM."""
    return M * N * K

def compute_work_reduce(N: int, D: int) -> int:
    """Compute additions for Reduction."""
    return N * D

def compute_work_ewise(num_elements: int) -> int:
    """Compute operations for Elementwise."""
    return num_elements

def estimate_overhead(kind: str, lanes: int) -> int:
    """
    Estimate pipeline fill/drain overhead delta.
    - GEMM: log2(lanes) + 2
    - REDUCE: log2(lanes) + 1
    - EWISE: 1
    - COPY: 0
    """
    if kind == 'gemm':
        return math.ceil(math.log2(lanes)) + 2 if lanes > 0 else 2
    elif kind == 'reduce':
        return math.ceil(math.log2(lanes)) + 1 if lanes > 0 else 1
    elif kind == 'ewise' or kind == 'softmax':
        return 1
    elif kind == 'copy':
        return 0
    else:
        return 1
