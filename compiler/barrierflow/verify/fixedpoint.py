from __future__ import annotations

import numpy as np

Q16_16_FRAC_BITS = 16
Q16_16_SCALE = 1 << 16
Q16_16_MAX = (1 << 31) - 1
Q16_16_MIN = -(1 << 31)

def saturate(x: int) -> int:
    """Clamp to [Q16_16_MIN, Q16_16_MAX]."""
    if x > Q16_16_MAX:
        return Q16_16_MAX
    if x < Q16_16_MIN:
        return Q16_16_MIN
    return x

def to_fixed(f: float) -> int:
    """Convert float to q16.16."""
    return saturate(int(round(f * Q16_16_SCALE)))

def from_fixed(x: int) -> float:
    """Convert q16.16 to float."""
    return x / Q16_16_SCALE

def fixed_add(a: int, b: int) -> int:
    """Add with saturation."""
    return saturate(a + b)

def fixed_sub(a: int, b: int) -> int:
    """Subtract with saturation."""
    return saturate(a - b)

def fixed_mul(a: int, b: int) -> int:
    """Multiply with saturation."""
    ans = (a * b) >> Q16_16_FRAC_BITS
    return saturate(ans)

def fixed_reciprocal(x: int) -> int:
    """1/x approximation (LUT-based or Newton)."""
    if x == 0:
        return Q16_16_MAX if x >= 0 else Q16_16_MIN
    f = from_fixed(x)
    return to_fixed(1.0 / f)

def fixed_exp(x: int) -> int:
    """exp(x) approximation."""
    f = from_fixed(x)
    return to_fixed(float(np.exp(f)))

def fixed_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiplication using fixed-point semantics."""
    orig_shape_B = B.shape
    A_2d = np.atleast_2d(A)
    B_2d = np.atleast_2d(B) if B.ndim > 1 else B.reshape(-1, 1)
    
    assert A_2d.shape[1] == B_2d.shape[0]
    C = np.zeros((A_2d.shape[0], B_2d.shape[1]), dtype=np.int64)
    for i in range(A_2d.shape[0]):
        for j in range(B_2d.shape[1]):
            acc = 0
            for k in range(A_2d.shape[1]):
                prod = (int(A_2d[i, k]) * int(B_2d[k, j])) >> Q16_16_FRAC_BITS
                acc = saturate(acc + prod)
            C[i, j] = acc
            
    if len(orig_shape_B) == 1 and A.ndim > 1:
        C = C.reshape(-1)
    return C.astype(np.int32)

def fixed_reduce_sum(A: np.ndarray, axis: int) -> np.ndarray:
    """Reduce sum using fixed-point semantics."""
    if axis == 0:
        res = np.zeros(A.shape[1], dtype=np.int64)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                res[j] = saturate(res[j] + int(A[i, j]))
        return res.astype(np.int32)
    elif axis == 1:
        res = np.zeros(A.shape[0], dtype=np.int64)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                res[i] = saturate(res[i] + int(A[i, j]))
        return res.astype(np.int32)
    else:
        raise ValueError(f"Unsupported axis {axis}")
