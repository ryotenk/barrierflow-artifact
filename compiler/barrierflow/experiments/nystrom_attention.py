"""Nystrom-style landmark attention -- three-way fork workload (§28.2, RQ6).

The previous version of this module was an eight-line stub that returned an
empty graph, so it could not contribute to the "at least three structurally
different attention graphs" requirement.  This version builds the real
landmark decomposition with exact access patterns.

With m landmarks (m << N):

    F    = Q    @ Ktil^T     (N x m)   -- independent
    B    = Qtil @ K^T        (m x N)   -- independent
    A    = Qtil @ Ktil^T     (m x m)   -- independent
    Ainv = pinv(A)           (m x m)
    BV   = B    @ V          (m x d)
    FA   = F    @ Ainv       (N x m)
    out  = FA   @ BV         (N x d)

Structurally this is a *three-way* fork whose branches share the primary input
projections, followed by a reconvergent chain -- a different shape from both
the two-branch linear attention hotspot and the head-parallel multi-query
graph, which is what RQ6 asks for.

Modelling note: the Moore-Penrose pseudo-inverse is represented by an
elementwise ``recip`` macro-op of the same shape.  The iterative pinv has the
same operand-access footprint per sweep and is not on the critical path for
m << N; substituting it changes cycle counts, not the port-pressure structure
this workload exists to exercise.  Any timing claim about Nystrom must
therefore be qualified accordingly.
"""

from __future__ import annotations

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.models.op_templates import make_matmul, make_reciprocal


def build_nystrom_attention_graph(
    N: int = 64,
    d: int = 32,
    m: int = 16,
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> BarrierFlowGraph:
    """Build the Nystrom landmark-attention DAG with exact access patterns."""
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]

    g = BarrierFlowGraph("nystrom_attention")

    for name, shape in [
        ("Q", (N, d)), ("K", (N, d)), ("V", (N, d)),
        ("Qtil", (m, d)), ("Ktil", (m, d)),
    ]:
        g.add_tensor(Tensor(name, shape=shape, bits=bits, is_input=True))
    for name, shape in [
        ("F", (N, m)), ("B", (m, N)), ("A", (m, m)),
        ("Ainv", (m, m)), ("BV", (m, d)), ("FA", (N, m)),
    ]:
        g.add_tensor(Tensor(name, shape=shape, bits=bits))
    g.add_tensor(Tensor("out", shape=(N, d), bits=bits, is_output=True))

    # Three mutually independent landmark products over shared inputs.
    g.add_operation(make_matmul("fq", "Q", "Ktil", "F", M=N, N=m, K=d,
                                bits=bits, lane_options=lane_options, transpose_b=True))
    g.add_operation(make_matmul("bq", "Qtil", "K", "B", M=m, N=N, K=d,
                                bits=bits, lane_options=lane_options, transpose_b=True))
    g.add_operation(make_matmul("aq", "Qtil", "Ktil", "A", M=m, N=m, K=d,
                                bits=bits, lane_options=lane_options, transpose_b=True))

    g.add_operation(make_reciprocal("ai", "A", "Ainv", num_elements=m * m,
                                    bits=bits, lane_options=lane_options))
    g.add_operation(make_matmul("bv", "B", "V", "BV", M=m, N=d, K=N,
                                bits=bits, lane_options=lane_options))
    g.add_operation(make_matmul("fa", "F", "Ainv", "FA", M=N, N=m, K=m,
                                bits=bits, lane_options=lane_options))
    g.add_operation(make_matmul("out", "FA", "BV", "out", M=N, N=d, K=m,
                                bits=bits, lane_options=lane_options))

    g.add_dependence("aq", "ai")
    g.add_dependence("bq", "bv")
    g.add_dependence("fq", "fa")
    g.add_dependence("ai", "fa")
    g.add_dependence("fa", "out")
    g.add_dependence("bv", "out")
    return g
