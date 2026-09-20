"""Dense (softmax) attention -- structurally distinct second workload (§28.2).

The previous version of this module built ``OpConfig``s carrying only a latency:
no rate models, no access patterns.  Such a graph exercises none of the port,
bank or alias machinery, so it could not contribute to RQ1/RQ2/RQ6.  This
version is built from the same templates as every other workload, so its
per-cycle access behaviour is modelled exactly.

Unfused softmax attention (§3.1):

    scores = Q @ K^T          (N x N)
    probs  = exp(scores)      (N x N)
    rowsum = sum(probs, 1)    (N,)      -- independent of pv
    num    = probs @ V        (N x d)   -- independent of rs
    inv    = 1 / rowsum
    out    = num * inv        (broadcast over the row index)

``rs`` and ``pv`` are DAG-independent and *both read the N x N ``probs``
tensor*, which is the largest array in the design.  That is the shared-tensor
hotspot of §19.2 in an operator family completely different from the linear
attention example: the contention here is over an intermediate the compiler
produced, not over a primary input.
"""

from __future__ import annotations

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.models.op_templates import (
    make_matmul, make_reduce_sum, make_exp, make_reciprocal,
    make_broadcast_elementwise,
)


def build_dense_attention_graph(
    N: int = 64,
    d: int = 32,
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> BarrierFlowGraph:
    """Build the unfused dense-attention DAG with exact access patterns."""
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]

    g = BarrierFlowGraph("dense_attention")

    g.add_tensor(Tensor("Q", shape=(N, d), bits=bits, is_input=True))
    g.add_tensor(Tensor("K", shape=(N, d), bits=bits, is_input=True))
    g.add_tensor(Tensor("V", shape=(N, d), bits=bits, is_input=True))
    g.add_tensor(Tensor("scores", shape=(N, N), bits=bits))
    g.add_tensor(Tensor("probs", shape=(N, N), bits=bits))
    g.add_tensor(Tensor("rowsum", shape=(N,), bits=bits))
    g.add_tensor(Tensor("num", shape=(N, d), bits=bits))
    g.add_tensor(Tensor("inv", shape=(N,), bits=bits))
    g.add_tensor(Tensor("out", shape=(N, d), bits=bits, is_output=True))

    g.add_operation(make_matmul("qk", "Q", "K", "scores", M=N, N=N, K=d,
                                bits=bits, lane_options=lane_options, transpose_b=True))
    g.add_operation(make_exp("ex", "scores", "probs", num_elements=N * N,
                             bits=bits, lane_options=lane_options))
    # Independent consumers of `probs`: the row reduction and the P@V product.
    g.add_operation(make_reduce_sum("rs", "probs", "rowsum", N=N, D=N, axis=1,
                                    bits=bits, lane_options=lane_options))
    g.add_operation(make_matmul("pv", "probs", "V", "num", M=N, N=d, K=N,
                                bits=bits, lane_options=lane_options))
    inv = make_reciprocal("inv", "rowsum", "inv", num_elements=N,
                          bits=bits, lane_options=lane_options)
    g.add_operation(inv)
    g.add_operation(make_broadcast_elementwise(
        "out", inputs=["num"], broadcast_inputs=["inv"], output="out",
        outer_dim=N, inner_dim=d, op_type="mul", bits=bits, lane_options=lane_options))

    g.add_dependence("qk", "ex")
    g.add_dependence("ex", "rs")
    g.add_dependence("ex", "pv")
    g.add_dependence("rs", "inv")
    g.add_dependence("pv", "out")
    g.add_dependence("inv", "out")
    return g
