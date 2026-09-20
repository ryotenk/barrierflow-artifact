"""Multi-query linear attention -- the head-parallel workload (§28.2, RQ6).

Motivation.  The single-head linear attention example of §22 is the paper's
worked example, but as a *speedup* benchmark it is degenerate: its chain
``kv -> num -> out`` is ~98% of the sequential time, so no scheduler can beat
the sequential baseline by more than 1.02x.  Everything BarrierFlow does there
shows up in the legality and resource columns, not in makespan.

Multi-query attention (one shared K/V projection, one Q per head) puts real,
balanced work on independent branches:

    SV  = Kp^T @ V                     shared, computed once
    sK  = sum(Kp, axis=0)              shared, independent of the SV product
    per head h:
        num_h = Qp_h @ SV              <-- H independent GEMMs, all reading SV
        den_h = Qp_h @ sK
        inv_h = 1 / den_h
        acc_h = num_h * inv_h
    out   = acc_0 + acc_1 + ...        output-projection accumulate

The H per-head GEMMs are DAG-independent, comparable in cost to the shared
prologue, and *all read the same ``SV``*.  That is precisely the configuration
in which §22.2 derives a replication requirement -- here with H-way rather than
2-way read pressure -- so the workload stresses the replication bound and the
makespan question at the same time.
"""

from __future__ import annotations

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.models.op_templates import (
    make_matmul, make_reduce_sum, make_reciprocal,
    make_broadcast_elementwise, make_elementwise,
)


def build_multiquery_attention_graph(
    heads: int = 2,
    N: int = 64,
    Df: int = 32,
    Dv: int = 32,
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> BarrierFlowGraph:
    """Build an H-head multi-query linear-attention DAG.

    Args:
        heads: Number of query heads sharing one K/V projection (H >= 1).
    """
    if heads < 1:
        raise ValueError("heads must be >= 1")
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]

    g = BarrierFlowGraph(f"multiquery_attention_h{heads}")

    # Shared K/V projection.
    g.add_tensor(Tensor("Kp", shape=(N, Df), bits=bits, is_input=True))
    g.add_tensor(Tensor("V", shape=(N, Dv), bits=bits, is_input=True))
    g.add_tensor(Tensor("SV", shape=(Df, Dv), bits=bits))
    g.add_tensor(Tensor("sK", shape=(Df,), bits=bits))

    g.add_operation(make_matmul("kv", "Kp", "V", "SV", M=Df, N=Dv, K=N,
                                bits=bits, lane_options=lane_options, transpose_a=True))
    g.add_operation(make_reduce_sum("ksum", "Kp", "sK", N=N, D=Df, axis=0,
                                    bits=bits, lane_options=lane_options))

    acc_names: list[str] = []
    for h in range(heads):
        q, num, den, inv, acc = (f"Qp{h}", f"num{h}", f"den{h}", f"inv{h}", f"acc{h}")
        g.add_tensor(Tensor(q, shape=(N, Df), bits=bits, is_input=True))
        g.add_tensor(Tensor(num, shape=(N, Dv), bits=bits))
        g.add_tensor(Tensor(den, shape=(N, 1), bits=bits))
        g.add_tensor(Tensor(inv, shape=(N, 1), bits=bits))
        g.add_tensor(Tensor(acc, shape=(N, Dv), bits=bits))
        acc_names.append(acc)

        # All heads read the shared SV: the H-way read hotspot.
        g.add_operation(make_matmul(f"num_{h}", q, "SV", num, M=N, N=Dv, K=Df,
                                    bits=bits, lane_options=lane_options))
        g.add_operation(make_matmul(f"den_{h}", q, "sK", den, M=N, N=1, K=Df,
                                    bits=bits, lane_options=lane_options))
        g.add_operation(make_reciprocal(f"inv_{h}", den, inv, num_elements=N,
                                        bits=bits, lane_options=lane_options))
        g.add_operation(make_broadcast_elementwise(
            f"acc_{h}", inputs=[num], broadcast_inputs=[inv], output=acc,
            outer_dim=N, inner_dim=Dv, op_type="mul", bits=bits, lane_options=lane_options))

        g.add_dependence("kv", f"num_{h}")
        g.add_dependence("ksum", f"den_{h}")
        g.add_dependence(f"den_{h}", f"inv_{h}")
        g.add_dependence(f"num_{h}", f"acc_{h}")
        g.add_dependence(f"inv_{h}", f"acc_{h}")

    # Output-projection accumulate: a cascade of two-input adds.
    if heads == 1:
        g.add_tensor(Tensor("out", shape=(N, Dv), bits=bits, is_output=True))
        g.add_operation(make_elementwise("proj", [acc_names[0]], "out",
                                         num_elements=N * Dv, op_type="add",
                                         bits=bits, lane_options=lane_options))
        g.add_dependence("acc_0", "proj")
    else:
        current = acc_names[0]
        for h in range(1, heads):
            last = h == heads - 1
            out_t = "out" if last else f"psum{h}"
            g.add_tensor(Tensor(out_t, shape=(N, Dv), bits=bits, is_output=last))
            g.add_operation(make_elementwise(
                f"proj_{h}", [current, acc_names[h]], out_t,
                num_elements=N * Dv, op_type="add", bits=bits, lane_options=lane_options))
            g.add_dependence(f"acc_{h}", f"proj_{h}")
            if h == 1:
                g.add_dependence("acc_0", f"proj_{h}")
            else:
                g.add_dependence(f"proj_{h-1}", f"proj_{h}")
            current = out_t
    return g
