"""Linear attention experiment — the paper's primary worked example (§22).

Implements the feature-map linear attention / Performer-style operator:
    SV = K'^T @ V      (matmul, §22 eq 70)
    sK = sum(K', axis=0) (reduction, §22 eq 71)
    O = Q' @ SV / sK   (normalize, §22 eq 72)

kv and ksum are independent — this is the canonical fork-join pattern
that BarrierFlow targets.

References:
    - §22: Worked Example II: Linear Attention
    - §22.1: The structure that makes it interesting
    - §22.2: Deriving the replication requirement
    - §22.3: Why tensor-by-tensor reasoning fails
    - §28.2: Suggested workloads
"""

from __future__ import annotations

from typing import Any

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.models.op_templates import make_matmul, make_reduce_sum, make_elementwise, make_broadcast_elementwise


def build_linear_attention_graph(
    N: int = 128,
    Df: int = 64,
    Dv: int = 64,
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> BarrierFlowGraph:
    """Build the linear attention graph from §22.

    Creates the dataflow graph:
        kv   = matmul(transpose(Kp), V)   →  SV  [shape: Df×Dv]
        ksum = reduce_sum(Kp, axis=0)     →  sK  [shape: Df]
        out  = normalize(Qp, SV, sK)      →  O   [shape: N×Dv]

    kv and ksum are independent (no data dependence) but both read Kp.
    This is the shared-tensor hotspot pattern (§19.2, §22.1).

    Per §22.2 eq 73: D^R_{K'} = P_N + P_Z when both branches overlap,
    where P_N = lanes for kv, P_Z = lanes for ksum.

    Args:
        N: Sequence length.
        Df: Feature dimension (linear attention feature count).
        Dv: Value dimension.
        bits: Element width in bits (default 32 for q16.16).
        lane_options: Candidate lane counts for op configs.

    Returns:
        A fully constructed BarrierFlowGraph with 3 ops and 6 tensors.
    """
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]

    graph = BarrierFlowGraph("linear_attention")

    # ── Tensors ────────────────────────────────────────────────
    graph.add_tensor(Tensor("Kp", shape=(N, Df), bits=bits, is_input=True))
    graph.add_tensor(Tensor("V", shape=(N, Dv), bits=bits, is_input=True))
    graph.add_tensor(Tensor("Qp", shape=(N, Df), bits=bits, is_input=True))
    graph.add_tensor(Tensor("SV", shape=(Df, Dv), bits=bits))
    graph.add_tensor(Tensor("sK", shape=(Df,), bits=bits))
    graph.add_tensor(Tensor("num", shape=(N, Dv), bits=bits))
    graph.add_tensor(Tensor("den", shape=(N, 1), bits=bits))
    graph.add_tensor(Tensor("inv", shape=(N, 1), bits=bits))
    graph.add_tensor(Tensor("out", shape=(N, Dv), bits=bits, is_output=True))

    # ── Operations (using templates with proper rate models) ───
    # kv = K'^T @ V : matmul with M=Df, N=Dv, K=N (transpose_a=True)
    kv = make_matmul(
        "kv", input_a="Kp", input_b="V", output="SV",
        M=Df, N=Dv, K=N, bits=bits, lane_options=lane_options,
        transpose_a=True
    )
    graph.add_operation(kv)

    # ksum = reduce_sum(K', axis=0) : reduce N×Df along axis 0
    ksum = make_reduce_sum(
        "ksum", input_t="Kp", output="sK",
        N=N, D=Df, axis=0, bits=bits, lane_options=lane_options,
    )
    graph.add_operation(ksum)

    # num = Qp @ SV
    num_op = make_matmul(
        "num", input_a="Qp", input_b="SV", output="num",
        M=N, N=Dv, K=Df, bits=bits, lane_options=lane_options,
    )
    graph.add_operation(num_op)
    
    # den = Qp @ sK (sK acts as Df x 1)
    den_op = make_matmul(
        "den", input_a="Qp", input_b="sK", output="den",
        M=N, N=1, K=Df, bits=bits, lane_options=lane_options,
    )
    graph.add_operation(den_op)
    
    # inv = reciprocal(den)
    from barrierflow.models.op_templates import make_reciprocal
    inv_op = make_reciprocal(
        "inv", input_t="den", output="inv",
        num_elements=N, bits=bits
    )
    # Filter lane options for elementwise to match
    inv_op.configs = [c for c in inv_op.configs if c.lanes in lane_options]
    graph.add_operation(inv_op)

    # out = num * inv (broadcasted elementwise)
    out_op = make_broadcast_elementwise(
        "out", inputs=["num"], broadcast_inputs=["inv"], output="out",
        outer_dim=N, inner_dim=Dv, op_type="mul", bits=bits, lane_options=lane_options
    )
    graph.add_operation(out_op)

    # ── Dependencies ───────────────────────
    graph.add_dependence("kv", "num")
    graph.add_dependence("ksum", "den")
    graph.add_dependence("den", "inv")
    graph.add_dependence("num", "out")
    graph.add_dependence("inv", "out")

    return graph


def run_linear_attention_experiment(
    N_values: list[int] | None = None,
    Df_values: list[int] | None = None,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Run the linear attention parameter sweep per §28.2-§28.3.

    Sweeps sequence length N and feature dimension Df, building a graph
    for each and running the full analysis pipeline. Reports:
    - Peak port demand per pool
    - Number of port-violation cycles
    - Replication lower bounds
    - Aliasable tensor pairs
    - Critical path length

    Args:
        N_values: Sequence lengths to sweep.
        Df_values: Feature dimensions to sweep.

    Returns:
        Dict mapping (N, Df) -> analysis results.
    """
    from barrierflow.analysis.critical_path import compute_asap, critical_path_length
    from barrierflow.analysis.liveness import compute_lifetimes, find_aliasable_pairs
    from barrierflow.analysis.port_pressure import compute_peak_demand, find_port_violations
    from barrierflow.analysis.dependence import find_independent_pairs
    from barrierflow.solver.memory_planner import compute_replication_bound

    if N_values is None:
        N_values = [64, 128, 256, 512]
    if Df_values is None:
        Df_values = [32, 64, 128]

    results: dict[tuple[int, int], dict[str, Any]] = {}

    for N in N_values:
        for Df in Df_values:
            g = build_linear_attention_graph(N=N, Df=Df, Dv=Df)

            # Select fastest configs first, then compute ASAP using those exact latencies.
            for op_name, op in g.operations.items():
                cfg_idx = min(range(len(op.configs)), key=lambda i: op.configs[i].latency)
                g.set_schedule(op_name, cfg_idx, 0)
            asap = compute_asap(g)
            for op_name, start_time in asap.items():
                g.set_schedule(op_name, g.get_operation(op_name).selected_config, start_time)

            # Analysis
            indep_pairs = find_independent_pairs(g)
            lifetimes = compute_lifetimes(g)
            aliasable = find_aliasable_pairs(g)
            all_tensors = list(g.tensors.keys())
            peak_r, peak_w = compute_peak_demand(g, all_tensors)
            violations = find_port_violations(g, all_tensors, ports=2)
            cp_len = critical_path_length(g)

            # Replication bounds for different banking
            rep_bounds = {}
            for B in [1, 2, 4, 8]:
                rep_bounds[B] = compute_replication_bound(peak_r, B, 2)

            results[(N, Df)] = {
                "makespan": g.makespan,
                "critical_path_length": cp_len,
                "independent_pairs": indep_pairs,
                "peak_read_demand": peak_r,
                "peak_write_demand": peak_w,
                "port_violations": len(violations),
                "aliasable_pairs": len(aliasable),
                "replication_bounds": rep_bounds,
                "lifetimes": lifetimes,
            }

    return results
