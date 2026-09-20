"""Synthetic fork-join workloads for parameter sweeps.

Creates configurable DAGs with multiple independent branches
reading a shared input tensor, joined by a final reduction.
This is the canonical pattern where BarrierFlow's joint
optimization shows benefit — the shared tensor creates
port contention that must be resolved by banking/splitting.

References:
    - §19.2: Overlap candidate search
    - §28.2: Synthetic benchmarks
    - §22.1: The fork-join structural pattern
"""

from __future__ import annotations

from typing import Any

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.models.op_templates import make_elementwise, make_reduce_sum


def build_synthetic_fork_join(
    num_branches: int = 2,
    work_per_branch: int = 4096,
    shared_tensor_size: int = 4096,
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> BarrierFlowGraph:
    """Build a configurable fork-join graph with shared-tensor contention.

    Structure:
        input (shared) ──→ branch_0 (ewise) ──→ branch_0_out ──→ join ──→ out
                       ──→ branch_1 (ewise) ──→ branch_1_out ──→
                       ...
                       ──→ branch_N (ewise) ──→ branch_N_out ──→

    All branches read the same input tensor — the fork creates port
    contention proportional to num_branches × lanes.

    Args:
        num_branches: Number of independent branches.
        work_per_branch: Elements processed per branch.
        shared_tensor_size: Size of the shared input tensor.
        bits: Element width.
        lane_options: Candidate lane counts for configs.
    """
    if lane_options is None:
        lane_options = [1, 2, 4]

    graph = BarrierFlowGraph("synthetic_fork_join")

    # Shared input tensor — the contention hotspot
    graph.add_tensor(Tensor(
        "input", shape=(shared_tensor_size,), bits=bits, is_input=True,
    ))

    # Branch output tensors
    branch_outputs: list[str] = []
    for i in range(num_branches):
        out_name = f"br{i}_out"
        graph.add_tensor(Tensor(out_name, shape=(work_per_branch,), bits=bits))
        branch_outputs.append(out_name)

        # Branch operation: elementwise on shared input → branch output
        op = make_elementwise(
            f"br{i}", inputs=["input"], output=out_name,
            num_elements=work_per_branch, op_type="add", bits=bits,
            lane_options=lane_options,
        )
        graph.add_operation(op)

    # Join: cascade elementwise adds instead of a single multi-input reduce sum
    graph.add_tensor(Tensor(
        "out", shape=(work_per_branch,), bits=bits, is_output=True,
    ))
    
    if num_branches == 1:
        # Trivial pass-through for 1 branch (fallback)
        from barrierflow.models.op_templates import make_copy
        copy_op = make_copy("join", branch_outputs[0], "out", work_per_branch, bits=bits, lane_options=lane_options)
        graph.add_operation(copy_op)
        graph.add_dependence("br0", "join")
    else:
        current_join_in = branch_outputs[0]
        for i in range(1, num_branches):
            out_tensor = f"join_add_{i}" if i < num_branches - 1 else "out"
            if i < num_branches - 1:
                graph.add_tensor(Tensor(out_tensor, shape=(work_per_branch,), bits=bits))
                
            join_op = make_elementwise(
                f"join_{i}", inputs=[current_join_in, branch_outputs[i]], output=out_tensor,
                num_elements=work_per_branch, op_type="add", bits=bits,
                lane_options=lane_options,
            )
            graph.add_operation(join_op)
            
            # Dependencies: branch and previous join -> this join
            graph.add_dependence(f"br{i}", f"join_{i}")
            if i == 1:
                graph.add_dependence("br0", f"join_{i}")
            else:
                graph.add_dependence(f"join_{i-1}", f"join_{i}")
                
            current_join_in = out_tensor

    return graph


def build_balanced_fork_join(
    work: int = 4096,
    bits: int = 32,
) -> BarrierFlowGraph:
    """Build a 2-branch fork-join with equal-cost branches.

    Both branches do the same amount of work, so serializing
    doubles the makespan. This shows the maximum BarrierFlow benefit.

    With low lane counts (1–4), port pressure is moderate enough
    that banking (B=2 or B=4) resolves it cheaply.
    """
    return build_synthetic_fork_join(
        num_branches=2,
        work_per_branch=work,
        shared_tensor_size=work,
        bits=bits,
        lane_options=[1, 2, 4],
    )


def run_sweep(
    branches: list[int] | None = None,
    work: list[int] | None = None,
    tensor_sizes: list[int] | None = None,
) -> dict[str, Any]:
    """Run parameter sweep for synthetic graphs.

    Returns dict mapping (num_branches, work, size) → analysis results.
    """
    from barrierflow.analysis.critical_path import compute_asap, critical_path_length
    from barrierflow.analysis.port_pressure import compute_peak_demand, find_port_violations
    from barrierflow.analysis.dependence import find_independent_pairs

    if branches is None:
        branches = [2, 3, 4]
    if work is None:
        work = [1024, 2048, 4096]
    if tensor_sizes is None:
        tensor_sizes = [1024, 2048, 4096]

    results: dict[str, Any] = {}

    for nb in branches:
        for w in work:
            for sz in tensor_sizes:
                g = build_synthetic_fork_join(
                    num_branches=nb, work_per_branch=w,
                    shared_tensor_size=sz, lane_options=[1, 2, 4],
                )
                # ASAP schedule with fastest configs (most lanes)
                asap = compute_asap(g)
                for op_name, start in asap.items():
                    op = g.get_operation(op_name)
                    cfg_idx = min(range(len(op.configs)), key=lambda i: op.configs[i].latency)
                    g.set_schedule(op_name, cfg_idx, start)

                all_t = list(g.tensors.keys())
                peak_r, peak_w = compute_peak_demand(g, all_t)
                violations = find_port_violations(g, all_t, ports=2)
                indep = find_independent_pairs(g)

                key = f"br={nb}_w={w}_sz={sz}"
                results[key] = {
                    "makespan": g.makespan,
                    "peak_read": peak_r,
                    "peak_write": peak_w,
                    "violations": len(violations),
                    "independent_pairs": len(indep),
                    "critical_path": critical_path_length(g),
                }

    return results
