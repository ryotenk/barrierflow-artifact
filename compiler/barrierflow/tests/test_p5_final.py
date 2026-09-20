import pytest
import numpy as np
from barrierflow.ir.tensor import Tensor
from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.models.op_templates import make_matmul
from barrierflow.models.memory_library import tile_cost
from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join
from barrierflow.experiments.linear_attention import build_linear_attention_graph
from barrierflow.analysis.liveness import compute_lifetimes
from barrierflow.verify.golden import execute_graph, golden_linear_attention
from barrierflow.models.resource_model import TARGETS
from barrierflow.solver.optimize import optimize

def test_bram_irregular_banking():
    """Verify BRAM cost for irregular banked structures."""
    # 2049 elements, 2 banks -> 1025 and 1024 elements per bank.
    # Should fit in exactly 1 tile (1024 deep) per bank. 
    # Actually, 1025 needs 2 tiles, 1024 needs 1 tile -> total 3 tiles!
    # Let's check config geometry: best_bram_geometry for 32b TDP is 36b x 1024.
    cost_2049 = tile_cost(word_width=32, depth=2049, banks=2, replicas=1)
    assert cost_2049 == 3
    
    # 4097 elements, 2 banks -> 2049 and 2048.
    # 2049 needs 3 tiles, 2048 needs 2 tiles -> total 5 tiles.
    cost_4097 = tile_cost(word_width=32, depth=4097, banks=2, replicas=1)
    assert cost_4097 == 5
    
    # 2048 elements, 2 banks -> 1024 and 1024.
    # 1024 needs 1 tile -> total 2 tiles.
    cost_2048 = tile_cost(word_width=32, depth=2048, banks=2, replicas=1)
    assert cost_2048 == 2

def test_synthetic_alias_overlap():
    """Verify that lifetimes track write phases correctly to reject overlap."""
    g = build_synthetic_fork_join(num_branches=2, work_per_branch=1000, shared_tensor_size=4096)
    
    # Force schedule
    g.clear_schedule()
    g.set_schedule("br0", 0, 0)
    g.set_schedule("br1", 0, 0)
    # join_1 reads br1_out and writes out. It takes ~1000 cycles.
    g.set_schedule("join_1", 0, 1005) 
    
    lifetimes = compute_lifetimes(g)
    
    lt_br1_out = lifetimes["br1_out"]
    lt_out = lifetimes["out"]
    
    # br1_out is read by join_1 starting at 1005. So its lifetime ends at max(last_write, last_read)
    # out is written by join_1 starting roughly after pipeline latency (e.g., 1005 + 1).
    assert lt_out[0] > 1000, "out lifetime must start during its production phase"
    assert lt_br1_out[1] > lt_out[0], "br1_out must remain live while out begins its first write"
    
    # The true test of verification is ensuring this overlaps.
    assert max(lt_br1_out[0], lt_out[0]) < min(lt_br1_out[1], lt_out[1]), "Tensors must overlap in time due to pipeline phasing"

def test_linear_attention_nonsquare():
    """Verify golden execution of Linear Attention with non-square dimensions."""
    N = 32
    Df = 16
    Dv = 8
    g = build_linear_attention_graph(N=N, Df=Df, Dv=Dv)
    
    # Dummy schedule just to allow execution
    g.set_schedule("kv", 0, 0)
    g.set_schedule("ksum", 0, 0)
    g.set_schedule("num", 0, 10)
    g.set_schedule("den", 0, 10)
    g.set_schedule("inv", 0, 20)
    g.set_schedule("out", 0, 30)
    
    from barrierflow.verify.golden import generate_inputs
    env = generate_inputs(g, seed=42)
    
    res = execute_graph(g, env)
    
    golden_out = golden_linear_attention(env["Qp"], env["Kp"], env["V"])
    
    assert np.array_equal(res["out"], golden_out), "Golden output mismatches optimized graph execution"

def test_gemm_cpsat_shift():
    """Verify CP-SAT accurately models GEMM rate_fn intervals and shifts overlapping GEMMs."""
    g = BarrierFlowGraph("gemm_overlap")
    g.add_tensor(Tensor("A1", shape=(32, 32), bits=32, is_input=True))
    g.add_tensor(Tensor("B1", shape=(32, 32), bits=32, is_input=True))
    g.add_tensor(Tensor("C1", shape=(32, 32), bits=32))
    
    g.add_tensor(Tensor("A2", shape=(32, 32), bits=32, is_input=True))
    g.add_tensor(Tensor("B2", shape=(32, 32), bits=32, is_input=True))
    g.add_tensor(Tensor("C2", shape=(32, 32), bits=32))
    
    op1 = make_matmul("g1", "A1", "B1", "C1", 32, 32, 32, lane_options=[2])
    op2 = make_matmul("g2", "A2", "B2", "C2", 32, 32, 32, lane_options=[2])
    
    g.add_operation(op1)
    g.add_operation(op2)
    
    target = TARGETS["xc7a100t"]
    
    try:
        from barrierflow.solver.cpsat_oracle import solve_schedule, HAS_ORTOOLS
    except ImportError:
        pytest.skip("OR-Tools not available")
        
    if not HAS_ORTOOLS:
        pytest.skip("OR-Tools not available")
        
    from barrierflow.analysis.critical_path import compute_asap
    asap = compute_asap(g)
    g.set_schedule("g1", 0, asap["g1"])
    g.set_schedule("g2", 0, asap["g2"])
    
    # Give them a unified pool to force conflict
    from barrierflow.models.memory_library import MemoryPlan
    from barrierflow.solver.memory_planner import MemoryPlanResult
    plan = MemoryPlan('bram_tdp', 1, 1, 'packed', None, 1, 10, 0, 0)
    
    mp = MemoryPlanResult(
        total_bram=10,
        total_lutram=0,
        is_feasible=True,
        pool_plans={"p1": plan},
        tensor_plans={},
        pool_assignments={"A1": "p1", "B1": "p1", "C1": "p1", "A2": "p1", "B2": "p1", "C2": "p1"},
        alias_allocations=[],
        certificates={}
    )
    
    sched = solve_schedule(g, target, mp, timeout_s=5)
    
    assert sched is not None, "Solver should find a shifted feasible schedule"
    
    # Since they share a pool (capacity 2 ports) and each GEMM consumes full ports during load/drain phases,
    # they cannot perfectly overlap.
    assert sched["g1"].start != sched["g2"].start, "CP-SAT failed to serialize conflicting GEMM phases"
