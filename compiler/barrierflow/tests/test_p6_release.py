import json
import numpy as np

from barrierflow.ir.tensor import Tensor
from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.models.op_templates import (
    make_matmul, make_reduce_sum, make_elementwise, make_broadcast_elementwise,
)
from barrierflow.models.resource_model import TARGETS, compute_resource_usage
from barrierflow.models.memory_library import make_bram_plan
from barrierflow.solver.memory_planner import MemoryPlanResult, plan_memory
from barrierflow.solver.alias_allocator import AliasAllocation
from barrierflow.analysis.port_pressure import check_pool_realizability
from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join
from barrierflow.experiments.run_baselines import run_sequential
from barrierflow.frontend.json_frontend import load_graph
from barrierflow.backend.schedule_json import emit_schedule_json, validate_schedule_json
from barrierflow.verify.golden import verify_physical_memory_mapping


def _assert_rate_access_match(cfg, tensor, is_write=False):
    rm = cfg.write_rate_for(tensor) if is_write else cfg.read_rate_for(tensor)
    pat = cfg.write_access[tensor] if is_write else cfg.read_access[tensor]
    for c in range(cfg.latency):
        assert rm.at(c) == len(pat.addresses_at(c, cfg.lanes))


def test_exact_rate_access_irregular_templates():
    mm = make_matmul('g', 'A', 'B', 'C', 35, 29, 37, lane_options=[16])
    cfg = mm.configs[0]
    _assert_rate_access_match(cfg, 'A')
    _assert_rate_access_match(cfg, 'B')
    _assert_rate_access_match(cfg, 'C', True)

    ew = make_elementwise('e', ['X', 'Y'], 'Z', 1003, lane_options=[16])
    cfg = ew.configs[0]
    _assert_rate_access_match(cfg, 'X')
    _assert_rate_access_match(cfg, 'Y')
    _assert_rate_access_match(cfg, 'Z', True)

    red = make_reduce_sum('r', 'X', 'Z', 35, 29, axis=0, lane_options=[16])
    cfg = red.configs[0]
    _assert_rate_access_match(cfg, 'X')
    _assert_rate_access_match(cfg, 'Z', True)


def test_broadcast_physical_requests_are_deduplicated():
    op = make_broadcast_elementwise(
        'b', ['num'], ['inv'], 'out', outer_dim=4, inner_dim=64,
        lane_options=[16]
    )
    cfg = op.configs[0]
    for c in range(cfg.latency):
        assert cfg.read_rate_for('inv').at(c) == len(cfg.read_access['inv'].addresses_at(c, cfg.lanes))


def test_local_bram_is_counted_in_total_usage():
    g = BarrierFlowGraph('local')
    for name, shape, inp, out in [
        ('A',(32,32),True,False),('B',(32,32),True,False),('C',(32,32),False,True)
    ]:
        g.add_tensor(Tensor(name, shape=shape, bits=32, is_input=inp, is_output=out))
    g.add_operation(make_matmul('g','A','B','C',32,32,32,lane_options=[16]))
    g.set_schedule('g', 0, 0)
    mem = plan_memory(g, TARGETS['xc7a100t'])
    usage = compute_resource_usage(g, mem)
    assert g.get_operation('g').config.local_bram > 0
    assert usage.bram == mem.total_bram + g.get_operation('g').config.local_bram


def test_sequential_baseline_is_physically_checked():
    g = build_synthetic_fork_join(num_branches=2, work_per_branch=128, shared_tensor_size=128)
    r = run_sequential(g, TARGETS['xc7a100t'])
    assert r.is_feasible
    assert r.port_violations == 0
    assert r.resource_usage is not None


def test_single_branch_synthetic_builds():
    g = build_synthetic_fork_join(num_branches=1, work_per_branch=64, shared_tensor_size=64)
    assert g.operations


def test_json_frontend_template_and_delay():
    spec = {
        'name':'j',
        'tensors':[
            {'name':'A','shape':[4,4],'bits':32,'is_input':True},
            {'name':'B','shape':[4,4],'bits':32,'is_input':True},
            {'name':'C','shape':[4,4],'bits':32},
            {'name':'D','shape':[4,4],'bits':32,'is_output':True},
        ],
        'operations':[
            {'name':'g','kind':'gemm','inputs':['A','B'],'outputs':['C'],
             'params':{'M':4,'N':4,'K':4},'lane_options':[2]},
            {'name':'e','kind':'ewise','inputs':['C'],'outputs':['D'],
             'params':{'num_elements':16,'op_type':'add'},'lane_options':[2]},
        ],
        'dependencies':[{'producer':'g','consumer':'e','delay':3}],
    }
    g = load_graph(spec)
    assert g.get_operation('g').kind == 'gemm'
    assert g.get_operation('g').configs[0].read_rate_for('A').peak(g.get_operation('g').configs[0].latency) > 0
    assert g.get_delay('g','e') == 3


def test_schedule_json_contains_physical_plan():
    g = build_synthetic_fork_join(num_branches=2, work_per_branch=64, shared_tensor_size=64)
    # simple sequential schedule so planner has a legal reference
    t=0
    for name in g.topological_order():
        g.set_schedule(name, 0, t)
        t += g.get_operation(name).configs[0].latency
    mem = plan_memory(g, TARGETS['xc7a100t'])
    data = emit_schedule_json(g, mem, TARGETS['xc7a100t'], solver_status='TEST')
    assert data['memories']
    assert data['schedule_metadata']['external_bram'] == mem.total_bram
    assert validate_schedule_json(data) == []


def test_physical_verifier_rejects_illegal_b1_plan():
    g = BarrierFlowGraph('illegal')
    g.add_tensor(Tensor('X', shape=(16,), bits=32, is_input=True))
    g.add_tensor(Tensor('Y', shape=(16,), bits=32, is_output=True))
    g.add_operation(make_elementwise('e',['X'],'Y',16,op_type='add',lane_options=[4]))
    g.set_schedule('e',0,0)
    plan = make_bram_plan(word_width=32, physical_depth=32, banks=1)
    mem = MemoryPlanResult(
        pool_assignments={'X':'p','Y':'p'}, pool_plans={'p':plan},
        tensor_plans={'X':plan,'Y':plan},
        alias_allocations=[AliasAllocation('X','p',0,16),AliasAllocation('Y','p',16,16)],
        total_bram=plan.bram,total_lutram=0,is_feasible=True,certificates=[]
    )
    assert check_pool_realizability(g,'p',['X','Y'],plan,{'X':0,'Y':16})
    assert not verify_physical_memory_mapping(g, mem)


def test_xor_fold_irregular_bank_depth_metadata():
    from barrierflow.models.memory_library import make_bram_plan, bank_index, local_bank_address
    plan = make_bram_plan(word_width=32, physical_depth=19, banks=8, bank_function="xor_fold")
    depths = plan.bank_depths()
    # Every logical word must land inside the exact allocated local depth.
    for addr in range(plan.physical_depth):
        b = bank_index(plan, addr)
        local = local_bank_address(plan, addr)
        assert local < depths[b]
    assert sum(depths) == plan.physical_depth
