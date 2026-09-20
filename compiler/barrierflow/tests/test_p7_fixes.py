"""Regression tests for the post-review correctness and coverage work."""
import copy
import gc

import numpy as np
import pytest

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.ir.access import RateModel
from barrierflow.models.op_templates import make_elementwise
from barrierflow.models.memory_library import (
    MemoryPlan, ReplicationPolicy, make_bram_plan,
)
from barrierflow.models.resource_model import TARGETS
from barrierflow.analysis.port_pressure import (
    check_config_pool_legality, check_pool_realizability,
    build_pressure_graph, MemoryPoolAssignment,
)
from barrierflow.analysis.critical_path import compute_asap
from barrierflow.solver.memory_planner import plan_memory, compute_replication_bound
from barrierflow.solver.exhaustive import solve_exhaustive, optimality_gap
from barrierflow.solver.cpsat_oracle import solve_schedule_detailed
from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join
from barrierflow.experiments.linear_attention import build_linear_attention_graph
from barrierflow.verify.golden import verify_memory_plan_equivalence


def _tiny(depth):
    g = BarrierFlowGraph('probe')
    g.add_tensor(Tensor('X', shape=(depth,), bits=32, is_input=True))
    g.add_tensor(Tensor('Y', shape=(depth,), bits=32, is_output=True))
    g.add_operation(make_elementwise('e', ['X'], 'Y', depth, op_type='add', lane_options=[4]))
    g.set_schedule('e', 0, 0)
    return g


def _sequential(g):
    t = 0
    for n in g.topological_order():
        g.set_schedule(n, 0, t)
        t += g.get_operation(n).configs[0].latency
    return g


# ── the id(graph) cache-collision bug ────────────────────────────────────

def test_legality_cache_is_private_to_each_graph():
    """Two graphs must never share a memoised legality verdict.

    The caches were module-level dicts keyed on id(graph).  CPython reuses the
    address of a freed object, so a small graph's "legal" verdict could be
    served for a differently-sized graph allocated at the same address.  Making
    the store an attribute of the graph makes that structurally impossible,
    which is what this asserts -- deterministically, rather than by waiting for
    an address collision.
    """
    plan = make_bram_plan(word_width=32, physical_depth=64, banks=4)
    args = ('e', 0, 'p', ['X', 'Y'], plan, {'X': 0, 'Y': 0})

    small, large = _tiny(64), _tiny(4096)
    assert check_config_pool_legality(small, *args) is True
    assert check_config_pool_legality(large, *args) is False

    small_cache = small.__dict__['_bf_caches']['config_legality']
    large_cache = large.__dict__['_bf_caches']['config_legality']
    assert small_cache and large_cache
    assert small_cache is not large_cache
    assert set(small_cache.values()) == {True}
    assert set(large_cache.values()) == {False}


def test_legality_cache_survives_address_reuse():
    """Opportunistic check against the original failure mode.

    Bounded so the test cannot become a multi-minute address-collision hunt; it
    asserts on any reuse it happens to observe and passes quietly otherwise
    (the structural guarantee is covered above).
    """
    plan = make_bram_plan(word_width=32, physical_depth=64, banks=4)
    args = ('e', 0, 'p', ['X', 'Y'], plan, {'X': 0, 'Y': 0})

    for _ in range(200):
        small = _tiny(64)
        assert check_config_pool_legality(small, *args) is True
        addr = id(small)
        del small
        gc.collect()
        large = _tiny(4096)          # addresses now run past physical_depth=64
        if id(large) == addr:
            assert check_config_pool_legality(large, *args) is False, (
                "stale cache entry served across graphs sharing an id()"
            )
            return
        del large


def test_caches_are_owned_by_the_graph():
    g = _tiny(64)
    plan = make_bram_plan(word_width=32, physical_depth=64, banks=4)
    check_config_pool_legality(g, 'e', 0, 'p', ['X', 'Y'], plan, {'X': 0, 'Y': 0})
    assert '_bf_caches' in g.__dict__
    assert g.__dict__['_bf_caches']['config_legality']


# ── replication coherence policies ───────────────────────────────────────

def test_broadcast_on_write_admits_writes_read_only_does_not():
    ro = make_bram_plan(word_width=32, physical_depth=64, banks=2, replicas=2,
                        replication_policy=ReplicationPolicy.READ_ONLY)
    bw = make_bram_plan(word_width=32, physical_depth=64, banks=2, replicas=2,
                        replication_policy=ReplicationPolicy.BROADCAST_ON_WRITE)
    assert not ro.accepts_writes and ro.write_capacity == 0
    assert bw.accepts_writes and bw.write_capacity == 4
    assert ro.read_capacity == bw.read_capacity == 8
    # reads + R*writes <= R*ports, per bank
    assert bw.bank_service_ok(reads=2, writes=1)
    assert not bw.bank_service_ok(reads=3, writes=1)


def test_written_pool_can_be_mirrored_under_broadcast():
    """A written tensor is replicable under BROADCAST_ON_WRITE but not READ_ONLY."""
    g = _sequential(build_synthetic_fork_join(num_branches=2, work_per_branch=32,
                                              shared_tensor_size=32))
    ro = make_bram_plan(word_width=32, physical_depth=4096, banks=8, replicas=2,
                        replication_policy=ReplicationPolicy.READ_ONLY)
    bw = make_bram_plan(word_width=32, physical_depth=4096, banks=8, replicas=2,
                        replication_policy=ReplicationPolicy.BROADCAST_ON_WRITE)
    offsets = {t: 0 for t in g.tensors}
    written = ['br0_out']
    assert check_pool_realizability(g, 'p', written, ro, offsets), \
        "a READ_ONLY mirror must reject a pool that is written"
    assert not check_pool_realizability(g, 'p', written, bw, offsets), \
        "BROADCAST_ON_WRITE must accept the same written pool"


# ── replication bound is load-bearing ────────────────────────────────────

def test_replication_bound_matches_accepted_plans():
    g = _sequential(build_synthetic_fork_join(num_branches=3, work_per_branch=256,
                                              shared_tensor_size=256))
    mem = plan_memory(g, TARGETS['xc7a100t'])
    from barrierflow.analysis.port_pressure import compute_peak_demand
    for pid, plan in mem.pool_plans.items():
        tensors = [t for t, p in mem.pool_assignments.items() if p == pid]
        peak_r, _ = compute_peak_demand(g, tensors)
        bound = compute_replication_bound(peak_r, plan.banks, plan.ports_per_bank)
        assert plan.replicas >= bound or plan.replicas == 1, (
            f"{pid}: R={plan.replicas} violates the eq-27 bound {bound}"
        )


# ── G_P is a real object with real weights ───────────────────────────────

def test_pressure_graph_weights_are_capacity_overruns():
    g = build_synthetic_fork_join(num_branches=2, work_per_branch=256, shared_tensor_size=256)
    for n, op in g.operations.items():
        g.set_schedule(n, min(range(len(op.configs)), key=lambda i: op.configs[i].latency), 0)
    for n, s in compute_asap(g).items():
        g.set_schedule(n, g.get_operation(n).selected_config, s)
    tensors = list(g.tensors)
    gp = build_pressure_graph(
        g, MemoryPoolAssignment({t: 'p' for t in tensors}), pool_capacities={'p': 2},
        subset=tensors,
    )
    assert gp.number_of_edges() > 0, "overlapped branches must create port pressure"
    assert all(d['weight'] > 0 for _, _, d in gp.edges(data=True))


# ── aliasing bugs are now detectable ─────────────────────────────────────

def test_memory_plan_execution_detects_alias_clobber():
    g = _sequential(build_linear_attention_graph(N=16, Df=16, Dv=16))
    mem = plan_memory(g, TARGETS['xc7a100t'])
    assert verify_memory_plan_equivalence(g, mem), "honest plan must reproduce golden output"

    bad = copy.deepcopy(mem)
    by = {a.tensor_name: a for a in bad.alias_allocations}
    by['SV'].base_address = by['Qp'].base_address       # both live simultaneously
    assert not verify_memory_plan_equivalence(g, bad), \
        "overlapping live tensors must corrupt the result and be detected"


# ── exhaustive optimality oracle (Milestone 3) ───────────────────────────

@pytest.mark.parametrize("branches,work", [(2, 16), (2, 24), (3, 12)])
def test_backends_are_optimal_against_exhaustive_enumeration(branches, work):
    target = TARGETS['xc7a100t']
    g = build_synthetic_fork_join(num_branches=branches, work_per_branch=work,
                                  shared_tensor_size=work)
    for n, op in g.operations.items():
        g.set_schedule(n, min(range(len(op.configs)), key=lambda i: op.configs[i].latency), 0)
    for n, s in compute_asap(g).items():
        g.set_schedule(n, g.get_operation(n).selected_config, s)
    mem = plan_memory(g, target)

    ref = solve_exhaustive(g, target, mem)
    assert ref.exhausted, "oracle must finish the space for it to prove anything"
    assert ref.makespan is not None

    for backend in ("portable", "ortools"):
        r = solve_schedule_detailed(g, target, mem, timeout_s=30, backend=backend)
        if r.status == "UNAVAILABLE":
            continue
        assert r.schedule is not None
        gap, _ = optimality_gap(g, target, mem, r.objective)
        assert gap == pytest.approx(1.0), f"{backend} gap {gap} vs optimum {ref.makespan}"


# ── graph API ────────────────────────────────────────────────────────────

def test_remove_dependence_round_trip():
    g = build_synthetic_fork_join(num_branches=2, work_per_branch=32, shared_tensor_size=32)
    assert g.remove_dependence('br0', 'join_1') is True
    assert ('br0', 'join_1') not in g.edges
    assert g.remove_dependence('br0', 'join_1') is False
    g.add_dependence('br0', 'join_1')
    assert ('br0', 'join_1') in g.edges


def test_rate_model_peak_on_zero_duration():
    rm = RateModel(rate_fn=lambda c: 1.0)
    assert rm.peak(0) == 0.0


# ── new workloads are real graphs, not stubs ─────────────────────────────

def test_all_workloads_build_with_exact_access_patterns():
    from barrierflow.experiments.dense_attention import build_dense_attention_graph
    from barrierflow.experiments.nystrom_attention import build_nystrom_attention_graph
    from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph

    for g in (build_dense_attention_graph(32, 16),
              build_nystrom_attention_graph(32, 16, 8),
              build_multiquery_attention_graph(heads=2, N=32, Df=16, Dv=16)):
        assert g.num_operations >= 3, f"{g.name} is a stub"
        assert g.is_valid()
        for op in g.operations.values():
            for cfg in op.configs:
                # every external operand must carry a concrete access pattern,
                # otherwise the port checker cannot prove anything about it
                for t in op.inputs:
                    assert t in cfg.read_access, f"{g.name}:{op.name} missing read pattern for {t}"
                for t in op.outputs:
                    assert t in cfg.write_access, f"{g.name}:{op.name} missing write pattern for {t}"


def test_multiquery_exposes_head_parallelism():
    from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
    from barrierflow.analysis.dependence import are_independent
    g = build_multiquery_attention_graph(heads=3, N=32, Df=16, Dv=16)
    assert are_independent(g, 'num_0', 'num_1')
    assert are_independent(g, 'num_1', 'num_2')
    # all heads read the same SV: the shared-tensor hotspot
    assert set(g.get_tensor('SV').consumers) >= {'num_0', 'num_1', 'num_2'}
