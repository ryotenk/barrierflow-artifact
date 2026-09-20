"""Streaming (§14) and copy-after-produce replication (§13.1)."""
import pytest

from barrierflow.models.resource_model import TARGETS
from barrierflow.solver.optimize import optimize, optimize_with_streaming
from barrierflow.solver.stream_convert import apply_streaming, resize_fifos
from barrierflow.solver.copy_replication import (
    apply_copy_after_produce, can_copy_replicate,
)
from barrierflow.analysis.streaming import (
    stream_candidates, is_stream_compatible, scheduled_fifo_depth, fifo_cost,
)
from barrierflow.analysis.critical_path import compute_asap
from barrierflow.verify.golden import (
    verify_fifo_occupancy, verify_physical_memory_mapping, simulate_memory_plan,
)
from barrierflow.backend.schedule_json import emit_schedule_json, validate_schedule_json
from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join
from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
from barrierflow.experiments.linear_attention import build_linear_attention_graph

TARGET = TARGETS["xc7a100t"]


# ── streaming ────────────────────────────────────────────────────────────

def test_stream_rejects_reordering_and_rereads():
    # N=128 with 32x32 tiles gives a genuinely multi-tile GEMM; at a size where
    # the whole product is one tile the drain *is* flat and streaming is legal,
    # so the reordering case has to be provoked with real tiling.
    g = build_linear_attention_graph(N=128, Df=64, Dv=64)

    # `num` is written in tiled C-drain order and read flat by `out`.
    ok, why = is_stream_compatible(g, "num", "out", "num")
    assert not ok and "order" in why, why

    # SV is re-read across output tiles by its consumer.
    ok, why = is_stream_compatible(g, "kv", "num", "SV")
    assert not ok and "re-read" in why, why

    # A primary input must stay materialized.
    ok, why = is_stream_compatible(g, "kv", "num", "Kp")
    assert not ok

    # Of this graph's seven edges exactly one survives both gates: `den -> inv`,
    # a rate-matched elementwise consumer of a GEMM whose output is a column
    # vector. Everything else is rejected by tiling order, re-reads, or being a
    # primary tensor.
    legal = {c.tensor for c in stream_candidates(g)}
    assert legal == {"den"}, legal
    assert {c.tensor for c in apply_streaming(g)} == {"den"}


def test_single_tile_gemm_drain_is_stream_compatible():
    """The converse of the above: no tiling means no reordering."""
    g = build_linear_attention_graph(N=32, Df=16, Dv=16)
    ok, why = is_stream_compatible(g, "num", "out", "num")
    assert ok, why


def test_streaming_relaxes_precedence_and_removes_the_buffer():
    g = build_synthetic_fork_join(2, 4096, 4096)
    applied = apply_streaming(g)
    assert applied, "the elementwise chain must be convertible"
    for c in applied:
        assert g.is_stream_edge(c.producer, c.consumer)
        assert g.is_streamed(c.tensor)
        # eq 65 is a start-to-start bound, strictly weaker than s_v >= f_u
        assert c.offset < min(x.latency for x in g.get_operation(c.producer).configs)
    # A streamed tensor is not materialized, so it must hold no pool.
    r = optimize(g, TARGET, max_iterations=10, timeout_s=60, solver_backend="ortools")
    pooled = set(r.memory_plan.pool_assignments)
    assert pooled.isdisjoint(set(g.streamed_tensors))


def test_streaming_beats_materialization_on_a_pipelineable_chain():
    base = build_synthetic_fork_join(3, 4096, 4096)
    rb = optimize(base, TARGET, max_iterations=10, timeout_s=60, solver_backend="ortools")

    rs, g, applied = optimize_with_streaming(
        build_synthetic_fork_join, TARGET, solver_backend="ortools", timeout_s=60,
        num_branches=3, work_per_branch=4096, shared_tensor_size=4096)

    assert applied, "the elementwise chain must be worth pipelining"
    assert rs.makespan < rb.makespan, "pipelining the chain must shorten it"
    assert rs.resource_usage.bram < rb.resource_usage.bram, "buffers must disappear"
    assert not verify_fifo_occupancy(g)


def test_pinning_a_streamed_region_can_cost_more_than_it_saves():
    """Why streaming is priced globally rather than accepted per edge.

    In linear attention the one convertible edge is `den -> inv`.  Pinning
    those operations to the widest rate fixes their local BRAM and DSP, and at
    N=128 that pushes the design over the device budget -- so the makespan the
    materialized design achieves is no longer affordable, and lanes have to be
    given up elsewhere.  The per-edge benefit test cannot see this, which is
    exactly why ``optimize_with_streaming`` prices every rate including "do not
    stream".
    """
    from barrierflow.models.resource_model import compute_resource_usage, check_budget
    from barrierflow.solver.memory_planner import plan_memory

    g = build_linear_attention_graph(N=128, Df=64, Dv=64)
    applied = apply_streaming(g, lanes=16)
    assert {c.tensor for c in applied} == {"den"}
    # Pinning really did remove the lane freedom of both endpoints.
    assert [c.lanes for c in g.get_operation("den").configs] == [16]
    assert [c.lanes for c in g.get_operation("inv").configs] == [16]

    # Hold the fastest schedule and show the pinned design no longer fits.
    for name, op in g.operations.items():
        g.set_schedule(name, min(range(len(op.configs)),
                                 key=lambda i: op.configs[i].latency), 0)
    for name, start in compute_asap(g).items():
        g.set_schedule(name, g.get_operation(name).selected_config, start)
    mem = plan_memory(g, TARGET)
    ok, violations = check_budget(compute_resource_usage(g, mem), TARGET)
    assert not ok and any("BRAM" in v for v in violations), violations


@pytest.mark.parametrize("branches", [2, 3, 4])
def test_fifos_are_sized_for_the_schedule_actually_chosen(branches):
    """A consumer delayed by another predecessor lets the producer run ahead."""
    g = build_synthetic_fork_join(branches, 4096, 4096)
    assert apply_streaming(g)
    r = optimize(g, TARGET, max_iterations=10, timeout_s=60, solver_backend="ortools")
    assert not verify_fifo_occupancy(g), "FIFO depths must hold under the final schedule"
    for tensor, plan in g.streamed_tensors.items():
        assert plan.fifo_depth >= scheduled_fifo_depth(g, tensor)


def test_undersized_fifo_is_detected():
    g = build_synthetic_fork_join(2, 4096, 4096)
    apply_streaming(g)
    optimize(g, TARGET, max_iterations=10, timeout_s=60, solver_backend="ortools")
    assert not verify_fifo_occupancy(g)
    for plan in g.streamed_tensors.values():
        plan.fifo_depth = 1
    problems = verify_fifo_occupancy(g)
    assert problems and problems[0].kind == "overflow"


def test_streamed_design_still_emits_and_validates():
    g = build_synthetic_fork_join(3, 4096, 4096)
    apply_streaming(g)
    r = optimize(g, TARGET, max_iterations=10, timeout_s=60, solver_backend="ortools")
    data = emit_schedule_json(g, r.memory_plan, TARGET, solver_status=r.solver_status)
    assert validate_schedule_json(data) == []
    assert data["fifos"], "streamed edges must appear in the emitted design"
    assert any(dep["streamed"] for dep in data["dependencies"])
    assert verify_physical_memory_mapping(g, r.memory_plan)
    assert not simulate_memory_plan(g, r.memory_plan)


def test_fifo_cost_uses_lutram_for_shallow_and_bram_for_deep():
    assert fifo_cost(4, 32) == (0, 2)          # 128 bits -> distributed RAM
    bram, luts = fifo_cost(4096, 32)           # 128 Kb -> block RAM
    assert bram > 0 and luts == 0


# ── copy-after-produce ───────────────────────────────────────────────────

def test_copy_replication_preconditions():
    g = build_multiquery_attention_graph(heads=3, N=32, Df=16, Dv=16)
    assert can_copy_replicate(g, "SV")[0]
    # a primary input has no producer to copy from
    assert not can_copy_replicate(g, "Kp")[0]
    # a single-consumer tensor gains nothing
    assert not can_copy_replicate(g, "num0")[0]
    with pytest.raises(ValueError):
        apply_copy_after_produce(g, "Kp", replicas=2)


def test_copy_latency_enters_the_schedule_as_an_operation():
    """§13.1 remark: the copy must be scheduled, not annotated."""
    g = build_multiquery_attention_graph(heads=3, N=64, Df=32, Dv=32)
    before = g.num_operations
    rep = apply_copy_after_produce(g, "SV", replicas=2)
    assert g.num_operations == before + 1
    assert g.is_valid()
    assert rep.mirrors and rep.copy_ops and rep.moved_consumers

    r = optimize(g, TARGETS["xc7a200t"], max_iterations=10, timeout_s=60,
                 solver_backend="ortools")
    for op_name in rep.copy_ops:
        entry = g.get_schedule_entry(op_name)
        assert entry.finish > entry.start, "the copy must occupy real cycles"
    # coherence: every moved consumer starts after the copy that fills its mirror
    for consumer, mirror in rep.moved_consumers.items():
        copy_op = rep.copy_ops[rep.mirrors.index(mirror)]
        assert g.get_schedule_entry(consumer).start >= g.get_schedule_entry(copy_op).finish
    assert verify_physical_memory_mapping(g, r.memory_plan)
    assert not simulate_memory_plan(g, r.memory_plan)


def test_copy_replication_spreads_consumers_across_the_copies():
    g = build_multiquery_attention_graph(heads=3, N=32, Df=16, Dv=16)
    original = list(g.get_tensor("SV").consumers)
    rep = apply_copy_after_produce(g, "SV", replicas=3)

    # The copy operations themselves now read SV, so its consumer list does not
    # simply shrink; what must hold is that the *original* readers were split.
    remaining = [c for c in g.get_tensor("SV").consumers if c in original]
    assert len(remaining) < len(original), "some readers must have moved"
    assert set(remaining) | set(rep.moved_consumers) == set(original)

    for mirror in rep.mirrors:
        assert g.get_tensor(mirror).consumers, f"{mirror} has no reader"

    # Every original reader ends up reading exactly one copy of the tensor.
    for consumer in original:
        op = g.get_operation(consumer)
        assert len([t for t in op.inputs if t.startswith("SV")]) == 1


# ── request routing (§24.5, after synthesis round v0) ────────────────────

def test_routing_picks_rotation_for_a_single_unit_stride_reader():
    """A pool whose only reader walks it in lane order needs just a rotation."""
    from barrierflow.analysis.routing import pool_routing_mode, ROUTE_ROTATE
    from barrierflow.ir.graph import BarrierFlowGraph
    from barrierflow.ir.tensor import Tensor
    from barrierflow.models.op_templates import make_elementwise

    g = BarrierFlowGraph("single_reader")
    g.add_tensor(Tensor("X", shape=(256,), bits=32, is_input=True))
    g.add_tensor(Tensor("Y", shape=(256,), bits=32, is_output=True))
    g.add_operation(make_elementwise("e", ["X"], "Y", 256, op_type="add", lane_options=[8]))
    g.set_schedule("e", 0, 0)

    # X is read by one operation, one lane-ordered element per lane per cycle.
    assert pool_routing_mode(g, ["X"], 8, {"X": 0}) == ROUTE_ROTATE


def test_two_tensors_in_one_cycle_are_two_runs_not_one():
    """Even without a shared tensor, a pool touched twice in a cycle needs the
    crossbar: two contiguous runs at unrelated alias offsets are not one run."""
    from barrierflow.analysis.routing import pool_routing_mode, ROUTE_CROSSBAR
    from barrierflow.solver.memory_planner import plan_memory, get_alias_offsets

    g = build_synthetic_fork_join(2, 512, 512)
    t = 0
    for n in g.topological_order():
        g.set_schedule(n, 0, t)
        t += g.get_operation(n).configs[0].latency
    mem = plan_memory(g, TARGET)
    offsets = get_alias_offsets(mem.alias_allocations)
    # join_1 reads br0_out and br1_out in the same cycle; they share a pool.
    pid = mem.pool_assignments["br0_out"]
    if mem.pool_assignments["br1_out"] == pid and mem.pool_plans[pid].banks > 1:
        ts = [x for x, p in mem.pool_assignments.items() if p == pid]
        assert pool_routing_mode(g, ts, mem.pool_plans[pid].banks, offsets) == ROUTE_CROSSBAR


def test_shared_tensor_hotspot_forces_the_general_crossbar():
    """Two operations reading one pool concurrently are not a single run.

    This is the case the whole project is about, and it is exactly the case the
    cheap router cannot serve -- so the routing network is part of the price of
    port-realizable overlap, not an implementation detail.
    """
    from barrierflow.analysis.routing import pool_routing_mode, ROUTE_CROSSBAR
    from barrierflow.solver.memory_planner import plan_memory, get_alias_offsets
    from barrierflow.analysis.critical_path import compute_asap

    g = build_linear_attention_graph(N=64, Df=32, Dv=32)
    for n, op in g.operations.items():
        g.set_schedule(n, min(range(len(op.configs)), key=lambda i: op.configs[i].latency), 0)
    for n, s in compute_asap(g).items():
        g.set_schedule(n, g.get_operation(n).selected_config, s)

    mem = plan_memory(g, TARGET)
    offsets = get_alias_offsets(mem.alias_allocations)
    kp_pool = mem.pool_assignments["Kp"]
    ts = [x for x, p in mem.pool_assignments.items() if p == kp_pool]
    plan = mem.pool_plans[kp_pool]
    if plan.banks > 1 and len(g.get_tensor("Kp").consumers) > 1:
        assert pool_routing_mode(g, ts, plan.banks, offsets) == ROUTE_CROSSBAR


def test_rotation_is_much_cheaper_and_the_plan_records_which():
    from barrierflow.models.memory_library import interconnect_lut_cost, make_bram_plan
    x = interconnect_lut_cost(16, 1, 2, 32, 32, 20672, routing="crossbar")
    o = interconnect_lut_cost(16, 1, 2, 32, 32, 20672, routing="rotate")
    assert o * 4 < x, f"rotation should be far cheaper: {o} vs {x}"
    p = make_bram_plan(word_width=32, physical_depth=1024, banks=8, nreq=8, routing="rotate")
    assert p.routing == "rotate"
    assert p.lut < make_bram_plan(word_width=32, physical_depth=1024, banks=8,
                                  nreq=8, routing="crossbar").lut


# ── constant-stride routing (§24.5, after synthesis round v2) ────────────
#
# The rotation router assumed unit stride. What actually makes a cheap network
# possible is weaker: the bank *offsets between lanes* must be fixed at compile
# time, with only the base moving at runtime. A constant stride gives exactly
# that, so the network is a fixed permutation in front of the same rotation --
# and a fixed permutation is wiring. These tests pin down where the property
# holds and, just as importantly, where it does not.

def _strided_reader(stride: int, lanes: int, cycles: int, depth: int,
                    name: str = "s"):
    """A graph whose single operation reads X at a constant address stride."""
    from barrierflow.ir.access import (AffineAccess, AffineAccessPattern,
                                       RateModel)
    from barrierflow.ir.graph import BarrierFlowGraph
    from barrierflow.ir.operation import OpConfig, Operation
    from barrierflow.ir.tensor import Tensor

    g = BarrierFlowGraph(f"strided_{stride}")
    g.add_tensor(Tensor("X", shape=(depth,), bits=32, is_input=True))
    g.add_tensor(Tensor("Y", shape=(cycles,), bits=32, is_output=True))

    access = AffineAccess(base=0, strides=(stride,), extents=(depth // stride,))
    pattern = AffineAccessPattern(
        access=access,
        # Cycle c reads lanes c*lanes .. c*lanes+lanes-1 of the strided walk.
        cycle_to_indices=lambda c, ln: [(c * ln + i,) for i in range(ln)],
        phase_start=0, phase_end=cycles,
    )
    cfg = OpConfig(
        lanes=lanes, latency=cycles,
        read_rate={"X": RateModel.constant(float(lanes))},
        write_rate={"Y": RateModel.constant(1.0)},
        read_access={"X": pattern},
    )
    g.add_operation(Operation(name=name, kind="elementwise",
                              inputs=["X"], outputs=["Y"], configs=[cfg]))
    g.set_schedule(name, 0, 0)
    return g


def test_odd_stride_is_routed_by_permutation_not_a_crossbar():
    """stride 3 into 8 banks: gcd is 1, so every lane reaches its own bank."""
    from barrierflow.analysis.routing import routing_plan, ROUTE_STRIDE

    g = _strided_reader(stride=3, lanes=8, cycles=4, depth=512)
    plan = routing_plan(g, ["X"], 8, {"X": 0})
    assert plan.mode == ROUTE_STRIDE
    assert plan.strides[0] == 3
    assert plan.runs == 1


def test_a_padded_pitch_turns_a_transposed_read_into_a_rotation():
    """The point of padding: stride 65 into 16 banks is stride 1 in bank space.

    A transpose at a power-of-two pitch is the worst case -- 64 mod 16 is 0, so
    every lane hits one bank. Padding the pitch by a single word makes the
    stride odd, and 65 mod 16 == 1 makes it not merely routable but the plain
    rotation, with no permutation at all.
    """
    from barrierflow.analysis.routing import routing_plan, ROUTE_ROTATE, ROUTE_CROSSBAR

    unpadded = _strided_reader(stride=64, lanes=8, cycles=4, depth=4096)
    assert routing_plan(unpadded, ["X"], 16, {"X": 0}).mode == ROUTE_CROSSBAR

    padded = _strided_reader(stride=65, lanes=8, cycles=4, depth=4160)
    plan = routing_plan(padded, ["X"], 16, {"X": 0})
    assert plan.mode == ROUTE_ROTATE
    assert plan.strides[0] == 1


def _shared_reader(sources: int, lanes: int, depth: int):
    """One tensor read by ``sources`` operations in the same cycle.

    This is the shape no transformation reached for a long time: each reader's
    lane vector is a fine progression on its own, but there are more of them
    than one memory has run windows.
    """
    from barrierflow.ir.access import (AffineAccess, AffineAccessPattern,
                                       RateModel)
    from barrierflow.ir.graph import BarrierFlowGraph
    from barrierflow.ir.operation import OpConfig, Operation
    from barrierflow.ir.tensor import Tensor

    g = BarrierFlowGraph("shared")
    g.add_tensor(Tensor("X", shape=(depth,), bits=32, is_input=True))
    for k in range(sources):
        g.add_tensor(Tensor(f"Y{k}", shape=(1,), bits=32, is_output=True))
        access = AffineAccess(base=0, strides=(1,), extents=(depth,))
        pattern = AffineAccessPattern(
            access=access,
            # Each reader walks its own contiguous window, so every source is a
            # unit-stride progression and they are all live at once.
            cycle_to_indices=(lambda base:
                              lambda c, ln: [(base + i,) for i in range(ln)])(k * lanes),
            phase_start=0, phase_end=1,
        )
        cfg = OpConfig(
            lanes=lanes, latency=1,
            read_rate={"X": RateModel.constant(float(lanes))},
            write_rate={f"Y{k}": RateModel.constant(1.0)},
            read_access={"X": pattern},
        )
        g.add_operation(Operation(name=f"r{k}", kind="elementwise",
                                  inputs=["X"], outputs=[f"Y{k}"], configs=[cfg]))
        g.set_schedule(f"r{k}", 0, 0)
    return g


def test_more_sources_than_run_windows_needs_mirrors_to_route_structurally():
    """Four readers, two run windows: one memory cannot, two mirrors can.

    Dealt by bank-hit rank the four readers interleave and nothing is a
    progression any more, so a single pool needs a crossbar however many
    mirrors it has. Dealt by *source* -- replica r wired to slots
    [r*2*banks, (r+1)*2*banks) -- each replica sees whole lane vectors.
    """
    from barrierflow.analysis.routing import (routing_plan, ROUTE_CROSSBAR,
                                              ROUTE_ROTATE)

    g = _shared_reader(sources=4, lanes=4, depth=256)

    # One replica: four co-active sources, two windows. No way through.
    assert routing_plan(g, ["X"], 4, {"X": 0}, replicas=1).mode == ROUTE_CROSSBAR

    # Two replicas: four windows, and the plan must say so explicitly.
    plan = routing_plan(g, ["X"], 4, {"X": 0}, replicas=2)
    assert plan.mode == ROUTE_ROTATE
    assert plan.deal_static is True
    assert plan.replicas == 2
    # The RTL wires replica r to its own window pair, so the pool must provide
    # the whole rectangle -- a slot the hardware lacks is a dropped request.
    assert plan.slots == 2 * 4 * 2


def test_co_active_sources_all_conflict_not_just_pairs():
    """Regression: raising the co-active cap must not empty the conflict graph.

    Conflicts were recorded only when exactly two sources were live, which was
    equivalent to recording every pair *only* because more than two returned
    the crossbar immediately. Once replicas raised that cap, a cycle with four
    live sources recorded no conflicts at all, and the two-colouring happily
    coloured a clique -- reporting a plain rotation for traffic that needs
    mirrors, with nreq past the slots the router has.
    """
    from barrierflow.analysis.routing import routing_plan

    g = _shared_reader(sources=4, lanes=4, depth=256)
    # With enough replicas to be tempting, the answer must still be the dealt
    # plan and never an ordinary two-window rotation.
    for reps in (2, 4):
        plan = routing_plan(g, ["X"], 4, {"X": 0}, replicas=reps)
        if plan.is_structured:
            assert plan.deal_static, (
                f"replicas={reps}: four co-active sources cannot share two "
                f"run windows")
            assert plan.slots <= 2 * 4 * reps


def test_even_stride_is_a_banking_problem_not_a_routing_one():
    """No permutation network separates lanes that share a bank by construction."""
    from barrierflow.analysis.routing import routing_plan, ROUTE_CROSSBAR

    # stride 2 into 8 banks: gcd 2, so the 8 lanes reach only 4 distinct banks.
    g = _strided_reader(stride=2, lanes=8, cycles=4, depth=512)
    assert routing_plan(g, ["X"], 8, {"X": 0}).mode == ROUTE_CROSSBAR


def test_xor_fold_breaks_the_progression_the_stride_router_needs():
    """xor_fold folds quotient bits back in, so bank(a + k*S) is not an AP.

    This is the exact condition the RTL's pattern_violation asserts, and the
    Verilator bench holds the hardware to the same line: with BANK_FN=xor_fold
    and STRIDE=3 the router refuses the set rather than mis-serving it.
    """
    from barrierflow.analysis.routing import routing_plan, ROUTE_CROSSBAR, ROUTE_STRIDE

    g = _strided_reader(stride=3, lanes=8, cycles=4, depth=512)
    assert routing_plan(g, ["X"], 8, {"X": 0}, "cyclic_mod").mode == ROUTE_STRIDE
    assert routing_plan(g, ["X"], 8, {"X": 0}, "xor_fold").mode == ROUTE_CROSSBAR


def test_stride_survives_the_round_trip_into_the_emitted_rtl():
    """A stride the analysis proved has to reach the hardware parameter."""
    from barrierflow.analysis.routing import routing_plan
    from barrierflow.backend.rtl_emit import strides_of, ROUTING_CODE
    from barrierflow.models.memory_library import make_bram_plan

    g = _strided_reader(stride=3, lanes=8, cycles=4, depth=512)
    route = routing_plan(g, ["X"], 8, {"X": 0})
    plan = make_bram_plan(word_width=32, physical_depth=512, banks=8, nreq=8,
                          routing=route.mode, runs=route.runs,
                          strides=route.strides)
    assert plan.strides == (3, 1)
    mem = {"routing": plan.routing, "runs": plan.runs,
           "strides": list(plan.strides)}
    assert strides_of(mem) == (3, 1)
    assert ROUTING_CODE[plan.routing] == 2      # bf_pkg::BF_ROUTE_STRIDE


def test_stride_routing_is_costed_as_a_rotation():
    """A constant permutation is wiring, so it must not carry a price.

    This is a prediction the v3 calibration sweep is built to falsify: the
    stride points pair one-for-one with rotate points at the same geometry.
    """
    from barrierflow.models.memory_library import interconnect_lut_cost

    for banks, nreq in ((4, 4), (8, 8), (16, 16)):
        rot = interconnect_lut_cost(banks, 1, 2, nreq, 32, 4096, routing="rotate")
        std = interconnect_lut_cost(banks, 1, 2, nreq, 32, 4096, routing="stride")
        xbar = interconnect_lut_cost(banks, 1, 2, nreq, 32, 4096, routing="crossbar")
        assert std == rot
        assert std < xbar


# ── row-pitch padding (§24.5, after synthesis round v2) ──────────────────
#
# The v2 numbers said the whole memory fabric of linear attention was one
# tensor: Kp, read transposed at a pitch of 64 into 16 banks, where 64 mod 16
# is 0 and every lane lands in the same bank. No router fixes that. The pitch
# does: 65 is odd, so the stride is invertible, and 65 mod 16 == 1 makes it the
# plain rotation. One word per row buys back a crossbar.

def test_padding_makes_a_transposed_gemm_read_routable():
    from barrierflow.analysis.routing import routing_plan, ROUTE_CROSSBAR, ROUTE_ROTATE
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.solver.pitch_pad import pad_row_pitch, row_pitch

    def scheduled(pad: bool):
        g = build_linear_attention_graph(lane_options=[8])
        if pad:
            assert pad_row_pitch(g, "Kp")
        t = 0
        for n in g.topological_order():
            g.set_schedule(n, 0, t)
            t += g.get_operation(n).configs[0].latency
        return g

    plain = scheduled(False)
    assert row_pitch(plain, "Kp") == 64
    assert routing_plan(plain, ["Kp"], 16, {"Kp": 0}).mode == ROUTE_CROSSBAR

    padded = scheduled(True)
    assert row_pitch(padded, "Kp") == 65
    assert routing_plan(padded, ["Kp"], 16, {"Kp": 0}).mode == ROUTE_ROTATE
    # One word per row, and not one more.
    assert padded.get_tensor("Kp").depth == plain.get_tensor("Kp").depth + 128


def test_padding_moves_every_reader_of_the_tensor_together():
    """Two operations read Kp under different pattern classes; both must move.

    kv reads it as a transposed GEMM operand and ksum walks it row-major. They
    address the same bytes, so a pitch change that reached only one of them
    would leave the two disagreeing about where the data is -- silently.
    """
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.models.op_templates import GemmAccessPattern
    from barrierflow.solver.pitch_pad import pad_row_pitch, _pattern_pitch

    g = build_linear_attention_graph(lane_options=[8])
    kv_pat = g.get_operation("kv").configs[0].read_access["Kp"]
    ksum_pat = g.get_operation("ksum").configs[0].read_access["Kp"]
    assert isinstance(kv_pat, GemmAccessPattern)
    assert not isinstance(ksum_pat, GemmAccessPattern)
    assert _pattern_pitch(kv_pat) == _pattern_pitch(ksum_pat) == 64

    pad_row_pitch(g, "Kp")
    assert _pattern_pitch(g.get_operation("kv").configs[0].read_access["Kp"]) == 65
    assert _pattern_pitch(g.get_operation("ksum").configs[0].read_access["Kp"]) == 65

    # Row r of the padded layout starts at r*65 under both readers.
    kv_addrs = g.get_operation("kv").configs[0].read_access["Kp"].addresses_at(0, 8)
    assert kv_addrs[:4] == [0, 65, 130, 195]


def test_padding_declines_when_it_cannot_help():
    """An odd pitch is already invertible, so there is nothing to buy."""
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.solver.pitch_pad import padding_would_help, pad_row_pitch

    g = build_linear_attention_graph(lane_options=[8])
    assert padding_would_help(g, "Kp", 16)
    pad_row_pitch(g, "Kp")
    assert not padding_would_help(g, "Kp", 16)
    # A single bank has no distribution to fix either.
    assert not padding_would_help(g, "Kp", 1)


def test_padding_leaves_the_logical_tensor_alone():
    """Only the footprint moves; the element count is what golden reasons about."""
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.solver.pitch_pad import pad_row_pitch

    g = build_linear_attention_graph(lane_options=[8])
    before = g.get_tensor("Kp").num_elements
    pad_row_pitch(g, "Kp")
    assert g.get_tensor("Kp").num_elements == before
    assert g.get_tensor("Kp").shape == (128, 64)
    assert g.get_tensor("Kp").depth > before


def test_a_padded_design_still_computes_the_right_answer():
    """Padding moves every address in the pool; the data must still be right.

    This is the check that matters for a layout transformation. The routing
    argument is about cost, but a pitch change rewrites where every element of
    Kp lives, and both of its readers address it independently. Replaying the
    schedule against the planned physical memory is what catches a rewrite that
    reached one reader and not the other.
    """
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.models.resource_model import TARGETS
    from barrierflow.solver.memory_planner import plan_memory
    from barrierflow.solver.pitch_pad import pad_row_pitch
    from barrierflow.verify.golden import verify_memory_plan_equivalence

    g = build_linear_attention_graph(lane_options=[8])
    assert pad_row_pitch(g, "Kp")
    t = 0
    for n in g.topological_order():
        g.set_schedule(n, 0, t)
        t += g.get_operation(n).configs[0].latency

    mem = plan_memory(g, TARGETS["xc7a100t"])
    assert mem.is_feasible
    assert verify_physical_memory_mapping(g, mem)
    assert verify_memory_plan_equivalence(g, mem)


def test_padding_and_splitting_make_the_16_lane_design_buildable():
    """The point of the whole round, stated as a test.

    Three synthesis rounds reported linear attention at 16 lanes as
    unbuildable on an XC7A100T -- 116,661 LUTs against a 63,400 budget, all of
    it request routing. Padding Kp's pitch and giving the broadcast scalar its
    own pool leaves the schedule untouched and the routing structured.
    """
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.models.resource_model import TARGETS
    from barrierflow.solver.optimize import optimize_with_streaming

    target = TARGETS["xc7a100t"]
    res, graph, _applied = optimize_with_streaming(
        build_linear_attention_graph, target, lane_options=[1, 2, 4, 8, 16])

    assert res.converged, "the 16-lane design must now be legal"
    assert res.resource_usage.lut <= target.lut_max
    assert res.resource_usage.bram <= target.bram_max
    # Every pool routes structurally; none falls back to the crossbar.
    assert all(p.routing != "crossbar" for p in res.memory_plan.pool_plans.values())
    assert verify_physical_memory_mapping(graph, res.memory_plan)


def test_pad_candidates_do_not_depend_on_which_design_won_first():
    """The structural pad set is the same however the portfolio got here.

    The plan-directed set can only nominate tensors the winning design happened
    to put in a crossbar pool, so it changes with the winner. That is not
    hypothetical: on Nystrom two orders padded different tensor sets, and the
    plan-directed one missed a legal 6,898-cycle design -- 1.66x faster than
    what was returned, inside every budget of the part. The structural set
    depends only on the graph, which is what makes the portfolio's answer
    independent of the order it explored.
    """
    from barrierflow.models.memory_library import MAX_BANKS
    from barrierflow.experiments.nystrom_attention import build_nystrom_attention_graph
    from barrierflow.solver.pitch_pad import padding_would_help

    def structural(g):
        return tuple(t for t in g.tensors if padding_would_help(g, t, MAX_BANKS))

    a = structural(build_nystrom_attention_graph())
    assert a, "Nystrom has tensors whose pitch shares a factor with the bank count"

    # Same answer from a graph that has been scheduled differently.
    g = build_nystrom_attention_graph()
    t = 0
    for n in g.topological_order():
        g.set_schedule(n, 0, t)
        t += g.get_operation(n).configs[0].latency
    assert structural(g) == a

    # And it is a superset of what any one plan would nominate, since a plan can
    # only point at tensors that landed in one of its crossbar pools.
    from barrierflow.models.resource_model import TARGETS
    from barrierflow.solver.memory_planner import plan_memory
    from barrierflow.solver.pitch_pad import pad_candidates
    mem = plan_memory(g, TARGETS["xc7a100t"])
    assert set(pad_candidates(g, mem)) <= set(a)


def test_padding_is_not_tied_to_the_streaming_choice():
    """Nystrom: the fast design needs padding and *no* streaming.

    Row-pitch padding used to inherit whichever streaming choice had won the
    earlier portfolio rounds. Streaming pins rates to make a FIFO legal;
    padding changes which memory plan is cheapest, and the two interact, so a
    pass that carried the streaming choice forward could not reach a design
    that wants padding without it. On Nystrom that cost 1.66x -- 11,467 cycles
    returned against a legal 6,898-cycle design inside every budget.
    """
    from barrierflow.analysis.port_pressure import check_pool_realizability
    from barrierflow.experiments.nystrom_attention import build_nystrom_attention_graph
    from barrierflow.models.resource_model import TARGETS, check_budget
    from barrierflow.solver.memory_planner import get_alias_offsets
    from barrierflow.solver.optimize import optimize_with_streaming

    target = TARGETS["xc7a100t"]
    res, graph, _applied = optimize_with_streaming(
        build_nystrom_attention_graph, target)

    # The parallel-ideal bound for this graph. Reaching it is the point.
    assert res.makespan == 6898, f"expected the ideal bound, got {res.makespan}"
    assert res.converged

    ok, why = check_budget(res.resource_usage, target)
    assert ok, f"the design must fit the real part: {why}"

    mem = res.memory_plan
    offsets = get_alias_offsets(mem.alias_allocations)
    for pid, plan in mem.pool_plans.items():
        tensors = [t for t, p in mem.pool_assignments.items() if p == pid]
        assert not check_pool_realizability(graph, pid, tensors, plan, offsets)


def test_one_bank_pool_needing_many_slots_is_not_given_a_structured_router():
    """A structured router has 2*banks request slots, so one bank means two.

    When replication rather than banking supplies the bandwidth, a single-bank
    pool can still see many concurrent requests -- Nystrom's `Ktil` pool is
    B=1, R=4, nreq=8. Routing it structurally would have packed only slots 0
    and 1 and dropped the other six; the RTL flags that as a pattern violation
    rather than mis-serving it, but the design would simply not work. With one
    bank the general path is a two-way select and costs nothing, so this is
    free to get right.
    """
    from barrierflow.analysis.routing import (routing_plan, ROUTE_CROSSBAR,
                                              ROUTE_ROTATE)
    from barrierflow.ir.access import AffineAccess, AffineAccessPattern, RateModel
    from barrierflow.ir.graph import BarrierFlowGraph
    from barrierflow.ir.operation import OpConfig, Operation
    from barrierflow.ir.tensor import Tensor

    def pool_with(lanes: int):
        g = BarrierFlowGraph(f"wide{lanes}")
        g.add_tensor(Tensor("X", shape=(256,), bits=32, is_input=True))
        g.add_tensor(Tensor("Y", shape=(8,), bits=32, is_output=True))
        pat = AffineAccessPattern(
            access=AffineAccess(base=0, strides=(1,), extents=(256,)),
            cycle_to_indices=lambda c, ln: [(c * ln + i,) for i in range(ln)],
            phase_start=0, phase_end=8)
        g.add_operation(Operation(
            name="r", kind="elementwise", inputs=["X"], outputs=["Y"],
            configs=[OpConfig(lanes=lanes, latency=8,
                              read_rate={"X": RateModel.constant(float(lanes))},
                              write_rate={"Y": RateModel.constant(1.0)},
                              read_access={"X": pat})]))
        g.set_schedule("r", 0, 0)
        return g

    # Two concurrent requests fit the two slots one bank provides.
    assert routing_plan(pool_with(2), ["X"], 1, {"X": 0}).mode == ROUTE_ROTATE
    # Eight do not, and must fall back rather than be silently truncated.
    assert routing_plan(pool_with(8), ["X"], 1, {"X": 0}).mode == ROUTE_CROSSBAR
