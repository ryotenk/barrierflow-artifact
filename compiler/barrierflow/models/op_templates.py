"""Operation templates used by the BarrierFlow Python analytical core.

The key invariant in this module is that every external-memory RateModel is
constructed from the exact AccessPattern used by bank-conflict analysis.  This
prevents the scheduler and the physical-memory checker from modelling different
machines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from barrierflow.ir.operation import Operation, OpConfig, OpKind
from barrierflow.ir.access import RateModel, AccessPattern, AffineAccess, AffineAccessPattern
from barrierflow.models.cycle_model import compute_duration, estimate_overhead
from barrierflow.models.memory_library import tile_cost


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass
class GemmAccessPattern(AccessPattern):
    M: int
    N: int
    K: int
    tile_m: int
    tile_n: int
    tile_k: int
    num_tiles_m: int
    num_tiles_n: int
    num_tiles_k: int
    load_a_len: int
    load_b_len: int
    compute_len: int
    drain_len: int
    inner_loop_len: int
    outer_len: int
    total_len: int
    tensor_type: str  # A, B, C
    transpose: bool = False
    # Words between consecutive rows of this tensor in memory. Zero means "the
    # natural pitch", which is the row length. It is a separate field because a
    # layout pass may pad it: an odd pitch is what makes a transposed read
    # routable by a rotation instead of a crossbar (see solver/pitch_pad.py).
    pitch: int = 0

    def natural_pitch(self) -> int:
        if self.tensor_type == "A":
            return self.M if self.transpose else self.K
        if self.tensor_type == "B":
            return self.K if self.transpose else self.N
        return self.N

    def __post_init__(self) -> None:
        self.phase_start = 0
        self.phase_end = self.total_len
        if not self.pitch:
            self.pitch = self.natural_pitch()

    def addresses_for_local_cycle(self, relative_cycle: int, lanes: int) -> list[int]:
        if relative_cycle < 0 or relative_cycle >= self.total_len:
            return []
        outer_idx = relative_cycle // self.outer_len
        m_idx = outer_idx // self.num_tiles_n
        n_idx = outer_idx % self.num_tiles_n
        c_outer = relative_cycle % self.outer_len

        # Output tile drain follows all K tiles.
        drain_start = self.num_tiles_k * self.inner_loop_len
        if c_outer >= drain_start:
            if self.tensor_type != "C":
                return []
            c_drain = c_outer - drain_start
            if c_drain >= self.drain_len:
                return []
            base_idx = c_drain * lanes
            out: list[int] = []
            for lane in range(lanes):
                idx = base_idx + lane
                m_local, n_local = divmod(idx, self.tile_n)
                m = m_idx * self.tile_m + m_local
                n = n_idx * self.tile_n + n_local
                if m < self.M and n < self.N:
                    out.append(m * self.pitch + n)
            return out

        k_idx = c_outer // self.inner_loop_len
        c_inner = c_outer % self.inner_loop_len

        if self.tensor_type == "A":
            if c_inner >= self.load_a_len:
                return []
            base_idx = c_inner * lanes
            out: list[int] = []
            for lane in range(lanes):
                idx = base_idx + lane
                m_local, k_local = divmod(idx, self.tile_k)
                m = m_idx * self.tile_m + m_local
                k = k_idx * self.tile_k + k_local
                if m < self.M and k < self.K:
                    out.append(k * self.pitch + m if self.transpose
                               else m * self.pitch + k)
            return out

        if self.tensor_type == "B":
            if not (self.load_a_len <= c_inner < self.load_a_len + self.load_b_len):
                return []
            c_load = c_inner - self.load_a_len
            base_idx = c_load * lanes
            out: list[int] = []
            for lane in range(lanes):
                idx = base_idx + lane
                k_local, n_local = divmod(idx, self.tile_n)
                k = k_idx * self.tile_k + k_local
                n = n_idx * self.tile_n + n_local
                if k < self.K and n < self.N:
                    out.append(n * self.pitch + k if self.transpose
                               else k * self.pitch + n)
            return out

        return []


def make_matmul(
    name: str,
    input_a: str,
    input_b: str,
    output: str,
    M: int,
    N: int,
    K: int,
    bits: int = 32,
    lane_options: list[int] | None = None,
    tile_m: int | None = None,
    tile_n: int | None = None,
    tile_k: int | None = None,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> Operation:
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]
    tile_m = min(M, 32) if tile_m is None else tile_m
    tile_n = min(N, 32) if tile_n is None else tile_n
    tile_k = min(K, 32) if tile_k is None else tile_k

    ntm = _ceil_div(M, tile_m)
    ntn = _ceil_div(N, tile_n)
    ntk = _ceil_div(K, tile_k)
    configs: list[OpConfig] = []

    for lanes in lane_options:
        load_a_len = max(1, _ceil_div(tile_m * tile_k, lanes))
        load_b_len = max(1, _ceil_div(tile_k * tile_n, lanes))
        compute_len = max(1, _ceil_div(tile_m * tile_n * tile_k, lanes))
        drain_len = max(1, _ceil_div(tile_m * tile_n, lanes))
        inner_len = load_a_len + load_b_len + compute_len
        outer_len = ntk * inner_len + drain_len
        total_len = ntm * ntn * outer_len
        overhead = estimate_overhead("gemm", lanes)
        latency = total_len + overhead

        args = (
            M, N, K, tile_m, tile_n, tile_k, ntm, ntn, ntk,
            load_a_len, load_b_len, compute_len, drain_len,
            inner_len, outer_len, total_len,
        )
        a_access = GemmAccessPattern(*args, tensor_type="A", transpose=transpose_a)
        b_access = GemmAccessPattern(*args, tensor_type="B", transpose=transpose_b)
        c_access = GemmAccessPattern(*args, tensor_type="C")

        # Local caches must provide two operands per active MAC lane.  Model A/B
        # caches as TDP BRAMs cyclically banked so each bank provides two reads.
        local_banks = max(1, _ceil_div(lanes, 2))
        local_bram = (
            tile_cost(bits, tile_m * tile_k, local_banks, 1)
            + tile_cost(bits, tile_k * tile_n, local_banks, 1)
        )
        # Output-stationary accumulator tile in distributed RAM.  A 6-LUT stores
        # 64 bits in simple distributed-RAM mode; this count is also charged to LUT.
        accum_bits = tile_m * tile_n * bits
        local_lutram_luts = _ceil_div(accum_bits, 64)

        configs.append(OpConfig(
            lanes=lanes,
            latency=latency,
            dsp=lanes,
            lut=lanes * bits * 2,
            ff=lanes * bits * 2,
            local_bram=local_bram,
            local_lutram=local_lutram_luts,
            read_rate={
                input_a: RateModel.from_access_pattern(a_access, lanes, latency),
                input_b: RateModel.from_access_pattern(b_access, lanes, latency),
            },
            write_rate={output: RateModel.from_access_pattern(c_access, lanes, latency)},
            read_access={input_a: a_access, input_b: b_access},
            write_access={output: c_access},
            overhead=overhead,
            pipeline_latency=lanes,
        ))

    return Operation(
        name=name,
        kind=OpKind.GEMM.value,
        inputs=[input_a, input_b],
        outputs=[output],
        configs=configs,
        metadata={
            "M": M, "N": N, "K": K,
            "transpose_a": transpose_a, "transpose_b": transpose_b,
            "tile_m": tile_m, "tile_n": tile_n, "tile_k": tile_k,
            "local_storage": "banked_tdp_A_B_plus_lutram_accumulator",
        },
    )


def make_reduce_sum(
    name: str,
    input_t: str,
    output: str,
    N: int,
    D: int,
    axis: int,
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> Operation:
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]

    access_in = AffineAccess(base=0, strides=(D, 1), extents=(N, D))
    if axis == 0:
        access_out = AffineAccess(base=0, strides=(0, 1), extents=(N, D))
    else:
        access_out = AffineAccess(base=0, strides=(1, 0), extents=(N, D))

    def input_indices(c: int, lanes: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        base = c * lanes
        for lane in range(lanes):
            idx = base + lane
            if idx < N * D:
                out.append((idx // D, idx % D))
        return out

    def output_indices(c: int, lanes: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        base = c * lanes
        output_elements = D if axis == 0 else N
        for lane in range(lanes):
            idx = base + lane
            if idx >= output_elements:
                continue
            out.append((N - 1, idx) if axis == 0 else (idx, D - 1))
        return out

    configs: list[OpConfig] = []
    for lanes in lane_options:
        compute_phase = max(1, _ceil_div(N * D, lanes))
        drain_phase = max(1, _ceil_div(D if axis == 0 else N, lanes))
        pipeline_latency = lanes
        drain_start = compute_phase + pipeline_latency
        overhead = estimate_overhead("reduce", lanes)
        latency = drain_start + drain_phase + overhead
        r_acc = AffineAccessPattern(access_in, input_indices, 0, compute_phase)
        w_acc = AffineAccessPattern(access_out, output_indices, drain_start, drain_start + drain_phase)
        configs.append(OpConfig(
            lanes=lanes,
            latency=latency,
            dsp=0,
            lut=lanes * bits,
            ff=lanes * bits,
            read_rate={input_t: RateModel.from_access_pattern(r_acc, lanes, latency)},
            write_rate={output: RateModel.from_access_pattern(w_acc, lanes, latency)},
            read_access={input_t: r_acc},
            write_access={output: w_acc},
            overhead=overhead,
            pipeline_latency=pipeline_latency,
        ))

    return Operation(
        name=name,
        kind=OpKind.REDUCE_SUM.value,
        inputs=[input_t],
        outputs=[output],
        configs=configs,
        metadata={"axis": axis, "N": N, "D": D},
    )


def make_elementwise(
    name: str,
    inputs: list[str],
    output: str,
    num_elements: int,
    op_type: str = "mul",
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> Operation:
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]
    access_1d = AffineAccess(base=0, strides=(1,), extents=(num_elements,))

    def indices(c: int, lanes: int) -> list[tuple[int]]:
        base = c * lanes
        return [(idx,) for idx in range(base, min(base + lanes, num_elements))]

    configs: list[OpConfig] = []
    for lanes in lane_options:
        compute_phase = max(1, _ceil_div(num_elements, lanes))
        pipeline_latency = lanes
        overhead = estimate_overhead("ewise", lanes)
        latency = compute_phase + pipeline_latency + overhead
        r_access = {
            inp: AffineAccessPattern(access_1d, indices, 0, compute_phase)
            for inp in inputs
        }
        w_access = {
            output: AffineAccessPattern(access_1d, indices, pipeline_latency, pipeline_latency + compute_phase)
        }
        configs.append(OpConfig(
            lanes=lanes,
            latency=latency,
            dsp=lanes if op_type == "mul" else 0,
            lut=lanes * bits,
            ff=lanes * bits,
            read_rate={inp: RateModel.from_access_pattern(pat, lanes, latency) for inp, pat in r_access.items()},
            write_rate={output: RateModel.from_access_pattern(w_access[output], lanes, latency)},
            read_access=r_access,
            write_access=w_access,
            overhead=overhead,
            pipeline_latency=pipeline_latency,
        ))
    return Operation(
        name=name, kind=OpKind.EWISE.value, inputs=list(inputs), outputs=[output],
        configs=configs, metadata={"subtype": op_type},
    )


def make_broadcast_elementwise(
    name: str,
    inputs: list[str],
    broadcast_inputs: list[str],
    output: str,
    outer_dim: int,
    inner_dim: int,
    op_type: str = "mul",
    bits: int = 32,
    lane_options: list[int] | None = None,
) -> Operation:
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]
    num_elements = outer_dim * inner_dim
    access_2d = AffineAccess(base=0, strides=(1,), extents=(num_elements,))
    access_b = AffineAccess(base=0, strides=(1,), extents=(outer_dim,))

    def flat_indices(c: int, lanes: int) -> list[tuple[int]]:
        base = c * lanes
        return [(idx,) for idx in range(base, min(base + lanes, num_elements))]

    def broadcast_indices(c: int, lanes: int) -> list[tuple[int]]:
        base = c * lanes
        # One physical request per distinct outer index touched this cycle.
        outers = sorted({idx // inner_dim for idx in range(base, min(base + lanes, num_elements))})
        return [(o,) for o in outers]

    configs: list[OpConfig] = []
    for lanes in lane_options:
        compute_phase = max(1, _ceil_div(num_elements, lanes))
        pipeline_latency = lanes
        overhead = estimate_overhead("ewise", lanes)
        latency = compute_phase + pipeline_latency + overhead
        r_access: dict[str, AccessPattern] = {}
        for inp in inputs:
            r_access[inp] = AffineAccessPattern(access_2d, flat_indices, 0, compute_phase)
        for inp in broadcast_inputs:
            r_access[inp] = AffineAccessPattern(access_b, broadcast_indices, 0, compute_phase)
        w_access = {
            output: AffineAccessPattern(access_2d, flat_indices, pipeline_latency, pipeline_latency + compute_phase)
        }
        configs.append(OpConfig(
            lanes=lanes,
            latency=latency,
            dsp=lanes if op_type == "mul" else 0,
            # Small explicit fanout cost for broadcast operands.
            lut=lanes * bits + max(0, lanes - 1) * len(broadcast_inputs),
            ff=lanes * bits + len(broadcast_inputs) * bits,
            read_rate={inp: RateModel.from_access_pattern(pat, lanes, latency) for inp, pat in r_access.items()},
            write_rate={output: RateModel.from_access_pattern(w_access[output], lanes, latency)},
            read_access=r_access,
            write_access=w_access,
            overhead=overhead,
            pipeline_latency=pipeline_latency,
        ))
    return Operation(
        name=name, kind=OpKind.EWISE.value,
        inputs=list(inputs) + list(broadcast_inputs), outputs=[output], configs=configs,
        metadata={
            "subtype": op_type, "broadcast": True,
            "outer_dim": outer_dim, "inner_dim": inner_dim,
            "broadcast_inputs": list(broadcast_inputs),
        },
    )


def make_copy(name: str, input_t: str, output: str, num_elements: int, bits: int = 32,
              lane_options: list[int] | None = None) -> Operation:
    """A width-configurable copy engine.

    Copy latency is not an annotation -- for copy-after-produce replication
    (§13.1) it lands on the schedule and can sit on the critical path, so the
    optimizer must be able to trade lanes against fill time the same way it does
    for any other operation.
    """
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]
    access = AffineAccess(base=0, strides=(1,), extents=(num_elements,))

    def idx(c: int, lanes: int) -> list[tuple[int]]:
        base = c * lanes
        return [(i,) for i in range(base, min(base + lanes, num_elements))]

    configs: list[OpConfig] = []
    for lanes in lane_options:
        overhead = estimate_overhead("copy", lanes)
        compute_phase = max(1, _ceil_div(num_elements, lanes))
        latency = compute_phase + 1 + overhead
        r = AffineAccessPattern(access, idx, 0, compute_phase)
        w = AffineAccessPattern(access, idx, 1, 1 + compute_phase)
        configs.append(OpConfig(
            lanes=lanes, latency=latency, dsp=0, lut=lanes * 4, ff=lanes * bits,
            read_rate={input_t: RateModel.from_access_pattern(r, lanes, latency)},
            write_rate={output: RateModel.from_access_pattern(w, lanes, latency)},
            read_access={input_t: r}, write_access={output: w},
            overhead=overhead, pipeline_latency=1,
        ))
    return Operation(name=name, kind=OpKind.COPY.value, inputs=[input_t], outputs=[output],
                     configs=configs, metadata={"subtype": "copy"})


def make_reciprocal(name: str, input_t: str, output: str, num_elements: int, bits: int = 32,
                    lane_options: list[int] | None = None) -> Operation:
    return make_elementwise(name, [input_t], output, num_elements, "reciprocal", bits, lane_options)


def make_exp(name: str, input_t: str, output: str, num_elements: int, bits: int = 32,
             lane_options: list[int] | None = None) -> Operation:
    return make_elementwise(name, [input_t], output, num_elements, "exp", bits, lane_options)


def make_softmax(name: str, input_scores: str, output: str, N: int, D: int,
                 bits: int = 32, lane_options: list[int] | None = None) -> Operation:
    """Conservative compound softmax macro-op (not used by current freeze tests)."""
    if lane_options is None:
        lane_options = [1, 2, 4, 8, 16]
    configs: list[OpConfig] = []
    work = 3 * N * D
    for lanes in lane_options:
        overhead = estimate_overhead("ewise", lanes) + estimate_overhead("reduce", lanes)
        latency = compute_duration(work, lanes, overhead)
        configs.append(OpConfig(
            lanes=lanes, latency=latency, dsp=lanes * 2,
            lut=lanes * bits * 4, ff=lanes * bits * 4,
            read_rate={input_scores: RateModel.constant(float(lanes))},
            write_rate={output: RateModel.constant(max(1.0, lanes / 3.0))},
            overhead=overhead, pipeline_latency=lanes,
        ))
    return Operation(name=name, kind=OpKind.SOFTMAX.value, inputs=[input_scores], outputs=[output], configs=configs)
