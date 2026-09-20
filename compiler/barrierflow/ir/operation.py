"""Operation and configuration types for BarrierFlow IR.

Implements OpConfig and Operation data classes per Listing 3 (§23.3).

References:
    - §7.2: Operation configurations C_o
    - §7.3: Duration model tau_o(c) = ceil(W_o / p_o) + delta_o  (eq 11)
    - §23.3 (Listing 3): OpConfig and Operation class specifications
    - Table 1: p_o (lanes), tau_o (duration), d^cmp_o (compute demand),
               r_o/w_o (read/write rates), l_o (pipeline latency)
    - Table 4: Microinstruction opcodes
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from barrierflow.ir.access import RateModel, AccessPattern


class OpKind(Enum):
    """Operation types supported by the BarrierFlow accelerator.

    Corresponds to the microinstruction opcode field (Table 4):
    GEMM, GEMV, REDUCE, EWISE, COPY, RECIP, EXP, BARRIER.
    """

    GEMM = "gemm"
    GEMV = "gemv"
    MATMUL = "matmul"      # alias for GEMM
    REDUCE = "reduce"
    REDUCE_SUM = "reduce_sum"
    EWISE = "ewise"
    COPY = "copy"
    RECIP = "recip"
    EXP = "exp"
    TRANSPOSE = "transpose"
    LINEAR_NORMALIZE = "linear_normalize"
    SOFTMAX = "softmax"
    BARRIER = "barrier"     # synchronization pseudo-op


@dataclass
class OpConfig:
    """A hardware configuration for an operation.

    Per §7.2: "C_o is the finite set of hardware configurations for o."
    Each configuration specifies lane count, resulting latency, and
    resource costs. The read/write rates are per-tensor dictionaries
    mapping tensor names to RateModel instances.

    Maps to formal notation (Table 1):
        - lanes = p_o
        - latency = tau_o (duration in cycles)
        - dsp, lut, ff = d^cmp_o (compute resource demand)
        - read_rate = r_o,t (per-tensor read rate)
        - write_rate = w_o,t (per-tensor write rate)
        - first_read = first access offset per tensor
        - last_read = last access offset per tensor

    Attributes:
        lanes: Number of parallel processing lanes (p_o).
        latency: Total execution duration in cycles (tau_o).
        dsp: DSP multiplier count.
        lut: LUT count.
        ff: Flip-flop count.
        read_rate: Per-tensor read rate models {tensor_name: RateModel}.
        write_rate: Per-tensor write rate models {tensor_name: RateModel}.
        first_read: Per-tensor first-read cycle offset from start.
            Used for tight lifetime bounds (§7.5, eq 17).
        last_read: Per-tensor last-read cycle offset from start.
            Used for tight lifetime bounds (§7.5, eq 18).
        pipeline_latency: Internal pipeline depth (l_o). Affects
            read-latency constraint (§17.3, constraint E).
        overhead: Fill/drain and control overhead delta_o.
    """

    lanes: int
    latency: int
    dsp: int = 0
    lut: int = 0
    ff: int = 0
    local_bram: int = 0
    local_lutram: int = 0
    read_rate: dict[str, RateModel] = field(default_factory=dict)
    write_rate: dict[str, RateModel] = field(default_factory=dict)
    read_access: dict[str, AccessPattern] = field(default_factory=dict)
    write_access: dict[str, AccessPattern] = field(default_factory=dict)
    first_read: dict[str, int] = field(default_factory=dict)
    last_read: dict[str, int] = field(default_factory=dict)
    pipeline_latency: int = 1
    overhead: int = 0

    def read_rate_for(self, tensor_name: str) -> RateModel:
        """Get the read rate model for a specific tensor.

        Returns a zero-rate model if the tensor is not read.
        """
        return self.read_rate.get(tensor_name, RateModel.constant(0.0))

    def write_rate_for(self, tensor_name: str) -> RateModel:
        """Get the write rate model for a specific tensor.

        Returns a zero-rate model if the tensor is not written.
        """
        return self.write_rate.get(tensor_name, RateModel.constant(0.0))

    def first_read_for(self, tensor_name: str) -> int:
        """First non-zero read cycle for a tensor."""
        return self.read_rate_for(tensor_name).first_nonzero(self.latency)

    def last_read_for(self, tensor_name: str) -> int:
        """Exclusive end cycle of the last non-zero read for a tensor."""
        return self.read_rate_for(tensor_name).last_nonzero_exclusive(self.latency)

    def first_write_for(self, tensor_name: str) -> int:
        """First non-zero write cycle for a tensor."""
        return self.write_rate_for(tensor_name).first_nonzero(self.latency)

    def last_write_for(self, tensor_name: str) -> int:
        """Exclusive end cycle of the last non-zero write for a tensor."""
        return self.write_rate_for(tensor_name).last_nonzero_exclusive(self.latency)

    def peak_read_rate(self, tensor_name: str) -> float:
        """Peak read rate for a tensor over the operation's duration."""
        model = self.read_rate_for(tensor_name)
        return model.peak(self.latency)

    def peak_write_rate(self, tensor_name: str) -> float:
        """Peak write rate for a tensor over the operation's duration."""
        model = self.write_rate_for(tensor_name)
        return model.peak(self.latency)

    def total_reads(self, tensor_name: str) -> float:
        """Total read accesses for a tensor across the full execution."""
        model = self.read_rate_for(tensor_name)
        return sum(model.at(t) for t in range(self.latency))

    def total_writes(self, tensor_name: str) -> float:
        """Total write accesses for a tensor across the full execution."""
        model = self.write_rate_for(tensor_name)
        return sum(model.at(t) for t in range(self.latency))

    @property
    def resource_vector(self) -> tuple[int, int, int]:
        """(DSP, LUT, FF) resource tuple for Pareto comparison."""
        return (self.dsp, self.lut, self.ff)

    def dominates(self, other: OpConfig) -> bool:
        """True if self Pareto-dominates other (§19.1).

        Self dominates other iff:
            tau(self) <= tau(other) AND C(self) <= C(other)
        with at least one strict inequality.
        """
        if self.latency > other.latency:
            return False
        if self.dsp > other.dsp or self.lut > other.lut or self.ff > other.ff:
            return False
        return (
            self.latency < other.latency
            or self.dsp < other.dsp
            or self.lut < other.lut
            or self.ff < other.ff
        )


@dataclass
class Operation:
    """A macro-operation in the BarrierFlow dataflow graph.

    Per §23.3 (Listing 3): operations represent macro-kernels such as
    GEMM, GEMV, reduction, elementwise map, etc. Each operation has
    multiple candidate configurations (lane counts, tiling strategies).

    Assumption 1.2: "Scheduling decisions are made at the granularity
    of macro-operations (a whole GEMM, a whole reduction), not individual
    scalar instructions."

    Attributes:
        name: Unique operation identifier.
        kind: Operation type (OpKind enum value or string).
        inputs: Names of input tensors.
        outputs: Names of output tensors.
        configs: List of candidate hardware configurations.
        selected_config: Index of the chosen configuration after
            optimization, or None if not yet decided.
        engine: Target compute engine index (Table 4).
    """

    name: str
    kind: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    configs: list[OpConfig] = field(default_factory=list)
    selected_config: int | None = None
    engine: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def config(self) -> OpConfig:
        """The currently selected configuration.

        Raises:
            ValueError: If no configuration has been selected.
        """
        if self.selected_config is None:
            raise ValueError(
                f"Operation '{self.name}' has no selected configuration. "
                f"Run the optimizer or select a config manually."
            )
        return self.configs[self.selected_config]

    @property
    def all_tensors(self) -> list[str]:
        """All tensor names (inputs + outputs)."""
        return self.inputs + self.outputs

    @property
    def pareto_configs(self) -> list[OpConfig]:
        """Pareto-optimal configurations (§19.1).

        Returns configs where no other config dominates:
        C_o^pareto = {c : not exists c' s.t. tau(c') <= tau(c)
                      AND C(c') <= C(c)}.
        """
        pareto: list[OpConfig] = []
        for c in self.configs:
            if not any(other.dominates(c) for other in self.configs if other is not c):
                pareto.append(c)
        return pareto

    def fastest_config(self) -> OpConfig:
        """Return the configuration with minimum latency."""
        if not self.configs:
            raise ValueError(f"Operation '{self.name}' has no configurations")
        return min(self.configs, key=lambda c: c.latency)

    def cheapest_config(self) -> OpConfig:
        """Return the configuration with minimum resource cost."""
        if not self.configs:
            raise ValueError(f"Operation '{self.name}' has no configurations")
        return min(
            self.configs,
            key=lambda c: (c.dsp, c.lut, c.ff),
        )

    @staticmethod
    def compute_latency(work: int, lanes: int, overhead: int = 0) -> int:
        """Compute operation duration per eq 11.

        tau_o(c) = ceil(W_o / p_o) + delta_o

        Args:
            work: Total work W_o (e.g., number of MAC operations).
            lanes: Number of parallel lanes p_o.
            overhead: Pipeline fill/drain overhead delta_o.

        Returns:
            Duration in cycles.
        """
        return math.ceil(work / lanes) + overhead

    def __repr__(self) -> str:
        n_configs = len(self.configs)
        return (
            f"Operation({self.name}, kind={self.kind}, "
            f"inputs={self.inputs}, outputs={self.outputs}, "
            f"configs={n_configs})"
        )
