from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph


@dataclass
class FPGATarget:
    name: str
    dsp_max: int
    lut_max: int
    ff_max: int
    bram_max: int
    # Optional separate distributed-RAM budget. 0 means it is accounted only
    # against the LUT budget and is not checked as an independent hard limit.
    lutram_max: int
    clock_ns: float


@dataclass
class ResourceUsage:
    dsp: int = 0
    lut: int = 0
    ff: int = 0
    bram: int = 0
    # Number of LUT primitives used as distributed RAM (informational unless
    # target.lutram_max > 0). These LUTs are also included in ``lut``.
    lutram: int = 0

    def __add__(self, other: "ResourceUsage") -> "ResourceUsage":
        return ResourceUsage(
            self.dsp + other.dsp,
            self.lut + other.lut,
            self.ff + other.ff,
            self.bram + other.bram,
            self.lutram + other.lutram,
        )


# Published device capacities (AMD 7-series data sheets).  BRAM is counted in
# 36Kb tiles; `lutram_max=0` means distributed RAM is charged only against the
# LUT budget rather than being checked as an independent hard limit.
TARGETS = {
    "xc7a100t": FPGATarget(
        name="xc7a100t",
        dsp_max=240,
        lut_max=63400,
        ff_max=126800,
        bram_max=135,
        lutram_max=0,
        clock_ns=10.0,
    ),
    "xc7z020": FPGATarget(
        name="xc7z020",
        dsp_max=220,
        lut_max=53200,
        ff_max=106400,
        bram_max=140,
        lutram_max=0,
        clock_ns=10.0,
    ),
    "xc7a200t": FPGATarget(
        name="xc7a200t",
        dsp_max=740,
        lut_max=133800,
        ff_max=269200,
        bram_max=365,
        lutram_max=0,
        clock_ns=10.0,
    ),
}


def compute_resource_models(lanes: int, word_width: int) -> dict[str, int]:
    """Simple compute-resource estimate for arithmetic lanes."""
    return {
        "dsp": lanes,
        "lut": word_width * 2 * lanes + 32,
        "ff": word_width * 2 * lanes + 32,
    }


def compute_resource_usage(graph: "BarrierFlowGraph", memory_result) -> ResourceUsage:
    """Compute full physical resource usage.

    Memory pools are counted once.  Selected operation configurations add
    arithmetic resources plus explicitly modelled local tile-storage resources.
    ``OpConfig.local_lutram`` is measured in LUT primitives and therefore counts
    toward both the informational LUTRAM field and the global LUT budget.
    """
    usage = ResourceUsage()

    if memory_result:
        for plan in memory_result.pool_plans.values():
            usage.bram += int(plan.bram)
            usage.lut += int(plan.lut)
            # MemoryPlan.lutram_words is retained for compatibility; its LUT
            # implementation cost is represented by plan.lut.

    for op in graph.operations.values():
        if op.selected_config is None:
            continue
        cfg = op.configs[op.selected_config]
        usage.dsp += int(cfg.dsp)
        usage.lut += int(cfg.lut) + int(cfg.local_lutram)
        usage.ff += int(cfg.ff)
        usage.bram += int(cfg.local_bram)
        usage.lutram += int(cfg.local_lutram)

    # Streamed tensors (§14) hold no pool; they cost a FIFO instead.
    for plan in getattr(graph, "streamed_tensors", {}).values():
        if plan is None:
            continue
        from barrierflow.analysis.streaming import fifo_cost
        bram, luts = fifo_cost(plan.fifo_depth, plan.word_width)
        usage.bram += bram
        usage.lut += luts
        usage.lutram += luts

    return usage


def check_budget(usage: ResourceUsage, target: FPGATarget) -> tuple[bool, list[str]]:
    violations: list[str] = []
    if usage.dsp > target.dsp_max:
        violations.append(f"DSP: {usage.dsp} > {target.dsp_max}")
    if usage.lut > target.lut_max:
        violations.append(f"LUT: {usage.lut} > {target.lut_max}")
    if usage.ff > target.ff_max:
        violations.append(f"FF: {usage.ff} > {target.ff_max}")
    if usage.bram > target.bram_max:
        violations.append(f"BRAM: {usage.bram} > {target.bram_max}")
    if target.lutram_max > 0 and usage.lutram > target.lutram_max:
        violations.append(f"LUTRAM: {usage.lutram} > {target.lutram_max}")
    return not violations, violations
