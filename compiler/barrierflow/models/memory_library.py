from __future__ import annotations
import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from barrierflow.ir.tensor import Tensor


# Bank counts the planner enumerates. Powers of two only: cyclic modulo is then
# a bit select rather than a divider, which is what keeps pi_t free in hardware.
BANK_OPTIONS = (1, 2, 4, 8, 16)
MAX_BANKS = max(BANK_OPTIONS)


class ReplicationPolicy(Enum):
    READ_ONLY = "read_only"
    BROADCAST_ON_WRITE = "broadcast_on_write"
    COPY_AFTER_PRODUCE = "copy_after_produce"


@dataclass
class MemoryPlan:
    memory_class: str
    banks: int
    replicas: int
    pool_policy: str
    replication_policy: ReplicationPolicy | None
    read_latency: int
    bram: int
    lutram_words: int
    lut: int
    # Explicit physical-layout metadata. Defaults preserve existing call sites.
    word_width: int = 0
    physical_depth: int = 0
    bank_function: str = "cyclic_mod"
    # "crossbar" (general, O(banks*nreq) muxes), "rotate" (unit-stride runs,
    # O(log banks) stages) or "stride" (constant-stride runs: the same rotation
    # behind a fixed permutation, which is wiring). Chosen by analysis/routing.
    routing: str = "crossbar"
    # Independent runs the router must place per cycle. One rotation is
    # instantiated per bank port regardless, so 2 costs what 1 does -- measured,
    # not assumed: v2 synthesis put the ratio at 1.000/1.001/1.000.
    runs: int = 1
    # Bank-space stride wired into each run window (``stride`` routing). Always
    # odd, because an even stride is not invertible mod a power-of-two bank
    # count and no permutation reaches every bank.
    strides: tuple[int, int] = (1, 1)
    # Deal reads to replicas by source rather than by bank-hit rank, wiring
    # replica r to slots [r*2*banks, (r+1)*2*banks). Lets a pool read by more
    # sources than one memory has run windows still route structurally; see
    # bf_pool.sv's DEAL_STATIC and analysis/routing.py's _deal_by_source.
    deal_static: bool = False

    @property
    def ports_per_bank(self) -> int:
        return 2 if self.memory_class == "bram_tdp" else 1

    @property
    def read_capacity(self) -> int:
        """Aggregate reads servable per cycle. Every replica answers reads."""
        return self.banks * self.ports_per_bank * self.replicas

    @property
    def write_capacity(self) -> int:
        """Aggregate writes servable per cycle.

        Replication never multiplies write bandwidth: under READ_ONLY a
        replicated pool takes no writes at all, and under BROADCAST_ON_WRITE
        one logical write occupies the same bank+port in *every* replica, so
        the ceiling stays banks x ports_per_bank.
        """
        if self.replicas > 1 and self.replication_policy is ReplicationPolicy.READ_ONLY:
            return 0
        return self.banks * self.ports_per_bank

    @property
    def accepts_writes(self) -> bool:
        """False only for READ_ONLY mirrors, which have no coherence mechanism."""
        return not (self.replicas > 1
                    and self.replication_policy is ReplicationPolicy.READ_ONLY)

    def bank_service_ok(self, reads: int, writes: int) -> bool:
        """Per-bank admission test for one cycle (eq 37 generalised to replicas).

        A read may be answered by any single replica, so R replicas supply
        ``R * ports_per_bank`` read slots in a bank.  A broadcast write must
        land in the same bank of every replica, so it consumes one slot in each
        -- costing ``R`` slots in total.  Hence:

            reads + replicas * writes  <=  replicas * ports_per_bank

        For an unreplicated pool this degenerates to reads + writes <= ports.
        """
        if writes and not self.accepts_writes:
            return False
        r = self.replicas if self.replicas > 1 else 1
        return reads + r * writes <= r * self.ports_per_bank

    def bank_depths(self) -> list[int]:
        """Allocated local depth of each bank for the selected mapping.

        Both cyclic and xor-fold use ``local_addr = physical_addr // B``.
        For an incomplete final quotient row, xor-fold permutes which banks
        receive that extra word, so the per-bank depth ordering must follow the
        same permutation even though the *total* BRAM tile cost is unchanged.
        """
        if self.banks <= 0:
            return []
        q, rem = divmod(max(0, self.physical_depth), self.banks)
        depths = [q for _ in range(self.banks)]
        if rem == 0:
            return depths
        if self.bank_function == "xor_fold" and self.banks > 1:
            logb = int(math.log2(self.banks))
            mask = self.banks - 1
            q_low = q & mask
            for low in range(rem):
                bank = (low ^ q_low) & mask
                depths[bank] += 1
        else:
            for bank in range(rem):
                depths[bank] += 1
        return depths


def bank_index(plan: MemoryPlan, physical_addr: int) -> int:
    """Map a physical word address to a bank according to the selected bank function."""
    if plan.banks <= 1:
        return 0
    if plan.bank_function == "xor_fold":
        # For power-of-two B, xor quotient bits into the low bank bits.
        logb = int(math.log2(plan.banks))
        mask = plan.banks - 1
        return ((physical_addr & mask) ^ ((physical_addr >> logb) & mask)) & mask
    return physical_addr % plan.banks

def local_bank_address(plan: MemoryPlan, physical_addr: int) -> int:
    """Local bank address paired with ``bank_index``. Both supported mappings use quotient."""
    return physical_addr // max(1, plan.banks)

def best_bram_geometry(word_width: int, mode: str = "bram_tdp") -> tuple[int, int]:
    """Best legal Xilinx 36Kb BRAM geometry for a requested word width."""
    geometries = [
        (1, 32768),
        (2, 16384),
        (4, 8192),
        (9, 4096),
        (18, 2048),
        (36, 1024),
    ]
    if mode == "bram_sdp":
        geometries.append((72, 512))
    for config_width, config_depth in geometries:
        if config_width >= word_width:
            return config_width, config_depth
    return (72, 512) if mode == "bram_sdp" else (36, 1024)


def tile_cost(word_width: int, depth: int, banks: int, replicas: int, mode: str = "bram_tdp") -> int:
    """Exact BRAM36 tile count for cyclic depth partitioning.

    Banking partitions storage; replication duplicates the banked structure.
    Uneven depths are costed bank-by-bank.
    """
    if mode not in ("bram_tdp", "bram_sdp") or depth <= 0:
        return 0
    if banks <= 0 or replicas <= 0:
        raise ValueError("banks and replicas must be positive")

    config_width, config_depth = best_bram_geometry(word_width, mode)
    width_tiles = math.ceil(word_width / config_width)
    q, rem = divmod(depth, banks)
    total = 0
    for b in range(banks):
        bank_depth = q + (1 if b < rem else 0)
        if bank_depth == 0:
            continue
        total += width_tiles * math.ceil(bank_depth / config_depth)
    return total * replicas


# ---------------------------------------------------------------------------
# Interconnect cost, fitted to Vivado 2024.1 synthesis. Round v8, 166
# out-of-context points on xc7a100tcsg324-1, sweeping
#   banks in {1,2,4,8,16} x replicas in {1,2,4} x nreq in {2,4,8,16,32}
#   x depth in {1024,4096,16384} x width in {16,32,64} x runs in {1,2}
# for all three routers. Raw data:
#   results/router_sweep/topology_check_calibration.json
#
# The block RAMs infer zero LUTs, so a pool's entire fabric cost is its router;
# round v0 costed that as `banks * 32`, which was 89x under and made unbuildable
# designs look feasible.
#
#     rotate/stride:  LUT = A * b^B * P^Q * r^R * w^W * n^(I*ln r)
#     crossbar:       LUT = A * b^B * n^(N + I*ln r) * r^R * w^W
#
#         P = min(2, ceil(nreq / banks))   -- live rotation networks
#
# TWO TERMS CARRY THE PHYSICS, AND BOTH WERE FOUND BY READING THE RTL RATHER
# THAN BY SEARCHING FORMS.
#
# 1. The rotation router's cost is not set by the request count. bf_banked_mem
#    always writes two barrel networks, but packs port p from slots p*BANKS+k,
#    and ties the input to zero when that index is past NREQ -- so a pool with
#    nreq <= banks constant-folds the second network away entirely. The
#    calibration data shows exactly that shape at 16 banks:
#
#      nreq      2     4     8    16    32
#      LUT     971  1294  1717  1770  3450
#
#    A plateau at nreq = banks, then a clean doubling at 2*banks. Fitting a
#    plain n^N through that gave n^0.494, which under-predicts the doubling and
#    over-predicts the plateau; the designs disagreed with the sweep by 40% in
#    opposite directions at the two sizes, which is what exposed it. Regressing
#    on P instead gives P^1.037 -- one network per live port, linear, which is
#    what the generate loop builds. `runs` is deliberately absent: three
#    geometries measured at both runs=1 and runs=2 came back within 6 LUTs
#    (1.00x), because RUNS only chooses where a rotation amount comes from.
#
#    The crossbar keeps n^N. Its mux really does select over all NREQ slots, and
#    substituting P there makes the fit worse (15.3% -> 15.7%).
#
# 2. The nreq x replicas interaction. Round v6 made bf_pool's rank conditional
#    on REPLICAS > 1, so a single-replica pool pays no per-slot popcount and a
#    replicated one still does. That is not a power of r -- it is r changing how
#    the cost scales with nreq:
#
#      effective nreq exponent      r=1      r=2      r=4
#        rotate                    0.000    0.453    0.907
#        crossbar                  0.910    1.223    1.537
#
#    At r = 1 the rotation's cost is independent of the request count altogether,
#    which is the whole point of a structured router.
#
# Accuracy, fit set: rotate median 8.1% (p90 30.3%), crossbar median 15.3%
# (p90 30.4%). Held out on the five 16-bank pools from three designs, none of
# which appear in any fit set:
#
#   linear     pool_0   b16 n32   3,538 predicted / 3,636 measured    -2.7%
#   nystrom    pool_0   b16 n32   3,538 / 3,508                       +0.9%
#   multiquery pool_0   b16 n32   3,538 / 3,572                       -0.9%
#   nystrom    pool_1   b16 n16   1,724 / 1,752                       -1.6%
#   multiquery pool_1   b16 n16   1,724 / 1,791                       -3.7%
#
# Held-out median 1.6%, worst 3.7% -- against 18.7% and 33.6% for the v8 form
# on the same points.
XBAR_A, XBAR_B, XBAR_N, XBAR_R, XBAR_W, XBAR_I = 8.209, 1.015, 0.910, -0.189, 0.559, 0.452
ROT_A,  ROT_B,  ROT_P,  ROT_R,  ROT_W,  ROT_I  = 5.344, 1.296, 1.037, -0.601, 0.630, 0.654

# Both fits are *central* estimates, and this number decides whether a design is
# declared to fit -- the dangerous direction is under-prediction, because a
# too-low answer accepts an unbuildable design where a too-high one merely
# refuses a buildable one. So legality is decided on an upper bound: the p95 of
# measured/predicted over the sweep, applied by default. Pass alpha to scale it;
# alpha = 1/margin recovers the central estimate the figures above describe.
#
# The two margins differ for the same reason the reproducibility constants below
# do: the rotation is simply a more predictable circuit.
ROTATE_LUT_MARGIN   = 1.28   # p95 of measured/predicted, 77 rotate points
CROSSBAR_LUT_MARGIN = 1.40   # p95 over 89 crossbar points
LUT_SAFETY_MARGIN   = CROSSBAR_LUT_MARGIN   # back-compat alias; the worse of the two

# Depth was swept over a 16x range and had no monotonic effect on either
# router, so it carries no term.
#
# What that sweep revealed is a hard limit on how good any model of the
# crossbar can be, and round v3 replicated it independently and by a second
# mechanism:
#
#   * across configurations differing *only* in depth, crossbar LUTs vary
#     36-41% and not monotonically; the rotation varies 4-5%.
#   * between v2 and v3 the harness's address generator changed -- logic
#     *outside* the pool. Vivado is deterministic (81 of 155 shared points came
#     back byte-identical), so the points that moved measure sensitivity to
#     surrounding logic: crossbar moved by up to 17.6%, rotate by up to 2.4%.
#
# Two mechanisms, two rounds, same conclusion: the general crossbar's
# synthesized cost is unstable at the tens-of-percent level under changes that
# should not matter, and the rotation network is stable to a few percent. The
# structured router is not merely cheaper, it is an order of magnitude more
# *predictable* -- which, for a compiler whose job is deciding whether a design
# fits, matters as much as the mean.
CROSSBAR_REPRODUCIBILITY = 0.41   # worst spread over v2+v3, same design
ROTATE_REPRODUCIBILITY = 0.05

# Width is now measured, not extrapolated: the v8 sweep covers 16, 32 and 64-bit
# words. Both routers come out near w^0.6 rather than the linear scaling a
# payload-bits argument would predict, because part of each router is the
# address and enable decode, which does not widen with the data.
CALIBRATION_WORD_WIDTH = 32   # the width the designs use; no longer a limit


def interconnect_lut_cost(banks: int, replicas: int, ports_per_bank: int,
                          nreq: int, word_width: int, physical_depth: int,
                          alpha: float = 1.0, routing: str = "crossbar",
                          deal_static: bool = False) -> int:
    """LUTs for the request-routing network around a banked/replicated pool.

    This is the term round v0 showed was missing: the block RAMs themselves
    infer zero LUTs, so a pool's entire fabric cost is its router.  The old
    ``banks * 32`` was 89x under and made unbuildable designs look feasible.

    Returns a conservative *upper* estimate by default: the fitted forms are
    central fits, and this number decides whether a design is declared to fit,
    where under-prediction is the dangerous direction.  The margin is the p95 of
    measured/predicted for the router in question -- 1.28 rotate, 1.40 crossbar.
    ``alpha`` scales it; pass the reciprocal to recover the central estimate the
    accuracy figures above describe.

    ``ports_per_bank`` and ``physical_depth`` are accepted for call
    compatibility; the fitted form does not use them.  Depth was swept over a
    16x range with no monotonic effect, and it changes only the local address
    width, which is a small part of the payload.
    """
    n = max(1, int(nreq))
    b = max(1, int(banks))
    r = max(1, int(replicas))
    w = max(1, int(word_width))

    # Static per-source dealing builds something the fitted replica term does
    # not describe. That term was measured on the shared arrangement, where one
    # rank feeds every mirror; under static dealing bf_pool wires each replica
    # to its own window pair and instantiates R *independent* single-replica
    # routers, each 2*banks wide, with no rank at all. So the honest cost is R
    # times the r=1 model rather than a fitted power of R -- and the r=1 rotate
    # model is the best-validated thing here, 3.7% worst case on five held-out
    # design pools.
    if deal_static and r > 1:
        return int(r * interconnect_lut_cost(b, 1, ports_per_bank, 2 * b, w,
                                             physical_depth, alpha, routing))

    # The nreq exponent depends on the replica count: bf_pool only ranks -- a
    # popcount per request slot -- when it has replicas to deal reads to, so a
    # single-replica pool pays a rotation's cost and nothing more.  See the
    # table above; this is the term that took held-out error from 45% to 19%.
    ln_r = math.log(r)
    # "stride" is the same barrel network with a constant permutation in front
    # of it, and a constant permutation is wiring, so it is costed as rotate.
    # Round v8 tested that on five geometries measured both ways: stride came
    # out 1.1-1.8% above rotate, so the equality holds to within a couple of
    # percent and is not merely an assumption.
    if routing in ("rotate", "stride") and b > 1:
        # Live rotation networks. bf_banked_mem writes two and ties port 1's
        # inputs off when nreq <= banks, so the second one folds away.
        ports = min(2, math.ceil(n / b))
        raw = (ROT_A * b**ROT_B * ports**ROT_P * r**ROT_R * w**ROT_W
               * n**(ROT_I * ln_r))
        margin = ROTATE_LUT_MARGIN
    else:
        raw = XBAR_A * b**XBAR_B * n**(XBAR_N + XBAR_I * ln_r) * r**XBAR_R * w**XBAR_W
        margin = CROSSBAR_LUT_MARGIN
    return int(round(raw * margin * float(alpha)))


def bf_local_addr_bits(banks: int, physical_depth: int) -> int:
    """Address bits inside one bank."""
    per_bank = max(1, math.ceil(max(1, physical_depth) / max(1, banks)))
    return max(1, math.ceil(math.log2(per_bank))) if per_bank > 1 else 1


def make_bram_plan(
    *, word_width: int, physical_depth: int, banks: int = 1, replicas: int = 1,
    pool_policy: str = "packed", replication_policy: ReplicationPolicy | None = None,
    bank_function: str = "cyclic_mod", nreq: int = 1, routing: str = "crossbar",
    runs: int = 1, strides: tuple[int, int] = (1, 1),
    deal_static: bool = False,
) -> MemoryPlan:
    if replicas > 1 and replication_policy is None:
        replication_policy = ReplicationPolicy.READ_ONLY
    if replicas <= 1:
        replication_policy = None
    return MemoryPlan(
        memory_class="bram_tdp",
        banks=banks,
        replicas=replicas,
        pool_policy=pool_policy,
        replication_policy=replication_policy,
        read_latency=1,
        bram=tile_cost(word_width, physical_depth, banks, replicas, "bram_tdp"),
        lutram_words=0,
        lut=interconnect_lut_cost(banks, replicas, 2, max(1, nreq),
                                  word_width, physical_depth, routing=routing,
                                  deal_static=deal_static),
        word_width=word_width,
        physical_depth=physical_depth,
        bank_function=bank_function,
        routing=routing,
        runs=max(1, int(runs)),
        strides=(int(strides[0]), int(strides[1])),
        deal_static=bool(deal_static),
    )


def enumerate_memory_plans(tensor: "Tensor", max_banks: int = 16, max_replicas: int = 4) -> list[MemoryPlan]:
    plans: list[MemoryPlan] = []
    w, d = tensor.word_width, tensor.depth
    plans.append(make_bram_plan(word_width=w, physical_depth=d, pool_policy="packed"))
    plans.append(make_bram_plan(word_width=w, physical_depth=d, pool_policy="split"))
    for b in (2, 4, 8, 16):
        if b <= max_banks:
            plans.append(make_bram_plan(word_width=w, physical_depth=d, banks=b, pool_policy="banked"))
    for r in (2, 4):
        if r <= max_replicas:
            for policy in (ReplicationPolicy.READ_ONLY, ReplicationPolicy.BROADCAST_ON_WRITE):
                plans.append(make_bram_plan(
                    word_width=w, physical_depth=d, replicas=r, pool_policy="mirror",
                    replication_policy=policy,
                ))
    if max_banks >= 4 and max_replicas >= 2:
        plans.append(make_bram_plan(
            word_width=w, physical_depth=d, banks=4, replicas=2, pool_policy="banked",
            replication_policy=ReplicationPolicy.READ_ONLY,
        ))

    # LUTRAM candidate: lut field is the number of LUTs required for 64 bits/LUT.
    lut_cost = math.ceil(d * w / 64)
    plans.append(MemoryPlan(
        "lutram", 1, 1, "packed", None, 0, 0, d, lut_cost,
        word_width=w, physical_depth=d, bank_function="linear",
    ))
    return plans
