"""Access relations and rate models for BarrierFlow IR.

Implements affine access functions A_{o,t} and rate models r_{o,t}(c, tau)
that describe how operations access tensors over time.

References:
    - §8.2: Physical access demand and rate models
    - §23.3 (Listing 3): RateModel type specification
    - §11.1: Bank functions and affine access
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class RateModel:
    """Models the access rate of an operation on a tensor.

    Supports both constant-rate and phase-dependent rates.
    The rate r_{o,t}(c, phase) gives the number of logical accesses
    per cycle during a given phase of operation execution.

    Per the paper (§8.2, Listing 3): "RateModel must support
    phase-dependent rates r_{o,t}(c, tau - s_o), not just a scalar."

    Attributes:
        constant_rate: If set, the rate is constant across all phases.
        phase_rates: If set, maps (phase_start, phase_end) -> rate.
            Phases are relative offsets from operation start time.
        rate_fn: If set, a callable (relative_cycle) -> rate for
            fully dynamic rate patterns.
    """

    constant_rate: float | None = None
    phase_rates: list[tuple[int, int, float]] | None = None
    rate_fn: Callable[[int], float] | None = None
    _interval_cache: dict[int, list[tuple[int, int, float]]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        sources = sum([
            self.constant_rate is not None,
            self.phase_rates is not None,
            self.rate_fn is not None,
        ])
        if sources == 0:
            self.constant_rate = 0.0
        elif sources > 1:
            raise ValueError(
                "RateModel must specify exactly one of: "
                "constant_rate, phase_rates, or rate_fn"
            )

    def at(self, relative_cycle: int) -> float:
        """Return the access rate at a given relative cycle offset.

        Args:
            relative_cycle: Cycle offset from operation start (tau - s_o).

        Returns:
            Number of logical accesses in this cycle.
        """
        if self.constant_rate is not None:
            return self.constant_rate
        if self.phase_rates is not None:
            for start, end, rate in self.phase_rates:
                if start <= relative_cycle < end:
                    return rate
            return 0.0
        if self.rate_fn is not None:
            return self.rate_fn(relative_cycle)
        return 0.0  # unreachable

    def peak(self, duration: int) -> float:
        """Return the peak rate over an operation's duration.

        Args:
            duration: Total operation duration in cycles.

        Returns:
            Maximum rate across all cycles.
        """
        if self.constant_rate is not None:
            return self.constant_rate
        if duration <= 0:
            return 0.0
        return max(self.at(t) for t in range(duration))
        
    def intervals(self, duration: int) -> list[tuple[int, int, float]]:
        """Return cached contiguous ``(start, end, rate)`` intervals."""
        duration = max(0, int(duration))
        if duration in self._interval_cache:
            return list(self._interval_cache[duration])
        if duration == 0:
            self._interval_cache[duration] = []
            return []
        if self.constant_rate is not None:
            out = [(0, duration, self.constant_rate)]
        elif self.phase_rates is not None:
            out = [(max(0, s), min(duration, e), r) for s, e, r in self.phase_rates if s < duration and e > 0]
        else:
            out = []
            current_rate = self.at(0)
            start_cycle = 0
            for c in range(1, duration):
                rate = self.at(c)
                if rate != current_rate:
                    out.append((start_cycle, c, current_rate))
                    current_rate = rate
                    start_cycle = c
            out.append((start_cycle, duration, current_rate))
        self._interval_cache[duration] = out
        return list(out)

    def change_points(self, duration: int) -> list[int]:
        """Return a sorted list of relative cycles where the rate changes."""
        points = set([0, duration])
        for start, end, _ in self.intervals(duration):
            points.add(start)
            points.add(end)
        return sorted(list(points))

    def first_nonzero(self, duration: int) -> int:
        """Return the first relative cycle with a non-zero rate, or 0 if none."""
        for start, end, rate in self.intervals(duration):
            if rate > 0.0:
                return start
        return 0
        
    def last_nonzero_exclusive(self, duration: int) -> int:
        """Return the exclusive end cycle of the last non-zero rate, or 0 if none."""
        for start, end, rate in reversed(self.intervals(duration)):
            if rate > 0.0:
                return end
        return 0

    @staticmethod
    def constant(rate: float) -> RateModel:
        """Create a constant-rate model."""
        return RateModel(constant_rate=rate)

    @staticmethod
    def phased(phases: list[tuple[int, int, float]]) -> RateModel:
        """Create a phase-dependent rate model.

        Args:
            phases: List of (start_cycle, end_cycle, rate) tuples.
                Phases are relative to operation start.
        """
        return RateModel(phase_rates=phases)

    @staticmethod
    def from_access_pattern(pattern, lanes: int, duration: int, *, unique_addresses: bool = False) -> RateModel:
        """Build an exact per-cycle rate model from an AccessPattern.

        This keeps port-pressure and bank-conflict models synchronized.  When
        ``unique_addresses`` is true, repeated logical lane references to the
        same address (e.g. a broadcast value) count as one physical memory
        request for that cycle.
        """
        def _rate(c: int) -> float:
            if c < 0 or c >= duration:
                return 0.0
            addrs = pattern.addresses_at(c, lanes)
            if unique_addresses:
                return float(len(set(addrs)))
            return float(len(addrs))
        return RateModel(rate_fn=_rate)


@dataclass
class AffineAccess:
    """Affine access function A_{o,t} mapping iteration indices to tensor elements.

    For an operation with iteration domain i = (i_0, i_1, ..., i_{d-1}),
    the accessed address is:
        addr = base + sum_{k=0}^{d-1} i_k * strides[k]

    And the bank assignment (§11.1, §24.5) is:
        bank = pi_t(i) = addr mod B_t  (power-of-two modulo = bit selection)
        local_addr = h_t(i) = addr // B_t

    References:
        - §24.5: addr = base + sum_k i_k s_k
        - §11.1: Bank functions pi_t
        - Table 1: A_{o,t} access relation
    """

    base: int = 0
    strides: tuple[int, ...] = ()
    extents: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.strides) != len(self.extents):
            raise ValueError(
                f"strides length ({len(self.strides)}) must match "
                f"extents length ({len(self.extents)})"
            )

    @property
    def ndim(self) -> int:
        """Number of iteration dimensions."""
        return len(self.strides)

    @property
    def total_accesses(self) -> int:
        """Total number of distinct accesses (product of extents)."""
        if not self.extents:
            return 1
        result = 1
        for e in self.extents:
            result *= e
        return result

    def address_at(self, indices: tuple[int, ...]) -> int:
        """Compute the accessed address for given iteration indices.

        Args:
            indices: Tuple of iteration indices (i_0, ..., i_{d-1}).

        Returns:
            The linear address in the tensor's address space.
        """
        if len(indices) != self.ndim:
            raise ValueError(
                f"Expected {self.ndim} indices, got {len(indices)}"
            )
        addr = self.base
        for idx, stride in zip(indices, self.strides):
            addr += idx * stride
        return addr

    def bank_at(self, indices: tuple[int, ...], num_banks: int) -> int:
        """Compute the bank assignment for given indices.

        Implements pi_t(i) = addr mod B_t (§11.1).

        Args:
            indices: Iteration indices.
            num_banks: Number of banks B_t (must be power of 2).

        Returns:
            Bank index.
        """
        addr = self.address_at(indices)
        return addr % num_banks

    def local_address_at(
        self, indices: tuple[int, ...], num_banks: int
    ) -> int:
        """Compute the local (in-bank) address for given indices.

        Implements h_t(i) = addr // B_t (§24.5).

        Args:
            indices: Iteration indices.
            num_banks: Number of banks B_t.

        Returns:
            Local address within the bank.
        """
        addr = self.address_at(indices)
        return addr // num_banks

    def concurrent_access_set(
        self, cycle_indices: list[tuple[int, ...]]
    ) -> list[int]:
        """Compute addresses accessed concurrently in one cycle.

        Used by the bank conflict test (§11.2, eq 37).

        Args:
            cycle_indices: List of iteration-index tuples executed
                in the same cycle.

        Returns:
            List of accessed addresses.
        """
        return [self.address_at(idx) for idx in cycle_indices]

    def concurrent_banks(
        self,
        cycle_indices: list[tuple[int, ...]],
        num_banks: int,
    ) -> dict[int, int]:
        """Count accesses per bank for a concurrent access set.

        For conflict-freedom test (§11.2, eq 37): no bank should
        receive more than p_R accesses per cycle.

        Args:
            cycle_indices: Iteration indices executed in one cycle.
            num_banks: Number of banks B_t.

        Returns:
            Dict mapping bank_id -> access_count.
        """
        counts: dict[int, int] = {}
        for idx in cycle_indices:
            bank = self.bank_at(idx, num_banks)
            counts[bank] = counts.get(bank, 0) + 1
        return counts

class AccessPattern:
    """Interface for querying actual tensor access addresses by cycle."""
    phase_start: int = 0
    phase_end: int = 0
    
    def addresses_at(self, op_relative_cycle: int, lanes: int) -> list[int]:
        """Return the list of accessed linear addresses at the given cycle."""
        if not (self.phase_start <= op_relative_cycle < self.phase_end):
            return []
        local_cycle = op_relative_cycle - self.phase_start
        return self.addresses_for_local_cycle(local_cycle, lanes)
        
    def addresses_for_local_cycle(self, local_cycle: int, lanes: int) -> list[int]:
        raise NotImplementedError
        
    def relevant_cycles(self, lanes: int) -> range:
        """Return the range of active cycles."""
        return range(self.phase_start, self.phase_end)

@dataclass
class AffineAccessPattern(AccessPattern):
    """An AccessPattern backed by an AffineAccess model."""
    access: AffineAccess
    # Mapping from local cycle to the iteration indices active in that cycle
    cycle_to_indices: Callable[[int, int], list[tuple[int, ...]]]
    phase_start: int = 0
    phase_end: int = 0
    
    def addresses_for_local_cycle(self, local_cycle: int, lanes: int) -> list[int]:
        indices = self.cycle_to_indices(local_cycle, lanes)
        return self.access.concurrent_access_set(indices)
