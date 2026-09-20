"""Tensor representation for BarrierFlow IR.

Implements the Tensor data class per Listing 3 (§23.3).

References:
    - Table 1: S_t (num elements), w_t (element width)
    - §7.5: Tensor lifetime L_t = [lambda_t^-, lambda_t^+)
    - §23.3 (Listing 3): Tensor class specification
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from barrierflow.models.memory_library import MemoryPlan


@dataclass
class Tensor:
    """A logical tensor in the BarrierFlow dataflow graph.

    Each tensor has a shape, element precision, and a producer/consumer
    relationship with operations. The storage_candidates field lists
    candidate memory plans (packed, split, banked, replicated) that
    the memory planner will choose among.

    Attributes:
        name: Unique tensor identifier.
        shape: Tensor dimensions, e.g. (N, Df) for a matrix.
        bits: Element width in bits (w_t). Default 32 for q16.16.
        producer: Name of the producing operation, or None for inputs.
        consumers: Names of consuming operations.
        storage_candidates: Candidate MemoryPlan instances for this
            tensor. Populated by the memory planner (§27.3).
        storage: Storage policy hint from the IR. 'auto' means the
            memory planner decides; otherwise may be 'bram', 'lutram',
            or a specific plan.
        is_input: True if this is a primary input (produced externally).
        is_output: True if this is a primary output (consumed externally).
    """

    name: str
    shape: tuple[int, ...]
    bits: int = 32
    producer: str | None = None
    consumers: list[str] = field(default_factory=list)
    storage_candidates: list[MemoryPlan] = field(default_factory=list)
    storage: str = "auto"
    is_input: bool = False
    is_output: bool = False
    # Extra addressable words beyond the logical element count, reserved by a
    # layout transformation.  Padding a row pitch to an odd number of words is
    # what turns a transposed read into a stride the cheap router can serve
    # (see solver/pitch_pad.py); the words are never read, they only move the
    # rows apart.  Logical shape and element count are unaffected, so anything
    # reasoning about the tensor's *value* -- the golden reference included --
    # sees no change.
    pad_words: int = 0

    @property
    def num_elements(self) -> int:
        """Total number of logical elements S_t (Table 1).

        S_t = product of all dimensions.
        """
        if not self.shape:
            return 1
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    @property
    def size_bits(self) -> int:
        """Total size in bits: S_t * w_t."""
        return self.num_elements * self.bits

    @property
    def size_bytes(self) -> int:
        """Total size in bytes, rounded up."""
        return math.ceil(self.size_bits / 8)

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    @property
    def word_width(self) -> int:
        """Element width in bits (w_t). Alias for bits."""
        return self.bits

    @property
    def row_pitch(self) -> int:
        """Words between the starts of consecutive rows.

        Equal to the row length unless a layout pass has padded it, which it
        does to make a transposed read routable (see solver/pitch_pad.py).
        """
        if len(self.shape) != 2 or self.shape[0] <= 0:
            return self.num_elements
        return int(self.shape[1]) + max(0, self.pad_words) // int(self.shape[0])

    @property
    def depth(self) -> int:
        """Number of addressable words the tensor occupies in a pool.

        This is the depth dimension for BRAM sizing.  It is the logical element
        count plus any layout padding, which is why allocation and address
        bounds use ``depth`` while value-level reasoning uses ``num_elements``.
        """
        return self.num_elements + max(0, self.pad_words)

    def __repr__(self) -> str:
        shape_str = "x".join(str(d) for d in self.shape)
        return f"Tensor({self.name}, shape=[{shape_str}], bits={self.bits})"
