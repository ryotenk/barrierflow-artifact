"""Padding a tensor's row pitch so a transposed read becomes routable (§24.5).

The linear-attention pool that dominated the v2 synthesis numbers did so for
one reason: ``kv`` reads ``Kp`` transposed, at a stride equal to the row pitch.
The pitch was 64 and the pool had 16 banks, so every one of the 16 lanes landed
in the same bank -- ``64 mod 16 == 0``.  xor_fold got that to four distinct
banks and the planner then bought a mirror to survive it, and the result was a
27,259-LUT crossbar for a single tensor: 84% of the design's memory fabric.

No routing network fixes that.  A constant-stride router needs the stride to be
invertible modulo the bank count, which for a power-of-two bank count means an
*odd* stride, and 64 is as even as it gets.  But the pitch is the compiler's to
choose.  Storing the rows 65 words apart instead of 64 costs one word per row --
1.6% of the tensor -- and makes the transposed stride odd.  Better still,
``65 mod 16 == 1``, so the access is not merely routable but a plain rotation,
with no permutation at all.

That is the whole transformation: change a layout constant, and a crossbar
becomes a barrel shifter.  It is a memory-synthesis decision in exactly the
sense the rest of the planner is about -- the cost is paid in tiles and
recovered, many times over, in fabric.

The rewrite is narrow by design.  Only the address strides move; the index
closures in the operation templates produce logical ``(row, col)`` pairs and
keep producing them, so nothing about what an operation *computes* changes.
"""
from __future__ import annotations

from dataclasses import replace
from math import gcd
from typing import TYPE_CHECKING

from barrierflow.ir.access import AffineAccessPattern

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph


def row_pitch(graph: "BarrierFlowGraph", tensor_name: str) -> int | None:
    """The tensor's current row pitch in words, or None if it has no rows."""
    shape = graph.get_tensor(tensor_name).shape
    if len(shape) != 2 or shape[0] <= 1 or shape[1] <= 1:
        return None
    pitch = int(shape[1])
    pad = int(graph.get_tensor(tensor_name).pad_words)
    rows = int(shape[0])
    return pitch + (pad // rows if rows else 0)


def _accesses_to(graph: "BarrierFlowGraph", tensor_name: str):
    """Every ``(table, pattern)`` touching this tensor through a known layout.

    Two pattern kinds carry a row pitch: the affine templates keep it in
    ``access.strides``, and the GEMM template keeps it in ``pitch``.  Anything
    else computes addresses in a way this pass does not understand, and a
    tensor touched by one is left alone.
    """
    from barrierflow.models.op_templates import GemmAccessPattern

    for op in graph.operations.values():
        for cfg in op.configs:
            for table in (cfg.read_access, cfg.write_access):
                pat = table.get(tensor_name)
                if isinstance(pat, (AffineAccessPattern, GemmAccessPattern)):
                    yield table, pat


def _pattern_pitch(pat) -> int | None:
    """The row pitch this pattern walks the tensor at, if it has one."""
    from barrierflow.models.op_templates import GemmAccessPattern

    if isinstance(pat, GemmAccessPattern):
        return int(pat.pitch)
    strides = pat.access.strides
    # The row pitch is the outer stride of a two-dimensional walk whose inner
    # stride is one; anything else is not a row-major layout.
    if len(strides) == 2 and strides[1] == 1 and strides[0] > 1:
        return int(strides[0])
    return None


def _understood(graph: "BarrierFlowGraph", tensor_name: str) -> bool:
    """Is every access to this tensor one whose pitch this pass can move?

    Padding a layout that some reader addresses by a different rule would
    silently desynchronise them, so a single unrecognised access disqualifies
    the tensor.
    """
    known = {id(p) for _t, p in _accesses_to(graph, tensor_name)}
    for op in graph.operations.values():
        for cfg in op.configs:
            for table in (cfg.read_access, cfg.write_access):
                pat = table.get(tensor_name)
                if pat is not None and id(pat) not in known:
                    return False
    return True


def padding_would_help(graph: "BarrierFlowGraph", tensor_name: str,
                       banks: int) -> bool:
    """Is this tensor read at a stride the router cannot take, but padding can?

    True when some access walks the tensor at the row pitch and that pitch
    shares a factor with the bank count.  Padding by one word makes the pitch
    odd, and an odd stride is invertible modulo any power of two.
    """
    banks = max(1, int(banks))
    if banks <= 1:
        return False
    pitch = row_pitch(graph, tensor_name)
    if pitch is None or gcd(pitch % banks, banks) == 1:
        return False
    if not _understood(graph, tensor_name):
        return False
    return any(_pattern_pitch(pat) == pitch
               for _tbl, pat in _accesses_to(graph, tensor_name))


def pad_row_pitch(graph: "BarrierFlowGraph", tensor_name: str,
                  pad: int = 1) -> bool:
    """Space the rows of ``tensor_name`` ``pad`` words further apart.

    Rewrites every affine access that walks the tensor at its row pitch and
    reserves the extra words on the tensor.  Returns False when the tensor has
    no two-dimensional pitch to pad.
    """
    pitch = row_pitch(graph, tensor_name)
    if pitch is None or pad <= 0:
        return False
    tensor = graph.get_tensor(tensor_name)
    rows = int(tensor.shape[0])
    new_pitch = pitch + pad

    if not _understood(graph, tensor_name):
        return False

    touched = False
    for table, pat in list(_accesses_to(graph, tensor_name)):
        if _pattern_pitch(pat) != pitch:
            continue
        if isinstance(pat, AffineAccessPattern):
            strides = tuple(new_pitch if s == pitch else s
                            for s in pat.access.strides)
            table[tensor_name] = replace(
                pat, access=replace(pat.access, strides=strides))
        else:
            table[tensor_name] = replace(pat, pitch=new_pitch)
        touched = True

    if not touched:
        return False
    # The last row needs no trailing gap, but reserving it keeps the footprint
    # a clean rows x pitch rectangle and costs one row's worth of words.
    tensor.pad_words = int(tensor.pad_words) + rows * pad
    return True


def pad_candidates(graph: "BarrierFlowGraph", mem_result, banks_hint: int = 16
                   ) -> list[str]:
    """Tensors whose pool needs a crossbar and whose pitch is the reason.

    Ordered by how much fabric their pool is currently spending, so the caller
    can try the expensive ones first.
    """
    from barrierflow.analysis.routing import ROUTE_CROSSBAR

    out: list[tuple[int, str]] = []
    for t_name, pid in (mem_result.pool_assignments or {}).items():
        plan = (mem_result.pool_plans or {}).get(pid)
        if plan is None or plan.routing != ROUTE_CROSSBAR:
            continue
        if padding_would_help(graph, t_name, plan.banks or banks_hint):
            out.append((int(plan.lut), t_name))
    return [t for _lut, t in sorted(out, reverse=True)]
