"""Copy-after-produce replication (§13.1) as a DAG transformation.

Of the three coherence strategies in §13.1, broadcast-on-produce is a property
of a *pool* -- it changes how many ports a write consumes -- and is handled in
``models/memory_library.py``.  Copy-after-produce is a property of the *graph*:

    "One canonical copy is produced; a separate copy phase then fills the
     mirrors. [...] it creates a new operation in the DAG with its own
     precedence edges."

and the remark that follows is explicit about how it must be costed:

    "The copy latency *must* enter the schedule as an operation, not as an
     annotation. A mirror that takes 20,000 cycles to fill in order to save
     30,000 cycles of overlap is worth far less than the capacity accounting
     suggests."

So this module does not add a flag to a ``MemoryPlan``.  It materialises each
mirror as a real tensor produced by a real ``COPY`` operation with its own
duration, lane choices, port demand and precedence edges, and re-points a
subset of the consumers at it.  Everything downstream -- lifetimes, port
pressure, aliasing, banking, the CP-SAT model, the schedule JSON, the alias
replay -- then handles it with no special cases, and the copy lands in the
makespan if it is on the critical path, which is the entire point.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from barrierflow.ir.tensor import Tensor
from barrierflow.models.op_templates import make_copy

if TYPE_CHECKING:
    from barrierflow.ir.graph import BarrierFlowGraph


@dataclass
class CopyReplication:
    """Record of one applied copy-after-produce transformation."""
    tensor: str
    mirrors: list[str] = field(default_factory=list)
    copy_ops: list[str] = field(default_factory=list)
    moved_consumers: dict[str, str] = field(default_factory=dict)


def can_copy_replicate(graph: "BarrierFlowGraph", tensor_name: str) -> tuple[bool, str]:
    """Is copy-after-produce applicable to this tensor?

    Needs a producer to copy from and at least two consumers to spread across
    the mirrors -- with a single consumer there is no read pressure to relieve,
    only storage and copy latency to add.
    """
    if tensor_name not in graph.tensors:
        return False, "unknown tensor"
    t = graph.get_tensor(tensor_name)
    if t.is_output:
        return False, "primary output: mirrors would not be written back"
    if t.producer is None:
        # A primary input is resident before the kernel starts, so its mirrors
        # need no copy phase; that is the pool-level READ_ONLY policy instead.
        return False, "primary input: use READ_ONLY pool replication instead"
    if len(t.consumers) < 2:
        return False, "fewer than two consumers: mirroring cannot relieve pressure"
    return True, "ok"


def apply_copy_after_produce(
    graph: "BarrierFlowGraph",
    tensor_name: str,
    replicas: int = 2,
    lane_options: list[int] | None = None,
) -> CopyReplication:
    """Materialise ``replicas - 1`` mirrors of a tensor, filled by copy ops.

    Consumers are dealt round-robin across the original and its mirrors, so R
    copies split the read pressure R ways.  Each mirror is produced by its own
    ``COPY`` operation depending on the original's producer, and every moved
    consumer gains a precedence edge from that copy -- the copy-after-produce
    coherence condition of §13.2.

    Raises:
        ValueError: if ``replicas < 2`` or the tensor is not a legal candidate.
    """
    if replicas < 2:
        raise ValueError("replicas must be >= 2")
    ok, why = can_copy_replicate(graph, tensor_name)
    if not ok:
        raise ValueError(f"cannot copy-replicate '{tensor_name}': {why}")

    src = graph.get_tensor(tensor_name)
    producer = src.producer
    consumers = list(src.consumers)
    lane_options = lane_options or [1, 2, 4, 8, 16]

    result = CopyReplication(tensor_name)
    for r in range(1, replicas):
        mirror = f"{tensor_name}__m{r}"
        graph.add_tensor(Tensor(mirror, shape=src.shape, bits=src.bits))
        op_name = f"copy_{tensor_name}_{r}"
        graph.add_operation(make_copy(op_name, tensor_name, mirror,
                                      num_elements=src.num_elements,
                                      bits=src.bits, lane_options=lane_options))
        graph.add_dependence(producer, op_name)
        result.mirrors.append(mirror)
        result.copy_ops.append(op_name)

    targets = [tensor_name] + result.mirrors
    for i, consumer in enumerate(consumers):
        target = targets[i % len(targets)]
        if target == tensor_name:
            continue
        op = graph.get_operation(consumer)
        op.inputs = [target if x == tensor_name else x for x in op.inputs]
        for cfg in op.configs:
            for attr in ("read_rate", "read_access", "first_read", "last_read"):
                table = getattr(cfg, attr)
                if tensor_name in table:
                    table[target] = table.pop(tensor_name)
        src.consumers.remove(consumer)
        graph.get_tensor(target).consumers.append(consumer)
        result.moved_consumers[consumer] = target

        # Coherence: a consumer of a mirror waits for the copy that fills it,
        # and the direct producer->consumer edge is now implied through it.
        graph.add_dependence(result.copy_ops[result.mirrors.index(target)], consumer)
        graph.remove_dependence(producer, consumer)

    return result
