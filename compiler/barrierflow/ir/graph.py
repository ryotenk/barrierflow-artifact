"""BarrierFlow dataflow graph container.

Wraps NetworkX DiGraph to represent the operation DAG G = (O, E)
with tensor and operation registries.

References:
    - §7.1: The operation DAG G = (O, E)
    - §5.1: Dependence and the DAG
    - Table 1: G = (O, E), o/u/v operations, T tensors
    - §23.2 (Listing 2): Textual IR format
    - §23.3 (Listing 3): Internal Python representation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import networkx as nx

from barrierflow.ir.tensor import Tensor
from barrierflow.ir.operation import Operation, OpConfig


@dataclass
class ScheduleEntry:
    """A scheduled operation with start/finish times and selected config.

    Attributes:
        op_name: Operation name.
        config_index: Index into the operation's configs list.
        start: Start cycle s_o.
        finish: Finish cycle f_o = s_o + tau_o(c).
    """

    op_name: str
    config_index: int
    start: int
    finish: int

    @property
    def duration(self) -> int:
        """Duration tau_o = f_o - s_o."""
        return self.finish - self.start


class BarrierFlowGraph:
    """The BarrierFlow dataflow graph G = (O, E).

    Maintains:
        - A NetworkX DiGraph for operation dependencies (edges = flow dependence)
        - A tensor registry mapping names to Tensor objects
        - An operation registry mapping names to Operation objects
        - An optional schedule (start/finish times per operation)

    Per §7.1: "(u, v) in E means v consumes data produced by u."
    Two operations are independent iff neither reaches the other in the
    transitive closure (§5.1):
        u not~>v AND v not~>u

    Attributes:
        name: Optional name for this graph instance.
    """

    def __init__(self, name: str = "barrierflow_graph") -> None:
        self.name = name
        self._dag: nx.DiGraph = nx.DiGraph()
        self._tensors: dict[str, Tensor] = {}
        self._operations: dict[str, Operation] = {}
        self._schedule: dict[str, ScheduleEntry] = {}
        self._edge_delays: dict[tuple[str, str], int] = {}
        # Streaming (§14): an edge carrying a stream offset is constrained as
        #     s_v >= s_u + offset            (eq 65)
        # instead of the materialized form
        #     s_v >= f_u + delay             (eq 13).
        # The tensor on such an edge is never materialized, so it is absent from
        # both G_L and G_P and is costed as a FIFO instead of a pool.
        self._stream_offsets: dict[tuple[str, str], int] = {}
        self._streamed: dict[str, object] = {}

    # ── Tensor management ──────────────────────────────────────────

    def add_tensor(self, tensor: Tensor) -> None:
        """Register a tensor in the graph.

        Args:
            tensor: Tensor object to register.

        Raises:
            ValueError: If a tensor with the same name already exists.
        """
        if tensor.name in self._tensors:
            raise ValueError(f"Tensor '{tensor.name}' already exists")
        self._tensors[tensor.name] = tensor

    def get_tensor(self, name: str) -> Tensor:
        """Look up a tensor by name.

        Raises:
            KeyError: If no tensor with this name exists.
        """
        if name not in self._tensors:
            raise KeyError(f"Tensor '{name}' not found")
        return self._tensors[name]

    @property
    def tensors(self) -> dict[str, Tensor]:
        """All registered tensors."""
        return dict(self._tensors)

    @property
    def tensor_names(self) -> list[str]:
        """Names of all registered tensors."""
        return list(self._tensors.keys())

    # ── Operation management ───────────────────────────────────────

    def add_operation(self, op: Operation) -> None:
        """Register an operation and add it as a DAG node.

        Also updates tensor producer/consumer relationships.

        Args:
            op: Operation to register.

        Raises:
            ValueError: If an operation with the same name already exists.
        """
        if op.name in self._operations:
            raise ValueError(f"Operation '{op.name}' already exists")
        self._operations[op.name] = op
        self._dag.add_node(op.name)

        # Update tensor producer/consumer links
        for tensor_name in op.outputs:
            if tensor_name in self._tensors:
                self._tensors[tensor_name].producer = op.name
        for tensor_name in op.inputs:
            if tensor_name in self._tensors:
                if op.name not in self._tensors[tensor_name].consumers:
                    self._tensors[tensor_name].consumers.append(op.name)

    def get_operation(self, name: str) -> Operation:
        """Look up an operation by name.

        Raises:
            KeyError: If no operation with this name exists.
        """
        if name not in self._operations:
            raise KeyError(f"Operation '{name}' not found")
        return self._operations[name]

    @property
    def operations(self) -> dict[str, Operation]:
        """All registered operations."""
        return dict(self._operations)

    @property
    def operation_names(self) -> list[str]:
        """Names of all registered operations."""
        return list(self._operations.keys())

    @property
    def num_operations(self) -> int:
        """Number of operations in the graph."""
        return len(self._operations)

    # ── Edge management ────────────────────────────────────────────

    def add_dependence(
        self, producer: str, consumer: str, delay: int = 0
    ) -> None:
        """Add a data dependence edge (u, v) to the DAG.

        Per §7.1: "(u, v) in E means v consumes data produced by u."

        Args:
            producer: Name of the producing operation u.
            consumer: Name of the consuming operation v.
            delay: Synchronization / memory latency Delta_uv (Table 1).

        Raises:
            KeyError: If either operation is not registered.
            ValueError: If adding the edge would create a cycle.
        """
        if producer not in self._operations:
            raise KeyError(f"Producer operation '{producer}' not found")
        if consumer not in self._operations:
            raise KeyError(f"Consumer operation '{consumer}' not found")

        # Check acyclicity before adding
        self._dag.add_edge(producer, consumer)
        if not nx.is_directed_acyclic_graph(self._dag):
            self._dag.remove_edge(producer, consumer)
            raise ValueError(
                f"Edge ({producer} -> {consumer}) would create a cycle"
            )

        self._edge_delays[(producer, consumer)] = delay

    def remove_dependence(self, producer: str, consumer: str) -> bool:
        """Remove a dependence edge previously added by :meth:`add_dependence`.

        Returns True if an edge was removed.  Needed so that speculative
        serialization (§15) can be tried and then undone; without it the
        optimizer could only ever add constraints, never retract them.
        """
        if not self._dag.has_edge(producer, consumer):
            return False
        self._dag.remove_edge(producer, consumer)
        self._edge_delays.pop((producer, consumer), None)
        self._stream_offsets.pop((producer, consumer), None)
        return True

    # ── Streaming ──────────────────────────────────────────────────

    def set_stream_edge(self, producer: str, consumer: str, offset: int,
                        tensor: str | None = None, plan: object | None = None) -> None:
        """Convert an existing edge into a streamed (FIFO) edge.

        Args:
            offset: minimum ``s_consumer - s_producer`` (eq 65).
            tensor: the tensor carried on the edge; recorded as streamed so the
                memory planner excludes it from every pool.
        """
        if not self._dag.has_edge(producer, consumer):
            raise KeyError(f"no edge {producer} -> {consumer} to stream")
        self._stream_offsets[(producer, consumer)] = int(offset)
        if tensor is not None:
            self._streamed[tensor] = plan

    def is_stream_edge(self, producer: str, consumer: str) -> bool:
        return (producer, consumer) in self._stream_offsets

    def stream_offset(self, producer: str, consumer: str) -> int | None:
        return self._stream_offsets.get((producer, consumer))

    @property
    def streamed_tensors(self) -> dict[str, object]:
        """Tensors converted to FIFOs, mapped to their StreamCandidate."""
        return dict(self._streamed)

    def is_streamed(self, tensor: str) -> bool:
        return tensor in self._streamed

    def earliest_start(self, consumer: str, producer: str, producer_start: int,
                       producer_latency: int) -> int:
        """Lower bound on the consumer's start imposed by one predecessor.

        This is the single place the two precedence forms are distinguished, so
        every scheduler that routes through it stays consistent.
        """
        offset = self._stream_offsets.get((producer, consumer))
        if offset is not None:
            return producer_start + offset
        return producer_start + producer_latency + self.get_delay(producer, consumer)

    def get_delay(self, producer: str, consumer: str) -> int:
        """Get the synchronization delay Delta_uv for an edge.

        Returns 0 if no delay is specified.
        """
        return self._edge_delays.get((producer, consumer), 0)

    @property
    def edges(self) -> list[tuple[str, str]]:
        """All dependence edges as (producer, consumer) pairs."""
        return list(self._dag.edges())

    def predecessors(self, op_name: str) -> list[str]:
        """Direct predecessors of an operation."""
        return list(self._dag.predecessors(op_name))

    def successors(self, op_name: str) -> list[str]:
        """Direct successors of an operation."""
        return list(self._dag.successors(op_name))

    # ── DAG properties ─────────────────────────────────────────────

    @property
    def dag(self) -> nx.DiGraph:
        """The underlying NetworkX DiGraph (read-only access)."""
        return self._dag

    @property
    def sources(self) -> list[str]:
        """Source operations (no predecessors)."""
        return [n for n in self._dag.nodes() if self._dag.in_degree(n) == 0]

    @property
    def sinks(self) -> list[str]:
        """Sink operations (no successors)."""
        return [n for n in self._dag.nodes() if self._dag.out_degree(n) == 0]

    def topological_order(self) -> list[str]:
        """Operations in topological order."""
        return list(nx.topological_sort(self._dag))

    def is_valid(self) -> bool:
        """Check that the graph is a valid DAG with consistent registries."""
        if not nx.is_directed_acyclic_graph(self._dag):
            return False
        # All DAG nodes must have registered operations
        for node in self._dag.nodes():
            if node not in self._operations:
                return False
        return True

    # ── Schedule management ────────────────────────────────────────

    def set_schedule(
        self, op_name: str, config_index: int, start: int
    ) -> None:
        """Set the schedule for an operation.

        Computes finish time as f_o = s_o + tau_o(c).

        Args:
            op_name: Operation name.
            config_index: Index into the operation's configs list.
            start: Start cycle s_o.

        Raises:
            KeyError: If the operation is not registered.
            IndexError: If config_index is out of range.
        """
        op = self.get_operation(op_name)
        if config_index >= len(op.configs):
            raise IndexError(
                f"Config index {config_index} out of range for "
                f"operation '{op_name}' (has {len(op.configs)} configs)"
            )
        config = op.configs[config_index]
        op.selected_config = config_index
        self._schedule[op_name] = ScheduleEntry(
            op_name=op_name,
            config_index=config_index,
            start=start,
            finish=start + config.latency,
        )

    def get_schedule_entry(self, op_name: str) -> ScheduleEntry:
        """Get the schedule entry for an operation.

        Raises:
            KeyError: If the operation is not scheduled.
        """
        if op_name not in self._schedule:
            raise KeyError(f"Operation '{op_name}' is not scheduled")
        return self._schedule[op_name]

    @property
    def schedule(self) -> dict[str, ScheduleEntry]:
        """The current schedule (op_name -> ScheduleEntry)."""
        return dict(self._schedule)

    @property
    def is_scheduled(self) -> bool:
        """True if all operations have been scheduled."""
        return len(self._schedule) == len(self._operations)

    @property
    def makespan(self) -> int:
        """Schedule makespan T_max = max_o f_o (Table 1).

        Raises:
            ValueError: If the schedule is incomplete.
        """
        if not self._schedule:
            raise ValueError("No schedule set")
        return max(entry.finish for entry in self._schedule.values())

    def active_operations(self, cycle: int) -> list[str]:
        """Operations active at a given cycle.

        A(tau) = {o : s_o <= tau < f_o} (Table 1).

        Args:
            cycle: The cycle tau to query.

        Returns:
            List of operation names active at this cycle.
        """
        return [
            name
            for name, entry in self._schedule.items()
            if entry.start <= cycle < entry.finish
        ]

    def clear_schedule(self) -> None:
        """Remove all schedule entries."""
        self._schedule.clear()
        for op in self._operations.values():
            op.selected_config = None

    # ── Shared tensor queries ──────────────────────────────────────

    def shared_tensors(self, op_a: str, op_b: str) -> list[str]:
        """Find tensors accessed by both operations.

        These are the "shared-tensor hotspots" of §19.2 that create
        port-pressure when the operations are overlapped.

        Args:
            op_a: First operation name.
            op_b: Second operation name.

        Returns:
            List of tensor names accessed by both operations.
        """
        a = self.get_operation(op_a)
        b = self.get_operation(op_b)
        tensors_a = set(a.inputs + a.outputs)
        tensors_b = set(b.inputs + b.outputs)
        return sorted(tensors_a & tensors_b)

    # ── Summary ────────────────────────────────────────────────────

    def summary(self) -> str:
        """Human-readable summary of the graph."""
        lines = [
            f"BarrierFlowGraph '{self.name}':",
            f"  Operations: {self.num_operations}",
            f"  Tensors:    {len(self._tensors)}",
            f"  Edges:      {len(self.edges)}",
            f"  Sources:    {self.sources}",
            f"  Sinks:      {self.sinks}",
        ]
        if self._schedule:
            lines.append(f"  Makespan:   {self.makespan} cycles")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"BarrierFlowGraph(name={self.name!r}, "
            f"ops={self.num_operations}, "
            f"tensors={len(self._tensors)}, "
            f"edges={len(self.edges)})"
        )
