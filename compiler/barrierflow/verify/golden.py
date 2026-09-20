from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from typing import Any
from barrierflow.verify.fixedpoint import fixed_matmul, fixed_reduce_sum, fixed_add, fixed_reciprocal, fixed_exp, saturate, from_fixed, Q16_16_SCALE

def golden_linear_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, fixed_point: bool = True) -> np.ndarray:
    """Bit-accurate reference model for linear attention."""
    if fixed_point:
        # SV = K'^T @ V
        K_T = K.T
        SV = fixed_matmul(K_T, V)
        # sK = sum(K', axis=0)
        sK = fixed_reduce_sum(K, axis=0)
        
        # O = (Q' @ SV) / (Q' @ sK)
        num = fixed_matmul(Q, SV)
        den = fixed_matmul(Q, sK[:, None])
        
        # Compute reciprocal of denominator and multiply
        inv_den = np.zeros_like(den, dtype=np.int32)
        for i in range(den.shape[0]):
            for j in range(den.shape[1]):
                inv_den[i, j] = fixed_reciprocal(int(den[i, j]))
                
        # Elementwise multiply with scaling
        O = np.zeros_like(num, dtype=np.int32)
        for i in range(num.shape[0]):
            for j in range(num.shape[1]):
                ans = (int(num[i, j]) * int(inv_den[i, 0])) >> 16
                O[i, j] = np.clip(ans, -(1 << 31), (1 << 31) - 1)
        return O
    else:
        SV = K.T @ V
        sK = np.sum(K, axis=0)
        O = (Q @ SV) / (Q @ sK[:, None] + 1e-6)
        return O

def golden_dense_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, fixed_point: bool = True) -> np.ndarray:
    """Bit-accurate reference model for dense attention."""
    d = Q.shape[-1]
    if fixed_point:
        scores = fixed_matmul(Q, K.T)
        return fixed_matmul(scores, V)
    else:
        scores = Q @ K.T
        scaled = scores / np.sqrt(d)
        max_val = np.max(scaled, axis=-1, keepdims=True)
        exp_scaled = np.exp(scaled - max_val)
        probs = exp_scaled / np.sum(exp_scaled, axis=-1, keepdims=True)
        out = probs @ V
        return out

def generate_inputs(graph: Any, seed: int = 12345) -> dict[str, np.ndarray]:
    """Generate deterministic random fixed-point inputs for the graph."""
    env = {}
    rng = np.random.default_rng(seed)
    
    for t_name, tensor in graph.tensors.items():
        if not tensor.producer:
            shape = tuple(tensor.shape) if tensor.shape else (1,)
            env[t_name] = rng.integers(-1000, 1000, size=shape, dtype=np.int32)
            
    return env

def execute_graph(graph: Any, initial_env: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Execute the graph topologically using golden models and return tensor environment."""
    env = {} if initial_env is None else dict(initial_env)
    
    if initial_env is None:
        env.update(generate_inputs(graph))
        
    # Sort ops by schedule start time
    scheduled_ops = sorted(
        graph.schedule.values(), 
        key=lambda entry: (entry.start, entry.finish)
    )
    
    for entry in scheduled_ops:
        op = graph.get_operation(entry.op_name)
        
        # Gather inputs
        inputs = [env[inp] for inp in op.inputs]
        out_name = op.outputs[0] if op.outputs else None
        
        # Execute based on kind
        if op.kind in ("gemm", "matmul"):
            A = inputs[0]
            B = inputs[1]
            if op.metadata and op.metadata.get("transpose_a"):
                A = A.T
            if op.metadata and op.metadata.get("transpose_b"):
                B = B.T
            res = fixed_matmul(A, B)
        elif op.kind == "reduce_sum":
            axis = op.metadata.get("axis", 0) if op.metadata else 0
            res = fixed_reduce_sum(inputs[0], axis=axis)
        elif op.kind == "copy":
            res = inputs[0].copy()
        elif op.kind == "ewise":
            subtype = op.metadata.get("subtype", "mul") if op.metadata else "mul"
            if subtype == "mul":
                a = inputs[0]
                b = inputs[1] if len(inputs) > 1 else inputs[0]
                if op.metadata and op.metadata.get("broadcast"):
                    # One scalar per outer index, applied across the inner dim.
                    # Accept either an (outer,) or an (outer,1) operand.
                    inner = int(op.metadata.get("inner_dim", 1))
                    b = np.asarray(b).reshape(-1, 1)
                    a = np.asarray(a).reshape(b.shape[0], inner)
                ans = (a.astype(np.int64) * b.astype(np.int64)) >> 16
                res = np.zeros_like(ans, dtype=np.int32)
                for i in range(ans.size):
                    res.flat[i] = saturate(int(ans.flat[i]))
            elif subtype == "add":
                res = np.zeros_like(inputs[0], dtype=np.int32)
                if len(inputs) == 1:
                    for i in range(inputs[0].size):
                        res.flat[i] = saturate(int(inputs[0].flat[i]) + 1)
                else:
                    for i in range(inputs[0].size):
                        res.flat[i] = saturate(int(inputs[0].flat[i]) + int(inputs[1].flat[i]))
            elif subtype == "reciprocal":
                res = np.zeros_like(inputs[0], dtype=np.int32)
                for i in range(inputs[0].size):
                    res.flat[i] = fixed_reciprocal(int(inputs[0].flat[i]))
            elif subtype == "exp":
                res = np.zeros_like(inputs[0], dtype=np.int32)
                for i in range(inputs[0].size):
                    res.flat[i] = fixed_exp(int(inputs[0].flat[i]))
            else:
                res = inputs[0].copy()
        else:
            # Fallback
            res = np.zeros((1,), dtype=np.int32)
            
        if out_name:
            out_tensor = graph.get_tensor(out_name)
            if out_tensor.shape and res.size == np.prod(out_tensor.shape):
                res = res.reshape(out_tensor.shape)
            env[out_name] = res
            
    return env

def verify_schedule_equivalence(graph_sequential: Any, graph_optimized: Any) -> bool:
    """Compare outputs of sequential vs optimized schedules.
    
    Must be bit-identical (§26.2).
    """
    if not graph_sequential.schedule or not graph_optimized.schedule:
        raise ValueError("Both graphs must be scheduled to verify schedule equivalence.")
        
    input_env = generate_inputs(graph_sequential)
    env_seq = execute_graph(graph_sequential, input_env)
    env_opt = execute_graph(graph_optimized, input_env)
    
    for t_name, tensor in graph_sequential.tensors.items():
        if not tensor.is_output:
            continue
        if t_name not in env_seq or t_name not in env_opt:
            return False
        if not np.array_equal(env_seq[t_name], env_opt[t_name]):
            return False
    return True

def verify_physical_memory_mapping(graph: Any, mem_result: Any) -> bool:
    """Validate aliases plus actual pool/bank/port behavior for a scheduled graph."""
    if not mem_result.is_feasible or not graph.schedule:
        return False

    alloc_map = {a.tensor_name: a for a in (mem_result.alias_allocations or [])}
    from barrierflow.analysis.liveness import compute_lifetimes
    lifetimes = compute_lifetimes(graph)

    # Every tensor must have an assignment/allocation that fits its pool.
    for t_name, pid in mem_result.pool_assignments.items():
        if pid not in mem_result.pool_plans or t_name not in alloc_map:
            return False
        plan = mem_result.pool_plans[pid]
        alloc = alloc_map[t_name]
        if alloc.pool_id != pid or alloc.base_address < 0:
            return False
        if alloc.base_address + graph.get_tensor(t_name).depth > plan.physical_depth:
            return False

    # Temporal-spatial alias safety.
    for pid in mem_result.pool_plans:
        ts = [t for t, p in mem_result.pool_assignments.items() if p == pid]
        for i, t1 in enumerate(ts):
            for t2 in ts[i + 1:]:
                a1, a2 = alloc_map[t1], alloc_map[t2]
                lt1, lt2 = lifetimes[t1], lifetimes[t2]
                if max(lt1[0], lt2[0]) < min(lt1[1], lt2[1]):
                    if max(a1.base_address, a2.base_address) < min(
                        a1.base_address + a1.size_words, a2.base_address + a2.size_words
                    ):
                        return False

    # Actual scheduled memory requests, bank occupancy and hazards.
    from barrierflow.analysis.port_pressure import check_pool_realizability
    offsets = {t: a.base_address for t, a in alloc_map.items()}
    for pid, plan in mem_result.pool_plans.items():
        ts = [t for t, p in mem_result.pool_assignments.items() if p == pid]
        if check_pool_realizability(graph, pid, ts, plan, offsets):
            return False
    return True


# ── Replaying the schedule against the *planned physical memory* ──────────

def _pool_arrays(graph: Any, mem_result: Any) -> tuple[dict, dict]:
    """Allocate one flat word array per physical pool plus a tensor->slot map."""
    alloc = {a.tensor_name: a for a in (mem_result.alias_allocations or [])}
    pools = {
        pid: np.zeros(max(1, int(plan.physical_depth)), dtype=np.int64)
        for pid, plan in mem_result.pool_plans.items()
    }
    slots = {}
    for t_name, pid in mem_result.pool_assignments.items():
        a = alloc.get(t_name)
        if a is None or pid not in pools:
            continue
        slots[t_name] = (pid, int(a.base_address), int(graph.get_tensor(t_name).depth))
    return pools, slots


def _memory_events(graph: Any) -> list[tuple]:
    """Schedule memory traffic as (cycle, priority, op, tensor, kind) events.

    The cycles are the same sub-operation bounds the lifetime model uses:

      * a tensor's region is dirtied at its producer's **first** write
        (lambda^-): from that cycle the previous occupant's data is gone;
      * a consumer must still see valid data at its **last** read (lambda^+).

    Reads at a cycle are ordered before writes at the same cycle, matching the
    half-open convention of eq 24 under which [a, c) and [c, b) do not overlap.
    """
    events: list[tuple] = []
    for t_name, tensor in graph.tensors.items():
        if tensor.producer is None:
            events.append((-1, 1, "<init>", t_name, "W"))
    for name, entry in graph.schedule.items():
        op = graph.get_operation(name)
        cfg = op.configs[entry.config_index]
        for t in op.outputs:
            events.append((entry.start + cfg.first_write_for(t), 1, name, t, "W"))
        for t in op.inputs:
            events.append((entry.start + cfg.last_read_for(t), 0, name, t, "R"))
    events.sort()
    return events


@dataclass
class AliasHazard:
    """A read that did not return what was written for that tensor."""
    tensor: str
    consumer: str
    cycle: int


def simulate_memory_plan(
    graph: Any, mem_result: Any, initial_env: dict[str, np.ndarray] | None = None
) -> list[AliasHazard]:
    """Replay the schedule's memory traffic against the planned physical arrays.

    Values are computed functionally first; this pass checks only whether the
    *storage* still holds them when each consumer needs them.  Because events
    are ordered by real cycle rather than by operation, an alias is judged
    exactly as the lifetime model judges it: a long-running producer may
    legitimately overwrite a buffer whose last reader finished earlier, even
    though the two operations overlap in time.

    Any hazard returned here means two tensors the planner believed had
    disjoint lifetimes in fact share a live address range (§10.1).
    """
    env = execute_graph(graph, dict(initial_env) if initial_env is not None else None)
    pools, slots = _pool_arrays(graph, mem_result)

    def _rows(name: str, size: int):
        """Row layout of a tensor in its slot: (rows, row length, row pitch).

        A padded tensor is not a contiguous block -- its rows sit ``pitch``
        words apart with a gap between them, which is the whole point of the
        padding.  Replaying it as a flat run of ``size`` words would read the
        gaps as data.
        """
        tensor = graph.get_tensor(name)
        pitch = tensor.row_pitch
        if len(tensor.shape) != 2 or pitch == int(tensor.shape[1]):
            return None
        return int(tensor.shape[0]), int(tensor.shape[1]), pitch

    def store(name: str) -> None:
        if name not in slots or name not in env:
            return
        pid, base, size = slots[name]
        flat = np.asarray(env[name], dtype=np.int64).ravel()
        rows = _rows(name, size)
        if rows is None:
            pools[pid][base:base + size] = flat[:size]
            return
        n_rows, cols, pitch = rows
        for r in range(n_rows):
            start = base + r * pitch
            pools[pid][start:start + cols] = flat[r * cols:(r + 1) * cols]

    def load(name: str) -> np.ndarray:
        pid, base, size = slots[name]
        tensor = graph.get_tensor(name)
        shape = tensor.shape or (size,)
        rows = _rows(name, size)
        if rows is None:
            return pools[pid][base:base + size].reshape(shape).astype(np.int32)
        n_rows, cols, pitch = rows
        out = np.empty((n_rows, cols), dtype=np.int64)
        for r in range(n_rows):
            start = base + r * pitch
            out[r] = pools[pid][start:start + cols]
        return out.reshape(shape).astype(np.int32)

    hazards: list[AliasHazard] = []
    for cycle, _prio, op_name, t_name, kind in _memory_events(graph):
        if t_name not in slots:
            continue
        if kind == "W":
            store(t_name)
        else:
            expected = np.asarray(env[t_name], dtype=np.int32)
            got = load(t_name)
            if not np.array_equal(got, expected.reshape(got.shape)):
                hazards.append(AliasHazard(t_name, op_name, cycle))

    # Outputs must survive to the end of the kernel.
    for t_name, tensor in graph.tensors.items():
        if tensor.is_output and t_name in slots:
            expected = np.asarray(env[t_name], dtype=np.int32)
            got = load(t_name)
            if not np.array_equal(got, expected.reshape(got.shape)):
                hazards.append(AliasHazard(t_name, "<output>", graph.makespan))
    return hazards


def verify_memory_plan_equivalence(
    graph: Any, mem_result: Any, initial_env: dict[str, np.ndarray] | None = None
) -> bool:
    """True iff no read in the schedule is corrupted by the alias layout.

    Catches packing errors that a pure dataflow re-execution cannot: replaying
    the same DAG in two topological orders is equal by construction, so it can
    never observe a buffer being overwritten while still live.
    """
    if not graph.schedule:
        raise ValueError("Graph must be scheduled to verify its memory plan.")
    return not simulate_memory_plan(graph, mem_result, initial_env)


# ── FIFO occupancy for streamed edges (§14) ──────────────────────────────

@dataclass
class FifoViolation:
    """A streamed edge whose FIFO under- or over-runs in the final schedule."""
    tensor: str
    cycle: int
    kind: str          # "underflow" | "overflow"
    detail: str


def verify_fifo_occupancy(graph: Any) -> list[FifoViolation]:
    """Check every streamed edge against the schedule that was actually chosen.

    A streamed tensor is never materialized, so it holds no pool and the alias
    replay cannot say anything about it.  Its correctness conditions are
    different and are checked here directly, against the *selected*
    configurations and start times rather than the ones the plan was sized for:

      * **no underflow** -- the consumer never reads a token the producer has
        not yet written, because this model has no stalls;
      * **no overflow**  -- the write-minus-read backlog never exceeds the
        depth the FIFO was sized to.

    Returns an empty list when every streamed edge is sound.
    """
    from barrierflow.analysis.streaming import _cumulative

    problems: list[FifoViolation] = []
    for tensor, plan in getattr(graph, "streamed_tensors", {}).items():
        if plan is None or plan.producer not in graph.schedule:
            continue
        if plan.consumer not in graph.schedule:
            continue
        pe = graph.get_schedule_entry(plan.producer)
        ce = graph.get_schedule_entry(plan.consumer)
        pcfg = graph.get_operation(plan.producer).configs[pe.config_index]
        ccfg = graph.get_operation(plan.consumer).configs[ce.config_index]

        writes = [(pe.start + rel, cum) for rel, cum in _cumulative(pcfg, tensor, True)]
        reads = [(ce.start + rel, cum) for rel, cum in _cumulative(ccfg, tensor, False)]
        if not writes or not reads:
            continue

        timeline: dict[int, list[int]] = {}
        for cycle, cum in writes:
            timeline.setdefault(cycle, [0, 0])[0] = cum
        for cycle, cum in reads:
            timeline.setdefault(cycle, [0, 0])[1] = cum

        written = consumed = 0
        for cycle in sorted(timeline):
            w, r = timeline[cycle]
            if w:
                written = w
            if r:
                consumed = r
            if consumed > written:
                problems.append(FifoViolation(
                    tensor, cycle, "underflow",
                    f"read {consumed} tokens but only {written} written"))
                break
            if written - consumed > plan.fifo_depth:
                problems.append(FifoViolation(
                    tensor, cycle, "overflow",
                    f"backlog {written - consumed} exceeds depth {plan.fifo_depth}"))
                break
    return problems
