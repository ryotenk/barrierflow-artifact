from __future__ import annotations

import json
from typing import Any

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.models.resource_model import compute_resource_usage


def emit_schedule_json(
    graph: BarrierFlowGraph,
    memory_plan_result: Any,
    target: Any,
    output_path: str | None = None,
    *,
    solver_status: str | None = None,
) -> dict[str, Any]:
    """Emit the complete Python-core physical design description."""
    from barrierflow.analysis.port_pressure import (
        compute_peak_demand, compute_peak_concurrent_demand,
    )

    alloc_map = {a.tensor_name: a for a in getattr(memory_plan_result, "alias_allocations", [])}
    memories = []
    for pid, plan in memory_plan_result.pool_plans.items():
        tensors = []
        for t, assigned in memory_plan_result.pool_assignments.items():
            if assigned != pid:
                continue
            tensor = graph.get_tensor(t)
            alloc = alloc_map.get(t)
            tensors.append({
                "name": t,
                "shape": list(tensor.shape),
                "word_width": tensor.word_width,
                "size_words": tensor.depth,
                "base_address": alloc.base_address if alloc else 0,
            })
        pool_tensors = [t for t, a in memory_plan_result.pool_assignments.items() if a == pid]
        peak_r, peak_w = compute_peak_demand(graph, pool_tensors) if pool_tensors else (0.0, 0.0)
        peak_c = compute_peak_concurrent_demand(graph, pool_tensors) if pool_tensors else 0.0
        memories.append({
            "pool_id": pid,
            "memory_class": plan.memory_class,
            # Peak simultaneous demand the planner proved this pool must serve.
            # The RTL request width is sized from this, so the hardware is built
            # for exactly the traffic the legality proof covers.
            "peak_read": int(peak_r),
            "peak_write": int(peak_w),
            "peak_requests": int(peak_c),
            "word_width": plan.word_width,
            "physical_depth": plan.physical_depth,
            "banks": plan.banks,
            "replicas": plan.replicas,
            "replication_policy": plan.replication_policy.value if plan.replication_policy else None,
            "bank_function": plan.bank_function,
            "routing": getattr(plan, "routing", "crossbar"),
            "runs": getattr(plan, "runs", 1),
            "deal_static": bool(getattr(plan, "deal_static", False)),
            "strides": list(getattr(plan, "strides", (1, 1))),
            "local_address_function": "physical_addr // banks",
            "bram_tiles": plan.bram,
            "lut_overhead": plan.lut,
            "tensors": tensors,
        })

    ops = []
    for name, entry in sorted(graph.schedule.items(), key=lambda kv: (kv[1].start, kv[0])):
        op = graph.get_operation(name)
        cfg = op.configs[entry.config_index]
        ops.append({
            "name": name,
            "kind": op.kind,
            "config_index": entry.config_index,
            "lanes": cfg.lanes,
            "start_cycle": entry.start,
            "finish_cycle": entry.finish,
            "latency": cfg.latency,
            "engine": op.engine,
            "resources": {
                "dsp": cfg.dsp,
                "lut": cfg.lut,
                "ff": cfg.ff,
                "local_bram": cfg.local_bram,
                "local_lutram_luts": cfg.local_lutram,
            },
            "metadata": op.metadata,
        })

    usage = compute_resource_usage(graph, memory_plan_result)
    data = {
        "target": getattr(target, "name", "unknown"),
        "clock_ns": getattr(target, "clock_ns", 10.0),
        "memories": memories,
        "ops": ops,
        "dependencies": [
            {
                "producer": u,
                "consumer": v,
                "delay": graph.get_delay(u, v),
                "streamed": graph.is_stream_edge(u, v),
                "stream_offset": graph.stream_offset(u, v),
            }
            for u, v in graph.edges
        ],
        "fifos": [
            {
                "tensor": t,
                "producer": plan.producer,
                "consumer": plan.consumer,
                "depth_words": plan.fifo_depth,
                "word_width": plan.word_width,
                "start_offset": plan.offset,
            }
            for t, plan in getattr(graph, "streamed_tensors", {}).items()
            if plan is not None
        ],
        "schedule_metadata": {
            "makespan": graph.makespan,
            "solver_status": solver_status,
            "external_bram": memory_plan_result.total_bram,
            "total_bram": usage.bram,
            "total_dsp": usage.dsp,
            "total_lut": usage.lut,
            "total_ff": usage.ff,
            "total_lutram_luts": usage.lutram,
        },
    }
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    return data


def load_schedule_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_schedule_json(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in ("target", "clock_ns", "memories", "ops", "schedule_metadata"):
        if key not in data:
            errors.append(f"Missing '{key}'")
    if errors:
        return errors

    pool_ids = set()
    tensor_names = set()
    recomputed_external_bram = 0
    for mem in data["memories"]:
        pid = mem.get("pool_id")
        if not pid:
            errors.append("Memory missing pool_id")
            continue
        if pid in pool_ids:
            errors.append(f"Duplicate pool_id {pid}")
        pool_ids.add(pid)
        depth = int(mem.get("physical_depth", 0))
        banks = int(mem.get("banks", 0))
        if depth < 0 or banks <= 0:
            errors.append(f"Invalid dimensions for pool {pid}")
        recomputed_external_bram += int(mem.get("bram_tiles", 0))
        for t in mem.get("tensors", []):
            name = t.get("name")
            tensor_names.add(name)
            base = int(t.get("base_address", 0))
            size = int(t.get("size_words", 0))
            if base < 0 or size < 0 or base + size > depth:
                errors.append(f"Tensor {name} does not fit in pool {pid}")

    ops = {op.get("name"): op for op in data["ops"]}
    if len(ops) != len(data["ops"]):
        errors.append("Duplicate/missing operation names")
    for dep in data.get("dependencies", []):
        u, v = dep.get("producer"), dep.get("consumer")
        if u not in ops or v not in ops:
            errors.append(f"Dependency references missing operation: {u}->{v}")
            continue
        if dep.get("streamed"):
            # eq 65: the consumer trails the producer's first token rather than
            # waiting for it to finish.
            offset = int(dep.get("stream_offset") or 0)
            if int(ops[u]["start_cycle"]) + offset > int(ops[v]["start_cycle"]):
                errors.append(f"Stream offset violation: {u}->{v}")
        elif int(ops[u]["finish_cycle"]) + int(dep.get("delay", 0)) > int(ops[v]["start_cycle"]):
            errors.append(f"Precedence violation: {u}->{v}")

    md = data["schedule_metadata"]
    if int(md.get("external_bram", -1)) != recomputed_external_bram:
        errors.append("external_bram does not equal sum of pool BRAM")
    if data["ops"]:
        max_finish = max(int(op["finish_cycle"]) for op in data["ops"])
        if int(md.get("makespan", -1)) != max_finish:
            errors.append("makespan does not equal latest operation finish")
    return errors
