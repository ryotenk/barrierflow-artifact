from __future__ import annotations

import json
from typing import Any

from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.ir.operation import Operation, OpConfig, OpKind
from barrierflow.ir.access import RateModel
from barrierflow.models.op_templates import (
    make_matmul, make_reduce_sum, make_elementwise,
    make_broadcast_elementwise, make_copy,
)


def _parse_rate(value: Any) -> RateModel:
    if isinstance(value, RateModel):
        return value
    if isinstance(value, (int, float)):
        return RateModel.constant(float(value))
    if isinstance(value, dict):
        typ = value.get("type", "constant")
        if typ == "constant":
            return RateModel.constant(float(value.get("rate", 0.0)))
        if typ == "phased":
            return RateModel.phased([
                (int(p[0]), int(p[1]), float(p[2])) for p in value.get("phases", [])
            ])
    raise ValueError(f"Unsupported RateModel JSON value: {value!r}")


def _parse_rate_map(value: Any) -> dict[str, RateModel]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("read_rate/write_rate must be tensor-name dictionaries")
    return {str(k): _parse_rate(v) for k, v in value.items()}


def _parse_int_map(value: Any) -> dict[str, int]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(k): int(v) for k, v in value.items()}
    raise ValueError("first_read/last_read must be dictionaries")


def _template_operation(op_data: dict[str, Any]) -> Operation | None:
    kind = str(op_data.get("kind", "")).lower()
    params = dict(op_data.get("params", {}))
    lanes = op_data.get("lane_options")
    name = op_data["name"]
    inputs = op_data.get("inputs", [])
    outputs = op_data.get("outputs", [])
    bits = int(op_data.get("bits", params.pop("bits", 32)))

    if kind in {"gemm", "matmul"}:
        return make_matmul(name, inputs[0], inputs[1], outputs[0], bits=bits,
                           lane_options=lanes, **params)
    if kind in {"reduce", "reduce_sum"}:
        return make_reduce_sum(name, inputs[0], outputs[0], bits=bits,
                               lane_options=lanes, **params)
    if kind == "ewise":
        return make_elementwise(name, inputs, outputs[0], bits=bits,
                                lane_options=lanes, **params)
    if kind == "broadcast_ewise":
        regular = op_data.get("regular_inputs", inputs)
        broadcast = op_data.get("broadcast_inputs", [])
        return make_broadcast_elementwise(name, regular, broadcast, outputs[0],
                                          bits=bits, lane_options=lanes, **params)
    if kind == "copy":
        return make_copy(name, inputs[0], outputs[0], bits=bits,
                         lane_options=lanes, **params)
    return None


def load_graph(path_or_dict: str | dict[str, Any]) -> BarrierFlowGraph:
    """Parse a template-oriented or low-level JSON graph specification."""
    if isinstance(path_or_dict, str):
        with open(path_or_dict, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = path_or_dict

    graph = BarrierFlowGraph(name=data.get("name", "graph"))
    for td in data.get("tensors", []):
        graph.add_tensor(Tensor(
            name=td["name"], shape=tuple(td.get("shape", [])), bits=int(td.get("bits", 32)),
            producer=None, consumers=[], storage_candidates=[],
            is_input=bool(td.get("is_input", False)), is_output=bool(td.get("is_output", False)),
        ))

    for od in data.get("operations", []):
        op = _template_operation(od) if od.get("params") is not None and not od.get("configs") else None
        if op is None:
            configs = []
            for cd in od.get("configs", []):
                configs.append(OpConfig(
                    lanes=int(cd.get("lanes", 1)), latency=int(cd.get("latency", 1)),
                    dsp=int(cd.get("dsp", 0)), lut=int(cd.get("lut", 0)), ff=int(cd.get("ff", 0)),
                    local_bram=int(cd.get("local_bram", 0)), local_lutram=int(cd.get("local_lutram", 0)),
                    read_rate=_parse_rate_map(cd.get("read_rate")),
                    write_rate=_parse_rate_map(cd.get("write_rate")),
                    first_read=_parse_int_map(cd.get("first_read")),
                    last_read=_parse_int_map(cd.get("last_read")),
                    pipeline_latency=int(cd.get("pipeline_latency", 1)),
                    overhead=int(cd.get("overhead", 0)),
                ))
            kind_raw = str(od.get("kind", "ewise")).lower()
            try:
                kind = OpKind(kind_raw).value
            except ValueError:
                kind = kind_raw
            op = Operation(
                name=od["name"], kind=kind, inputs=list(od.get("inputs", [])),
                outputs=list(od.get("outputs", [])), configs=configs,
                metadata=dict(od.get("metadata", {})),
            )
        graph.add_operation(op)

    for dep in data.get("dependencies", []):
        graph.add_dependence(dep["producer"], dep["consumer"], delay=int(dep.get("delay", 0)))
    return graph


def validate_graph_json(data: dict[str, Any]) -> list[str]:
    errors = []
    for key in ("name", "tensors", "operations"):
        if key not in data:
            errors.append(f"Missing '{key}'")
    return errors
