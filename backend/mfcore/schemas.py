from __future__ import annotations

import re
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

NODE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

FrameworkName = Literal["tensorflow", "pytorch"]
TaskType = Literal["binary", "multiclass", "regression"]
DatasetKind = Literal["tabular", "image", "text"]


class Position(BaseModel):
    x: float = 0.0
    y: float = 0.0


class Node(BaseModel):
    id: str
    type: str
    position: Position = Field(default_factory=Position)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def check_id(cls, v: str) -> str:
        if not NODE_ID_RE.match(v):
            raise ValueError(f"Invalid node id {v!r}: must match ^[A-Za-z0-9_-]{{1,40}}$")
        return v


class Edge(BaseModel):
    id: str
    source: str
    target: str


class Graph(BaseModel):
    version: int = 1
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)


class ExportSpec(BaseModel):
    format: str
    quantization: str = "none"
    options: dict[str, Any] = Field(default_factory=dict)


class DatasetMeta(BaseModel):
    dataset_id: str | None = None
    name: str | None = None
    kind: DatasetKind
    task: TaskType
    input_shape: list[int]
    input_dtype: str = "float32"
    num_classes: int = 0
    class_names: list[str] = Field(default_factory=list)
    n_targets: int = 1
    vocab_size: int = 0
    scale: float = 1.0
    n_train: int = 0
    n_val: int = 0
    feature_names: list[str] = Field(default_factory=list)
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)


class NodeValidation(BaseModel):
    output_shape: list[int | None] | None = None
    params: int = 0
    trainable_params: int = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    valid: bool
    nodes: dict[str, NodeValidation] = Field(default_factory=dict)
    global_errors: list[str] = Field(default_factory=list)
    total_params: int = 0
    trainable_params: int = 0
    topo_order: list[str] = Field(default_factory=list)
    resolved: dict[str, Any] = Field(default_factory=dict)


class ExportResult(BaseModel):
    format: str
    quantization: str
    file: str
    size_bytes: int
    baseline_size_bytes: int = 0
    metric_name: str | None = None
    metric_value: float | None = None
    baseline_metric_value: float | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class FrameworkCapability(BaseModel):
    available: bool
    version: str | None = None
    gpus: list[str] = Field(default_factory=list)
    formats: dict[str, list[str]] = Field(default_factory=dict)
    error: str | None = None


class FixOp(BaseModel):
    op: Literal[
        "set_param",
        "insert_after",
        "insert_between",
        "replace_node",
        "remove_node",
        "apply_template",
    ]
    node_id: str | None = None
    source_id: str | None = None
    target_id: str | None = None
    param: str | None = None
    value: Any = None
    layer_type: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    template: str | None = None


class Suggestion(BaseModel):
    id: str
    severity: Literal["error", "warning", "tip"]
    node_id: str | None = None
    message: str
    fix: FixOp | None = None


class NextLayerCandidate(BaseModel):
    type: str
    label: str
    category: str
    reason: str
    params: dict[str, Any] = Field(default_factory=dict)
