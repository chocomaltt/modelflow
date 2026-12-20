from __future__ import annotations

from typing import Any

from mfcore.catalog import default_params
from mfcore.exports import DEFAULT_EXPORT_BY_FRAMEWORK
from mfcore.schemas import DatasetMeta, Edge, Graph, Node
from .layout import layout_graph

TEMPLATE_LIST: list[dict[str, Any]] = [
    {
        "name": "tabular_mlp_classifier",
        "label": "Tabular MLP Classifier",
        "description": "Balanced 2-hidden-layer neural network with BatchNorm and Dropout for tabular classification.",
        "kinds": ["tabular"],
        "tasks": ["binary", "multiclass"],
    },
    {
        "name": "tabular_mlp_regressor",
        "label": "Tabular MLP Regressor",
        "description": "Three-layer MLP for continuous regression targets.",
        "kinds": ["tabular"],
        "tasks": ["regression"],
    },
    {
        "name": "small_cnn",
        "label": "Small Image CNN",
        "description": "Conv-BatchNorm-ReLU-MaxPool blocks scaled to image dimensions, ending in GlobalAveragePooling2D.",
        "kinds": ["image"],
        "tasks": ["binary", "multiclass"],
    },
    {
        "name": "text_lstm",
        "label": "Text Bidirectional LSTM",
        "description": "Embedding -> Bidirectional LSTM -> Dropout -> Dense classifier for sequence/text tasks.",
        "kinds": ["text"],
        "tasks": ["binary", "multiclass"],
    },
    {
        "name": "text_conv1d",
        "label": "Text 1D CNN",
        "description": "Fast Embedding -> Conv1D -> GlobalAveragePooling1D classifier for text.",
        "kinds": ["text"],
        "tasks": ["binary", "multiclass"],
    },
]


def _make_chain(specs: list[tuple[str, str, dict[str, Any]]], framework: str) -> Graph:
    nodes: list[Node] = []
    edges: list[Edge] = []
    for idx, (nid, ntype, overrides) in enumerate(specs):
        params = {**default_params(ntype), **overrides}
        if ntype == "Trainer":
            params["framework"] = framework
            params["exports"] = DEFAULT_EXPORT_BY_FRAMEWORK[framework]
        nodes.append(Node(id=nid, type=ntype, params=params))
        if idx > 0:
            edges.append(Edge(id=f"e_{idx}", source=specs[idx - 1][0], target=nid))
    return layout_graph(Graph(nodes=nodes, edges=edges))


def build_template(
    name: str,
    dataset_id: str = "",
    meta: DatasetMeta | None = None,
    framework: str = "tensorflow",
) -> Graph:
    if framework not in ("tensorflow", "pytorch"):
        framework = "tensorflow"

    ds_param = {"dataset_id": dataset_id}

    if name == "tabular_mlp_classifier":
        n_feat = meta.input_shape[0] if meta and meta.input_shape else 16
        w1 = 64 if n_feat < 16 else 128
        w2 = 32 if n_feat < 16 else 64
        return _make_chain(
            [
                ("n1", "Dataset", ds_param),
                ("n2", "Dense", {"units": w1, "activation": "relu"}),
                ("n3", "BatchNormalization", {}),
                ("n4", "Dropout", {"rate": 0.2}),
                ("n5", "Dense", {"units": w2, "activation": "relu"}),
                ("n6", "Output", {}),
                ("n7", "Trainer", {"epochs": 15}),
            ],
            framework,
        )

    if name == "tabular_mlp_regressor":
        return _make_chain(
            [
                ("n1", "Dataset", ds_param),
                ("n2", "Dense", {"units": 128, "activation": "relu"}),
                ("n3", "Dense", {"units": 64, "activation": "relu"}),
                ("n4", "Dense", {"units": 32, "activation": "relu"}),
                ("n5", "Output", {}),
                ("n6", "Trainer", {"epochs": 20}),
            ],
            framework,
        )

    if name == "small_cnn":
        min_hw = min(meta.input_shape[:2]) if meta and len(meta.input_shape) >= 2 else 28
        n_blocks = 2 if min_hw < 32 else 3
        specs: list[tuple[str, str, dict[str, Any]]] = [("n1", "Dataset", ds_param)]
        idx = 2
        filters = 32
        for _ in range(n_blocks):
            specs.append((f"n{idx}", "Conv2D", {"filters": filters, "kernel_size": [3, 3], "padding": "same", "activation": "linear"}))
            idx += 1
            specs.append((f"n{idx}", "BatchNormalization", {}))
            idx += 1
            specs.append((f"n{idx}", "Activation", {"activation": "relu"}))
            idx += 1
            specs.append((f"n{idx}", "MaxPooling2D", {"pool_size": [2, 2], "strides": [2, 2], "padding": "valid"}))
            idx += 1
            filters = min(256, filters * 2)
        pool_head = "Flatten" if min_hw <= 32 else "GlobalAveragePooling2D"
        specs.append((f"n{idx}", pool_head, {}))
        idx += 1
        specs.append((f"n{idx}", "Dense", {"units": 128, "activation": "relu"}))
        idx += 1
        specs.append((f"n{idx}", "Dropout", {"rate": 0.3}))
        idx += 1
        specs.append((f"n{idx}", "Output", {}))
        idx += 1
        specs.append((f"n{idx}", "Trainer", {"epochs": 10}))
        return _make_chain(specs, framework)

    if name == "text_lstm":
        return _make_chain(
            [
                ("n1", "Dataset", ds_param),
                ("n2", "Embedding", {"input_dim": "auto", "output_dim": 64}),
                ("n3", "Bidirectional", {"cell": "lstm", "units": 64, "return_sequences": False}),
                ("n4", "Dropout", {"rate": 0.3}),
                ("n5", "Dense", {"units": 64, "activation": "relu"}),
                ("n6", "Output", {}),
                ("n7", "Trainer", {"epochs": 10}),
            ],
            framework,
        )

    if name == "text_conv1d":
        return _make_chain(
            [
                ("n1", "Dataset", ds_param),
                ("n2", "Embedding", {"input_dim": "auto", "output_dim": 64}),
                ("n3", "Conv1D", {"filters": 64, "kernel_size": 5, "padding": "same", "activation": "relu"}),
                ("n4", "GlobalAveragePooling1D", {}),
                ("n5", "Dropout", {"rate": 0.3}),
                ("n6", "Dense", {"units": 64, "activation": "relu"}),
                ("n7", "Output", {}),
                ("n8", "Trainer", {"epochs": 10}),
            ],
            framework,
        )

    raise ValueError(f"Unknown template {name!r}")
