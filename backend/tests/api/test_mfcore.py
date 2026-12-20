from __future__ import annotations

import ast
import pytest

from mfcore.catalog import default_params, get_catalog
from mfcore.codegen.keras_gen import generate_keras_model_def, generate_keras_train_py
from mfcore.codegen.torch_gen import generate_torch_model_def, generate_torch_train_py
from mfcore.exports import export_filename, is_valid_export_spec
from mfcore.graph import validate_graph
from mfcore.schemas import DatasetMeta, Edge, Graph, Node


def _tab_meta(task="multiclass", num_classes=3, n_features=4) -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_tab",
        kind="tabular",
        task=task,
        input_shape=[n_features],
        input_dtype="float32",
        num_classes=num_classes if task != "regression" else 0,
        n_targets=1,
        n_train=120,
        n_val=30,
    )


def _img_meta(h=28, w=28, c=1, num_classes=10) -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_img",
        kind="image",
        task="multiclass",
        input_shape=[h, w, c],
        input_dtype="uint8",
        num_classes=num_classes,
        scale=1.0 / 255.0,
        n_train=1000,
        n_val=200,
    )


def _txt_meta(max_len=50, vocab_size=5000) -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_txt",
        kind="text",
        task="binary",
        input_shape=[max_len],
        input_dtype="int32",
        num_classes=2,
        vocab_size=vocab_size,
        n_train=500,
        n_val=100,
    )


def _chain(nodes_spec: list[tuple[str, str, dict]], framework="tensorflow") -> Graph:
    nodes = []
    edges = []
    for idx, (nid, ntype, params) in enumerate(nodes_spec):
        merged = {**default_params(ntype), **params}
        if ntype == "Trainer":
            merged["framework"] = framework
            if framework == "pytorch" and "exports" not in params:
                merged["exports"] = [{"format": "pt_state_dict", "quantization": "none", "options": {}}]
        nodes.append(Node(id=nid, type=ntype, params=merged))
        if idx > 0:
            edges.append(Edge(id=f"e{idx}", source=nodes_spec[idx - 1][0], target=nid))
    return Graph(nodes=nodes, edges=edges)


def test_catalog_structure():
    cat = get_catalog()
    assert len(cat["layers"]) >= 22
    assert any(o["id"] == "lion" and o["frameworks"] == ["tensorflow"] for o in cat["optimizers"])


def test_mlp_auto_resolution_and_codegen():
    g = _chain([
        ("n-1", "Dataset", {"dataset_id": "ds_tab"}),
        ("n-2", "Dense", {"units": 16, "activation": "relu"}),
        ("n-3", "Output", {}),
        ("n-4", "Trainer", {}),
    ])
    meta = _tab_meta(task="multiclass", num_classes=3, n_features=4)
    res = validate_graph(g, meta)
    assert res.valid
    assert res.nodes["n-2"].output_shape == [16]
    assert res.nodes["n-2"].params == 4 * 16 + 16
    assert res.nodes["n-3"].output_shape == [3]
    assert res.nodes["n-3"].params == 16 * 3 + 3
    assert res.resolved["output_activation"] == "softmax"
    assert res.resolved["loss"] == "sparse_categorical_crossentropy"

    # Both codegens parse cleanly
    ast.parse(generate_keras_model_def(g, meta, res))
    ast.parse(generate_keras_train_py(g, meta, res))

    g_pt = _chain([
        ("n-1", "Dataset", {"dataset_id": "ds_tab"}),
        ("n-2", "Dense", {"units": 16, "activation": "relu"}),
        ("n-3", "Output", {}),
        ("n-4", "Trainer", {}),
    ], framework="pytorch")
    res_pt = validate_graph(g_pt, meta)
    assert res_pt.valid
    ast.parse(generate_torch_model_def(g_pt, meta, res_pt))
    ast.parse(generate_torch_train_py(g_pt, meta, res_pt))


def test_conv2d_and_pooling_shapes():
    g = _chain([
        ("d", "Dataset", {"dataset_id": "ds_img"}),
        ("c1", "Conv2D", {"filters": 16, "kernel_size": [3, 3], "padding": "valid", "strides": [1, 1]}),
        ("p1", "MaxPooling2D", {"pool_size": [2, 2], "strides": [2, 2], "padding": "valid"}),
        ("bn", "BatchNormalization", {}),
        ("gap", "GlobalAveragePooling2D", {}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    meta = _img_meta(28, 28, 1, 10)
    res = validate_graph(g, meta)
    assert res.valid
    assert res.nodes["c1"].output_shape == [26, 26, 16]
    assert res.nodes["p1"].output_shape == [13, 13, 16]
    assert res.nodes["bn"].params == 64
    assert res.nodes["bn"].trainable_params == 32
    assert res.nodes["gap"].output_shape == [16]


def test_torch_avgpool_same_restriction():
    g = _chain([
        ("d", "Dataset", {"dataset_id": "ds_img"}),
        ("p1", "AveragePooling2D", {"pool_size": [2, 2], "strides": [2, 2], "padding": "same"}),
        ("fl", "Flatten", {}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ], framework="pytorch")
    res = validate_graph(g, _img_meta(28, 28, 1, 10))
    assert not res.valid
    assert any("AveragePooling2D" in e for e in res.nodes["p1"].errors)

    # Stride 1 + odd kernel 3x3 is allowed
    g.nodes[1].params["pool_size"] = [3, 3]
    g.nodes[1].params["strides"] = [1, 1]
    res2 = validate_graph(g, _img_meta(28, 28, 1, 10))
    assert res2.valid


def test_text_embedding_and_rnn_param_differences():
    g_tf = _chain([
        ("d", "Dataset", {"dataset_id": "ds_txt"}),
        ("emb", "Embedding", {"output_dim": 32}),
        ("lstm", "LSTM", {"units": 16, "return_sequences": True}),
        ("bi", "Bidirectional", {"cell": "gru", "units": 8, "return_sequences": False}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ], framework="tensorflow")
    meta = _txt_meta(50, 1000)
    res_tf = validate_graph(g_tf, meta)
    assert res_tf.valid
    assert res_tf.nodes["emb"].output_shape == [50, 32]
    assert res_tf.nodes["emb"].params == 1000 * 32
    assert res_tf.nodes["lstm"].output_shape == [50, 16]
    assert res_tf.nodes["lstm"].params == 4 * (16 * (32 + 16) + 16)
    assert res_tf.nodes["bi"].output_shape == [16]
    assert res_tf.nodes["bi"].params == 2 * 3 * (8 * (16 + 8) + 2 * 8)

    g_pt = _chain([
        ("d", "Dataset", {"dataset_id": "ds_txt"}),
        ("emb", "Embedding", {"output_dim": 32}),
        ("lstm", "LSTM", {"units": 16, "return_sequences": True}),
        ("bi", "Bidirectional", {"cell": "gru", "units": 8, "return_sequences": False}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ], framework="pytorch")
    res_pt = validate_graph(g_pt, meta)
    assert res_pt.valid
    assert res_pt.nodes["lstm"].params == 4 * (16 * (32 + 16) + 2 * 16)


def test_branching_add_and_concatenate():
    nodes = [
        Node(id="d", type="Dataset", params={"dataset_id": "ds_tab"}),
        Node(id="a", type="Dense", params={**default_params("Dense"), "units": 16}),
        Node(id="b", type="Dense", params={**default_params("Dense"), "units": 16}),
        Node(id="c", type="Dense", params={**default_params("Dense"), "units": 8}),
        Node(id="add", type="Add"),
        Node(id="cat", type="Concatenate", params={"axis": -1}),
        Node(id="out", type="Output", params=default_params("Output")),
        Node(id="tr", type="Trainer", params=default_params("Trainer")),
    ]
    edges = [
        Edge(id="e1", source="d", target="a"),
        Edge(id="e2", source="d", target="b"),
        Edge(id="e3", source="d", target="c"),
        Edge(id="e4", source="a", target="add"),
        Edge(id="e5", source="b", target="add"),
        Edge(id="e6", source="add", target="cat"),
        Edge(id="e7", source="c", target="cat"),
        Edge(id="e8", source="cat", target="out"),
        Edge(id="e9", source="out", target="tr"),
    ]
    g = Graph(nodes=nodes, edges=edges)
    res = validate_graph(g, _tab_meta())
    assert res.valid
    assert res.nodes["add"].output_shape == [16]
    assert res.nodes["cat"].output_shape == [24]


def test_topology_and_export_errors():
    # Cycle
    g = _chain([
        ("d", "Dataset", {"dataset_id": "ds_tab"}),
        ("a", "Dense", {}),
        ("b", "Dense", {}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    g.edges.append(Edge(id="cyc", source="b", target="a"))
    res = validate_graph(g, _tab_meta())
    assert not res.valid
    assert any("cycle" in e.lower() for e in res.global_errors)

    # Disconnected node
    g2 = _chain([
        ("d", "Dataset", {"dataset_id": "ds_tab"}),
        ("a", "Dense", {}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    g2.nodes.append(Node(id="orphan", type="Dense", params=default_params("Dense")))
    res2 = validate_graph(g2, _tab_meta())
    assert not res2.valid
    assert any("orphan" in e for e in res2.global_errors)

    # Invalid export combo
    ok, msg = is_valid_export_spec("tensorflow", "tflite", "bfloat16")
    assert not ok
    assert export_filename("tensorflow", "tflite", "dynamic") == "model_dynamic.tflite"

    # Lion on pytorch rejected
    g3 = _chain([
        ("d", "Dataset", {"dataset_id": "ds_tab"}),
        ("a", "Dense", {}),
        ("out", "Output", {}),
        ("tr", "Trainer", {"optimizer": "lion"}),
    ], framework="pytorch")
    res3 = validate_graph(g3, _tab_meta())
    assert not res3.valid
    assert any("lion" in e.lower() for e in res3.nodes["tr"].errors)
