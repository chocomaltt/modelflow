from __future__ import annotations

from pathlib import Path
import numpy as np

from mfcore.catalog import default_params
from mfcore.schemas import DatasetMeta, Edge, Graph, Node


def make_iris_npz(root: Path, n_features: int = 4) -> tuple[Path, DatasetMeta]:
    rng = np.random.default_rng(42)
    n_train, n_val = 120, 30
    y_train = np.arange(n_train) % 3
    y_val = np.arange(n_val) % 3
    x_train = rng.normal(size=(n_train, n_features)).astype(np.float32) + y_train[:, None] * 1.5
    x_val = rng.normal(size=(n_val, n_features)).astype(np.float32) + y_val[:, None] * 1.5
    npz_path = root / "prepared_iris.npz"
    np.savez(npz_path, x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val)
    meta = DatasetMeta(
        dataset_id="ds_iris_test",
        kind="tabular",
        task="multiclass",
        input_shape=[n_features],
        input_dtype="float32",
        num_classes=3,
        class_names=["setosa", "versicolor", "virginica"],
        scale=1.0,
        n_train=n_train,
        n_val=n_val,
    )
    return npz_path, meta


def make_image_npz(root: Path, h: int = 16, w: int = 16, c: int = 1, num_classes: int = 3) -> tuple[Path, DatasetMeta]:
    rng = np.random.default_rng(7)
    n_train, n_val = 96, 24
    y_train = np.arange(n_train) % num_classes
    y_val = np.arange(n_val) % num_classes
    x_train = rng.integers(0, 256, size=(n_train, h, w, c), dtype=np.uint8)
    x_val = rng.integers(0, 256, size=(n_val, h, w, c), dtype=np.uint8)
    npz_path = root / "prepared_img.npz"
    np.savez(npz_path, x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val)
    meta = DatasetMeta(
        dataset_id="ds_img_test",
        kind="image",
        task="multiclass",
        input_shape=[h, w, c],
        input_dtype="uint8",
        num_classes=num_classes,
        class_names=[f"c{i}" for i in range(num_classes)],
        scale=1.0 / 255.0,
        n_train=n_train,
        n_val=n_val,
    )
    return npz_path, meta


def make_text_npz(root: Path, seq_len: int = 20, vocab_size: int = 100) -> tuple[Path, DatasetMeta]:
    rng = np.random.default_rng(9)
    n_train, n_val = 80, 20
    y_train = (np.arange(n_train) % 2).astype(np.int64)
    y_val = (np.arange(n_val) % 2).astype(np.int64)
    x_train = rng.integers(1, vocab_size, size=(n_train, seq_len), dtype=np.int32)
    x_val = rng.integers(1, vocab_size, size=(n_val, seq_len), dtype=np.int32)
    npz_path = root / "prepared_txt.npz"
    np.savez(npz_path, x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val)
    meta = DatasetMeta(
        dataset_id="ds_txt_test",
        kind="text",
        task="binary",
        input_shape=[seq_len],
        input_dtype="int32",
        num_classes=2,
        class_names=["neg", "pos"],
        vocab_size=vocab_size,
        scale=1.0,
        n_train=n_train,
        n_val=n_val,
    )
    return npz_path, meta


def chain_graph(layers_spec: list[tuple[str, str, dict]], framework: str, exports: list[dict] | None = None, epochs: int = 3) -> Graph:
    nodes: list[Node] = []
    edges: list[Edge] = []
    for idx, (nid, ntype, params) in enumerate(layers_spec):
        merged = {**default_params(ntype), **params}
        if ntype == "Trainer":
            merged["framework"] = framework
            merged["epochs"] = epochs
            if exports is not None:
                merged["exports"] = exports
            elif framework == "pytorch":
                merged["exports"] = [{"format": "pt_state_dict", "quantization": "none", "options": {}}]
        nodes.append(Node(id=nid, type=ntype, params=merged))
        if idx > 0:
            edges.append(Edge(id=f"e{idx}", source=layers_spec[idx - 1][0], target=nid))
    return Graph(nodes=nodes, edges=edges)


def build_parity_cases(framework: str, tab_meta: DatasetMeta, img_meta: DatasetMeta, txt_meta: DatasetMeta) -> list[tuple[str, Graph, DatasetMeta]]:
    cases: list[tuple[str, Graph, DatasetMeta]] = []

    cases.append((
        "mlp",
        chain_graph([
            ("d", "Dataset", {"dataset_id": tab_meta.dataset_id}),
            ("h1", "Dense", {"units": 32, "activation": "relu"}),
            ("drop", "Dropout", {"rate": 0.2}),
            ("h2", "Dense", {"units": 16, "activation": "swish"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        tab_meta,
    ))

    cases.append((
        "cnn_valid",
        chain_graph([
            ("d", "Dataset", {"dataset_id": img_meta.dataset_id}),
            ("c1", "Conv2D", {"filters": 8, "kernel_size": [3, 3], "padding": "valid", "strides": [1, 1]}),
            ("p1", "MaxPooling2D", {"pool_size": [2, 2], "strides": [2, 2], "padding": "valid"}),
            ("fl", "Flatten", {}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        img_meta,
    ))

    cases.append((
        "cnn_same_stride2_dilation",
        chain_graph([
            ("d", "Dataset", {"dataset_id": img_meta.dataset_id}),
            ("c1", "Conv2D", {"filters": 8, "kernel_size": [3, 3], "padding": "same", "strides": [2, 2]}),
            ("c2", "Conv2D", {"filters": 12, "kernel_size": [3, 3], "padding": "same", "strides": [1, 1], "dilation_rate": [2, 2]}),
            ("gap", "GlobalAveragePooling2D", {}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        img_meta,
    ))

    cases.append((
        "cnn_avgpool",
        chain_graph([
            ("d", "Dataset", {"dataset_id": img_meta.dataset_id}),
            ("c1", "Conv2D", {"filters": 8, "kernel_size": [3, 3], "padding": "same"}),
            ("p1", "AveragePooling2D", {"pool_size": [2, 2], "strides": [2, 2], "padding": "valid"}),
            ("fl", "Flatten", {}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        img_meta,
    ))

    cases.append((
        "cnn_avgpool_same_odd",
        chain_graph([
            ("d", "Dataset", {"dataset_id": img_meta.dataset_id}),
            ("c1", "Conv2D", {"filters": 8, "kernel_size": [3, 3], "padding": "same"}),
            ("p1", "AveragePooling2D", {"pool_size": [3, 3], "strides": [1, 1], "padding": "same"}),
            ("gap", "GlobalAveragePooling2D", {}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        img_meta,
    ))

    cases.append((
        "conv1d_valid",
        chain_graph([
            ("d", "Dataset", {"dataset_id": txt_meta.dataset_id}),
            ("emb", "Embedding", {"output_dim": 16}),
            ("c1", "Conv1D", {"filters": 12, "kernel_size": 3, "strides": 1, "padding": "valid"}),
            ("p1", "MaxPooling1D", {"pool_size": 2, "strides": 2, "padding": "valid"}),
            ("gap", "GlobalAveragePooling1D", {}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        txt_meta,
    ))

    cases.append((
        "conv1d_same",
        chain_graph([
            ("d", "Dataset", {"dataset_id": txt_meta.dataset_id}),
            ("emb", "Embedding", {"output_dim": 16}),
            ("c1", "Conv1D", {"filters": 12, "kernel_size": 4, "strides": 2, "padding": "same"}),
            ("p1", "MaxPooling1D", {"pool_size": 2, "strides": 2, "padding": "same"}),
            ("fl", "Flatten", {}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        txt_meta,
    ))

    cases.append((
        "lstm_seq_false",
        chain_graph([
            ("d", "Dataset", {"dataset_id": txt_meta.dataset_id}),
            ("emb", "Embedding", {"output_dim": 16}),
            ("l1", "LSTM", {"units": 12, "return_sequences": False}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        txt_meta,
    ))

    cases.append((
        "lstm_seq_true",
        chain_graph([
            ("d", "Dataset", {"dataset_id": txt_meta.dataset_id}),
            ("emb", "Embedding", {"output_dim": 16}),
            ("l1", "LSTM", {"units": 12, "return_sequences": True}),
            ("l2", "LSTM", {"units": 8, "return_sequences": False}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        txt_meta,
    ))

    cases.append((
        "gru_seq",
        chain_graph([
            ("d", "Dataset", {"dataset_id": txt_meta.dataset_id}),
            ("emb", "Embedding", {"output_dim": 16}),
            ("g1", "GRU", {"units": 12, "return_sequences": True}),
            ("g2", "GRU", {"units": 8, "return_sequences": False}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        txt_meta,
    ))

    cases.append((
        "bi_lstm",
        chain_graph([
            ("d", "Dataset", {"dataset_id": txt_meta.dataset_id}),
            ("emb", "Embedding", {"output_dim": 16}),
            ("b1", "Bidirectional", {"cell": "lstm", "units": 8, "return_sequences": False}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        txt_meta,
    ))

    cases.append((
        "bi_gru_seq",
        chain_graph([
            ("d", "Dataset", {"dataset_id": txt_meta.dataset_id}),
            ("emb", "Embedding", {"output_dim": 16}),
            ("b1", "Bidirectional", {"cell": "gru", "units": 8, "return_sequences": True}),
            ("gap", "GlobalAveragePooling1D", {}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        txt_meta,
    ))

    default_exports = (
        [{"format": "pt_state_dict", "quantization": "none", "options": {}}]
        if framework == "pytorch"
        else [{"format": "keras", "quantization": "none", "options": {}}]
    )

    # Branch: Add
    add_nodes = [
        Node(id="d", type="Dataset", params={"dataset_id": tab_meta.dataset_id}),
        Node(id="p", type="Dense", params={**default_params("Dense"), "units": 16}),
        Node(id="b1", type="Dense", params={**default_params("Dense"), "units": 8}),
        Node(id="b2", type="Dense", params={**default_params("Dense"), "units": 8}),
        Node(id="add", type="Add"),
        Node(id="out", type="Output", params=default_params("Output")),
        Node(id="tr", type="Trainer", params={**default_params("Trainer"), "framework": framework, "exports": default_exports}),
    ]
    add_edges = [
        Edge(id="e1", source="d", target="p"),
        Edge(id="e2", source="p", target="b1"),
        Edge(id="e3", source="p", target="b2"),
        Edge(id="e4", source="b1", target="add"),
        Edge(id="e5", source="b2", target="add"),
        Edge(id="e6", source="add", target="out"),
        Edge(id="e7", source="out", target="tr"),
    ]
    cases.append(("branch_add", Graph(nodes=add_nodes, edges=add_edges), tab_meta))

    # Branch: Concatenate
    cat_nodes = [
        Node(id="d", type="Dataset", params={"dataset_id": img_meta.dataset_id}),
        Node(id="c0", type="Conv2D", params={**default_params("Conv2D"), "filters": 8, "padding": "same"}),
        Node(id="c1", type="Conv2D", params={**default_params("Conv2D"), "filters": 4, "kernel_size": [1, 1], "padding": "same"}),
        Node(id="c2", type="Conv2D", params={**default_params("Conv2D"), "filters": 6, "kernel_size": [3, 3], "padding": "same"}),
        Node(id="cat", type="Concatenate", params={"axis": -1}),
        Node(id="gap", type="GlobalAveragePooling2D"),
        Node(id="out", type="Output", params=default_params("Output")),
        Node(id="tr", type="Trainer", params={**default_params("Trainer"), "framework": framework, "exports": default_exports}),
    ]
    cat_edges = [
        Edge(id="e1", source="d", target="c0"),
        Edge(id="e2", source="c0", target="c1"),
        Edge(id="e3", source="c0", target="c2"),
        Edge(id="e4", source="c1", target="cat"),
        Edge(id="e5", source="c2", target="cat"),
        Edge(id="e6", source="cat", target="gap"),
        Edge(id="e7", source="gap", target="out"),
        Edge(id="e8", source="out", target="tr"),
    ]
    cases.append(("branch_concat", Graph(nodes=cat_nodes, edges=cat_edges), img_meta))

    # Norms + Reshape + LeakyReLU + Activation
    cases.append((
        "norms_acts_reshape",
        chain_graph([
            ("d", "Dataset", {"dataset_id": img_meta.dataset_id}),
            ("rs", "Reshape", {"target_shape": [8, 8, 4]}),
            ("bn", "BatchNormalization", {}),
            ("ln", "LayerNormalization", {}),
            ("lk", "LeakyReLU", {"negative_slope": 0.1}),
            ("act", "Activation", {"activation": "gelu"}),
            ("fl", "Flatten", {}),
            ("fc", "Dense", {"units": 10, "activation": "mish"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ], framework),
        img_meta,
    ))

    return cases
