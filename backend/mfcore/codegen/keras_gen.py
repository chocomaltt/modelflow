from __future__ import annotations

import json
import re
from typing import Any

from ..graph import analyze_topology
from ..schemas import DatasetMeta, Graph, ValidationResult


def _var(nid: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", nid)
    if clean and clean[0].isdigit():
        clean = "n_" + clean
    return f"x_{clean}"


def _pair(val: Any, default: tuple[int, int]) -> tuple[int, int]:
    if val is None:
        return default
    if isinstance(val, int) and not isinstance(val, bool):
        return (val, val)
    return (int(val[0]), int(val[1]))


def generate_keras_model_def(
    graph: Graph,
    meta: DatasetMeta,
    val_result: ValidationResult,
    mixed_precision: bool = False,
) -> str:
    topo, global_errors, incoming, _ = analyze_topology(graph)
    if global_errors:
        raise ValueError(f"Cannot generate Keras model for invalid graph: {global_errors}")

    node_map = {n.id: n for n in graph.nodes}
    resolved = val_result.resolved

    lines: list[str] = [
        "from __future__ import annotations",
        "",
        "import keras",
        "from keras import layers, regularizers",
        "",
        "",
        "def _reg(l1: float, l2: float):",
        "    if l1 > 0.0 and l2 > 0.0:",
        "        return regularizers.L1L2(l1=l1, l2=l2)",
        "    if l1 > 0.0:",
        "        return regularizers.L1(l1)",
        "    if l2 > 0.0:",
        "        return regularizers.L2(l2)",
        "    return None",
        "",
        "",
        "def build_model() -> keras.Model:",
    ]

    output_var = ""
    for nid in topo:
        node = node_map[nid]
        ntype = node.type
        p = node.params
        v = _var(nid)
        inc_vars = [_var(s) for s in incoming[nid]]

        if ntype == "Dataset":
            dtype = "int32" if (meta.kind == "text" or meta.input_dtype == "int32") else "float32"
            lines.append(
                f"    {v} = keras.Input(shape={tuple(meta.input_shape)!r}, dtype={dtype!r}, name={nid!r})"
            )
        elif ntype == "Trainer":
            continue
        elif ntype == "Dense":
            src = inc_vars[0]
            lines.append(
                f"    {v} = layers.Dense("
                f"units={int(p.get('units', 64))}, "
                f"activation={str(p.get('activation', 'relu'))!r}, "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"kernel_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r}), "
                f"name={nid!r})({src})"
            )
        elif ntype == "Conv1D":
            src = inc_vars[0]
            lines.append(
                f"    {v} = layers.Conv1D("
                f"filters={int(p.get('filters', 32))}, "
                f"kernel_size={int(p.get('kernel_size', 3))}, "
                f"strides={int(p.get('strides', 1))}, "
                f"padding={str(p.get('padding', 'same'))!r}, "
                f"dilation_rate={int(p.get('dilation_rate', 1))}, "
                f"activation={str(p.get('activation', 'relu'))!r}, "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"kernel_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r}), "
                f"name={nid!r})({src})"
            )
        elif ntype == "Conv2D":
            src = inc_vars[0]
            ks = _pair(p.get("kernel_size"), (3, 3))
            st = _pair(p.get("strides"), (1, 1))
            dl = _pair(p.get("dilation_rate"), (1, 1))
            lines.append(
                f"    {v} = layers.Conv2D("
                f"filters={int(p.get('filters', 32))}, "
                f"kernel_size={ks!r}, "
                f"strides={st!r}, "
                f"padding={str(p.get('padding', 'same'))!r}, "
                f"dilation_rate={dl!r}, "
                f"activation={str(p.get('activation', 'relu'))!r}, "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"kernel_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r}), "
                f"name={nid!r})({src})"
            )
        elif ntype == "MaxPooling1D":
            src = inc_vars[0]
            ps_1d = int(p.get("pool_size", 2))
            st_1d = int(p.get("strides", ps_1d)) if p.get("strides") is not None else ps_1d
            lines.append(
                f"    {v} = layers.MaxPooling1D("
                f"pool_size={ps_1d}, "
                f"strides={st_1d}, "
                f"padding={str(p.get('padding', 'valid'))!r}, "
                f"name={nid!r})({src})"
            )
        elif ntype == "MaxPooling2D":
            src = inc_vars[0]
            ps = _pair(p.get("pool_size"), (2, 2))
            st = _pair(p.get("strides"), (2, 2))
            lines.append(
                f"    {v} = layers.MaxPooling2D("
                f"pool_size={ps!r}, "
                f"strides={st!r}, "
                f"padding={str(p.get('padding', 'valid'))!r}, "
                f"name={nid!r})({src})"
            )
        elif ntype == "AveragePooling2D":
            src = inc_vars[0]
            ps = _pair(p.get("pool_size"), (2, 2))
            st = _pair(p.get("strides"), (2, 2))
            lines.append(
                f"    {v} = layers.AveragePooling2D("
                f"pool_size={ps!r}, "
                f"strides={st!r}, "
                f"padding={str(p.get('padding', 'valid'))!r}, "
                f"name={nid!r})({src})"
            )
        elif ntype == "GlobalAveragePooling1D":
            lines.append(f"    {v} = layers.GlobalAveragePooling1D(name={nid!r})({inc_vars[0]})")
        elif ntype == "GlobalAveragePooling2D":
            lines.append(f"    {v} = layers.GlobalAveragePooling2D(name={nid!r})({inc_vars[0]})")
        elif ntype == "Flatten":
            lines.append(f"    {v} = layers.Flatten(name={nid!r})({inc_vars[0]})")
        elif ntype == "Reshape":
            tshape = tuple(int(x) for x in p.get("target_shape", []))
            lines.append(f"    {v} = layers.Reshape(target_shape={tshape!r}, name={nid!r})({inc_vars[0]})")
        elif ntype == "Dropout":
            lines.append(f"    {v} = layers.Dropout(rate={float(p.get('rate', 0.3))!r}, name={nid!r})({inc_vars[0]})")
        elif ntype == "BatchNormalization":
            lines.append(
                f"    {v} = layers.BatchNormalization("
                f"momentum={float(p.get('momentum', 0.99))!r}, "
                f"epsilon={float(p.get('epsilon', 0.001))!r}, "
                f"name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "LayerNormalization":
            lines.append(
                f"    {v} = layers.LayerNormalization(epsilon={float(p.get('epsilon', 0.001))!r}, name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "Activation":
            lines.append(
                f"    {v} = layers.Activation({str(p.get('activation', 'relu'))!r}, name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "LeakyReLU":
            lines.append(
                f"    {v} = layers.LeakyReLU(negative_slope={float(p.get('negative_slope', 0.2))!r}, name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "Embedding":
            raw_dim = p.get("input_dim", "auto")
            in_dim = meta.vocab_size if raw_dim == "auto" or raw_dim is None else int(raw_dim)
            out_dim = int(p.get("output_dim", 64))
            lines.append(
                f"    {v} = layers.Embedding("
                f"input_dim={in_dim}, "
                f"output_dim={out_dim}, "
                f"embeddings_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r}), "
                f"name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "LSTM":
            lines.append(
                f"    {v} = layers.LSTM("
                f"units={int(p.get('units', 64))}, "
                f"return_sequences={bool(p.get('return_sequences', False))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"kernel_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r}), "
                f"name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "GRU":
            lines.append(
                f"    {v} = layers.GRU("
                f"units={int(p.get('units', 64))}, "
                f"return_sequences={bool(p.get('return_sequences', False))!r}, "
                f"reset_after=True, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"kernel_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r}), "
                f"name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "Bidirectional":
            cell = str(p.get("cell", "lstm")).lower()
            cls_name = "LSTM" if cell == "lstm" else "GRU"
            extra = "reset_after=True, " if cell == "gru" else ""
            lines.append(
                f"    {v} = layers.Bidirectional("
                f"layers.{cls_name}("
                f"units={int(p.get('units', 64))}, "
                f"return_sequences={bool(p.get('return_sequences', False))!r}, "
                f"{extra}"
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"kernel_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r})"
                f"), name={nid!r})({inc_vars[0]})"
            )
        elif ntype == "Add":
            args = ", ".join(inc_vars)
            lines.append(f"    {v} = layers.Add(name={nid!r})([{args}])")
        elif ntype == "Concatenate":
            args = ", ".join(inc_vars)
            lines.append(f"    {v} = layers.Concatenate(axis={int(p.get('axis', -1))}, name={nid!r})([{args}])")
        elif ntype == "Output":
            dtype_kw = ', dtype="float32"' if mixed_precision else ""
            lines.append(
                f"    {v} = layers.Dense("
                f"units={int(resolved['output_units'])}, "
                f"activation={str(resolved['output_activation'])!r}, "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"kernel_regularizer=_reg({float(p.get('l1', 0.0))!r}, {float(p.get('l2', 0.0))!r})"
                f"{dtype_kw}, name={nid!r})({inc_vars[0]})"
            )
            output_var = v

    ds_node = next(n for n in graph.nodes if n.type == "Dataset")
    lines.append(f"    return keras.Model(inputs={_var(ds_node.id)}, outputs={output_var}, name='modelflow_model')")
    lines.append("")
    return "\n".join(lines)


def generate_keras_train_py(
    graph: Graph,
    meta: DatasetMeta,
    val_result: ValidationResult,
) -> str:
    trainer = next(n for n in graph.nodes if n.type == "Trainer")
    tp = trainer.params
    resolved = val_result.resolved

    opt_id = str(tp.get("optimizer", "adam"))
    opt_params = dict(tp.get("optimizer_params") or {})
    lr = float(tp.get("learning_rate", 0.001))
    loss = str(resolved["loss"])
    metrics = list(resolved["metrics"])
    epochs = int(tp.get("epochs", 10))
    batch_size = int(tp.get("batch_size", 32))
    patience = int(tp.get("early_stopping_patience", 0))
    mixed = bool(tp.get("mixed_precision", False))
    seed = int(tp.get("seed", 42))

    return f'''from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import keras
from model_def import build_model


def make_optimizer():
    lr = {lr!r}
    params = {opt_params!r}
    opt = {opt_id!r}
    if opt == "sgd":
        return keras.optimizers.SGD(
            learning_rate=lr,
            momentum=float(params.get("momentum", 0.0)),
            nesterov=bool(params.get("nesterov", False)),
        )
    if opt == "adam":
        return keras.optimizers.Adam(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt == "adamw":
        return keras.optimizers.AdamW(
            learning_rate=lr,
            weight_decay=float(params.get("weight_decay", 0.004)),
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt == "rmsprop":
        return keras.optimizers.RMSprop(
            learning_rate=lr,
            rho=float(params.get("rho", 0.9)),
            momentum=float(params.get("momentum", 0.0)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt == "adagrad":
        return keras.optimizers.Adagrad(learning_rate=lr, epsilon=float(params.get("epsilon", 1e-7)))
    if opt == "adadelta":
        return keras.optimizers.Adadelta(
            learning_rate=lr,
            rho=float(params.get("rho", 0.95)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt == "adamax":
        return keras.optimizers.Adamax(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt == "nadam":
        return keras.optimizers.Nadam(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt == "lion":
        return keras.optimizers.Lion(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.99)),
        )
    raise ValueError(f"Unsupported optimizer: {{opt}}")


def main():
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    keras.utils.set_random_seed({seed!r})
    if {mixed!r}:
        keras.mixed_precision.set_global_policy("mixed_float16")

    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=here / "dataset.npz", help="Path to prepared dataset.npz")
    args = parser.parse_args()
    if not args.dataset.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {{args.dataset}}. Place dataset.npz beside train.py or pass --dataset <path>."
        )
    meta = json.loads((here / "meta.json").read_text()) if (here / "meta.json").exists() else {meta.model_dump()!r}
    data = np.load(args.dataset)
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_val = data["x_val"]
    y_val = data["y_val"]

    if meta.get("input_dtype") != "int32":
        scale = float(meta.get("scale", 1.0))
        x_train = x_train.astype("float32") * scale
        x_val = x_val.astype("float32") * scale

    loss_name = {loss!r}
    task = meta.get("task", "multiclass")
    num_classes = int(meta.get("num_classes", 2))
    if loss_name in ("categorical_crossentropy", "kl_divergence") and task == "multiclass":
        y_train = keras.utils.to_categorical(y_train, num_classes=num_classes)
        y_val = keras.utils.to_categorical(y_val, num_classes=num_classes)
    elif loss_name == "binary_crossentropy" or task == "regression":
        y_train = y_train.astype("float32")
        y_val = y_val.astype("float32")
        if y_train.ndim == 1:
            y_train = y_train[:, None]
            y_val = y_val[:, None]

    model = build_model()
    model.compile(optimizer=make_optimizer(), loss=loss_name, metrics={metrics!r})
    callbacks = []
    if {patience!r} > 0:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience={patience!r}, restore_best_weights=True))

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs={epochs!r},
        batch_size={batch_size!r},
        callbacks=callbacks,
    )
    model.save(here / "model.keras")
    print("Saved model.keras")


if __name__ == "__main__":
    main()
'''
