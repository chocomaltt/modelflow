from __future__ import annotations

import math
from typing import Any

from mfcore.catalog import LAYER_BY_TYPE, OPTIMIZER_BY_ID
from mfcore.exports import DEFAULT_EXPORT_BY_FRAMEWORK, is_valid_export_spec
from mfcore.graph import analyze_topology, validate_graph
from mfcore.schemas import DatasetMeta, FixOp, Graph, Suggestion, ValidationResult
from mfcore.shapes import _as_float, _as_int


def analyze_suggestions(
    graph: Graph,
    meta: DatasetMeta | None,
    val: ValidationResult | None = None,
    capabilities: dict[str, Any] | None = None,
) -> list[Suggestion]:
    if val is None:
        val = validate_graph(graph, meta, capabilities)

    suggestions: list[Suggestion] = []
    node_map = {n.id: n for n in graph.nodes}
    _, _, incoming, outgoing = analyze_topology(graph)

    trainer = next((n for n in graph.nodes if n.type == "Trainer"), None)
    output_node = next((n for n in graph.nodes if n.type == "Output"), None)
    ds_node = next((n for n in graph.nodes if n.type == "Dataset"), None)
    framework = str(trainer.params.get("framework", "tensorflow")) if trainer else "tensorflow"

    # Rule: Output / Task / Loss / Activation mismatches
    if meta is not None and output_node is not None and trainer is not None:
        expected_units = 1 if meta.task == "binary" else (meta.num_classes if meta.task == "multiclass" else meta.n_targets)
        raw_units = output_node.params.get("units", "auto")
        if raw_units != "auto" and raw_units is not None:
            try:
                if int(raw_units) != expected_units:
                    suggestions.append(
                        Suggestion(
                            id="output_units_mismatch",
                            severity="error",
                            node_id=output_node.id,
                            message=f"Output units ({raw_units}) do not match dataset target size ({expected_units} for {meta.task}).",
                            fix=FixOp(op="set_param", node_id=output_node.id, param="units", value="auto"),
                        )
                    )
            except (TypeError, ValueError):
                pass

        out_act = val.resolved.get("output_activation", "auto")
        loss = val.resolved.get("loss", "auto")

        if meta.task == "binary":
            if out_act == "softmax":
                suggestions.append(
                    Suggestion(
                        id="binary_softmax_mismatch",
                        severity="error",
                        node_id=output_node.id,
                        message="Binary task with 1 unit should use 'sigmoid' output activation instead of 'softmax'.",
                        fix=FixOp(op="set_param", node_id=output_node.id, param="activation", value="auto"),
                    )
                )
            if loss in ("mse", "mae", "huber", "categorical_crossentropy", "sparse_categorical_crossentropy"):
                suggestions.append(
                    Suggestion(
                        id="binary_loss_mismatch",
                        severity="warning",
                        node_id=trainer.id,
                        message=f"Loss {loss!r} is unusual for binary classification; consider 'binary_crossentropy'.",
                        fix=FixOp(op="set_param", node_id=trainer.id, param="loss", value="auto"),
                    )
                )
        elif meta.task == "multiclass":
            if out_act == "sigmoid":
                suggestions.append(
                    Suggestion(
                        id="multiclass_sigmoid_mismatch",
                        severity="error",
                        node_id=output_node.id,
                        message="Multiclass classification should use 'softmax' output activation instead of 'sigmoid'.",
                        fix=FixOp(op="set_param", node_id=output_node.id, param="activation", value="auto"),
                    )
                )
            if loss in ("binary_crossentropy", "mse", "mae", "huber"):
                suggestions.append(
                    Suggestion(
                        id="multiclass_loss_mismatch",
                        severity="error",
                        node_id=trainer.id,
                        message=f"Loss {loss!r} does not match multiclass classification; switch to 'sparse_categorical_crossentropy'.",
                        fix=FixOp(op="set_param", node_id=trainer.id, param="loss", value="auto"),
                    )
                )
            elif loss == "categorical_crossentropy":
                suggestions.append(
                    Suggestion(
                        id="prefer_sparse_ce",
                        severity="tip",
                        node_id=trainer.id,
                        message="Labels are stored as integer class indices; 'sparse_categorical_crossentropy' avoids one-hot encoding overhead.",
                        fix=FixOp(op="set_param", node_id=trainer.id, param="loss", value="sparse_categorical_crossentropy"),
                    )
                )
        elif meta.task == "regression":
            if out_act in ("softmax", "sigmoid"):
                suggestions.append(
                    Suggestion(
                        id="regression_activation_mismatch",
                        severity="error",
                        node_id=output_node.id,
                        message=f"Regression output should use 'linear' activation instead of {out_act!r}.",
                        fix=FixOp(op="set_param", node_id=output_node.id, param="activation", value="auto"),
                    )
                )
            if "crossentropy" in loss:
                suggestions.append(
                    Suggestion(
                        id="regression_loss_mismatch",
                        severity="error",
                        node_id=trainer.id,
                        message=f"Crossentropy loss ({loss}) cannot be used for regression; switch to 'mse' or 'mae'.",
                        fix=FixOp(op="set_param", node_id=trainer.id, param="loss", value="auto"),
                    )
                )

    # Per-node structural and shape rules
    for nid in val.topo_order:
        node = node_map[nid]
        ntype = node.type
        inc = incoming.get(nid, [])
        out_edges = outgoing.get(nid, [])
        in_shape = val.nodes[inc[0]].output_shape if inc and inc[0] in val.nodes else None

        # Framework layer support
        spec = LAYER_BY_TYPE.get(ntype)
        if spec and framework not in spec["frameworks"]:
            suggestions.append(
                Suggestion(
                    id=f"unsupported_layer_{nid}",
                    severity="error",
                    node_id=nid,
                    message=f"{ntype} is not supported in {framework}.",
                )
            )

        # Spatial layer on non-3D input (e.g. after Flatten)
        if ntype in ("Conv2D", "MaxPooling2D", "AveragePooling2D", "GlobalAveragePooling2D") and in_shape is not None:
            if len(in_shape) != 3:
                suggestions.append(
                    Suggestion(
                        id=f"spatial_rank_{nid}",
                        severity="error",
                        node_id=nid,
                        message=f"{ntype} requires 3D image input (H, W, C), got {in_shape}. Remove Flatten or move {ntype} before Flatten.",
                    )
                )

        # Dense directly on 4D image tensor
        if ntype == "Dense" and in_shape is not None and len(in_shape) == 3 and inc:
            suggestions.append(
                Suggestion(
                    id=f"dense_on_4d_{nid}",
                    severity="warning",
                    node_id=nid,
                    message="Dense directly on 4D image tensor only transforms channels. Insert GlobalAveragePooling2D or Flatten before Dense.",
                    fix=FixOp(
                        op="insert_between",
                        source_id=inc[0],
                        target_id=nid,
                        layer_type="GlobalAveragePooling2D",
                    ),
                )
            )

        # RNN / Conv1D on non-sequence input
        if ntype in ("LSTM", "GRU", "Bidirectional", "Conv1D", "MaxPooling1D", "GlobalAveragePooling1D") and in_shape is not None:
            if len(in_shape) != 2:
                suggestions.append(
                    Suggestion(
                        id=f"seq_rank_{nid}",
                        severity="error",
                        node_id=nid,
                        message=f"{ntype} expects 2D sequence input (steps, features), got {in_shape}.",
                    )
                )

        # Embedding on non-text input
        if ntype == "Embedding" and meta is not None and meta.kind != "text":
            suggestions.append(
                Suggestion(
                    id=f"embedding_non_text_{nid}",
                    severity="error",
                    node_id=nid,
                    message="Embedding layer is only valid for integer token sequences (text datasets).",
                    fix=FixOp(op="remove_node", node_id=nid),
                )
            )

        # Pooling shrinking dim <= 0
        if ntype in ("MaxPooling1D", "MaxPooling2D", "AveragePooling2D") and any("<= 0" in e for e in val.nodes[nid].errors):
            suggestions.append(
                Suggestion(
                    id=f"pool_zero_{nid}",
                    severity="error",
                    node_id=nid,
                    message=f"{ntype} shrinks output dimensions to <= 0. Use padding='same' or remove extra pooling.",
                    fix=FixOp(op="set_param", node_id=nid, param="padding", value="same"),
                )
            )

        # Flatten -> Dense with > 10M params
        if ntype == "Flatten" and in_shape is not None and len(in_shape) == 3 and len(out_edges) == 1:
            nxt = node_map.get(out_edges[0])
            if nxt and nxt.type == "Dense":
                nxt_params = val.nodes[nxt.id].params
                if nxt_params > 10_000_000:
                    suggestions.append(
                        Suggestion(
                            id=f"flatten_blowup_{nid}",
                            severity="warning",
                            node_id=nid,
                            message=f"Flatten -> Dense creates {nxt_params:,} parameters. Replace Flatten with GlobalAveragePooling2D.",
                            fix=FixOp(op="replace_node", node_id=nid, layer_type="GlobalAveragePooling2D"),
                        )
                    )

        # Conv -> BatchNorm order tip (activation before BN)
        if ntype in ("Conv1D", "Conv2D") and str(node.params.get("activation", "relu")) != "linear":
            if any(node_map[t].type == "BatchNormalization" for t in out_edges):
                suggestions.append(
                    Suggestion(
                        id=f"conv_act_bn_{nid}",
                        severity="tip",
                        node_id=nid,
                        message=f"{ntype} applies '{node.params.get('activation')}' before BatchNorm. Setting {ntype} activation='linear' and placing Activation after BatchNorm is usually better.",
                        fix=FixOp(op="set_param", node_id=nid, param="activation", value="linear"),
                    )
                )

        # Dropout as first layer or > 0.6
        if ntype == "Dropout":
            if ds_node and ds_node.id in inc:
                suggestions.append(
                    Suggestion(
                        id=f"dropout_first_{nid}",
                        severity="warning",
                        node_id=nid,
                        message="Dropout directly on raw input features discards raw data; move it after hidden layers or remove it.",
                        fix=FixOp(op="remove_node", node_id=nid),
                    )
                )
            rate = _as_float(node.params.get("rate"), 0.3)
            if rate is not None and rate > 0.6:
                suggestions.append(
                    Suggestion(
                        id=f"dropout_high_{nid}",
                        severity="warning",
                        node_id=nid,
                        message=f"Dropout rate {rate} is very high (>0.6) and may cause underfitting.",
                        fix=FixOp(op="set_param", node_id=nid, param="rate", value=0.5),
                    )
                )
            # Dropout between Conv2D layers
            if any(node_map[s].type == "Conv2D" for s in inc) and any(node_map[t].type == "Conv2D" for t in out_edges):
                suggestions.append(
                    Suggestion(
                        id=f"dropout_between_convs_{nid}",
                        severity="tip",
                        node_id=nid,
                        message="Standard Dropout between Conv2D layers hurts spatial feature maps; BatchNormalization is preferred.",
                    )
                )

        # Consecutive linear Dense layers
        if ntype == "Dense" and str(node.params.get("activation", "relu")) == "linear":
            if any(node_map[t].type == "Dense" for t in out_edges):
                suggestions.append(
                    Suggestion(
                        id=f"linear_dense_{nid}",
                        severity="tip",
                        node_id=nid,
                        message="Consecutive linear Dense layers collapse to a single linear transform; add a non-linear activation like 'relu'.",
                        fix=FixOp(op="set_param", node_id=nid, param="activation", value="relu"),
                    )
                )

    # Capacity vs data size
    if meta is not None and meta.n_train > 0:
        ratio = val.total_params / meta.n_train
        if ratio > 100:
            has_reg = any(
                n.type == "Dropout" or ((_as_float(n.params.get("l2"), 0.0) or 0.0) > 0)
                for n in graph.nodes
            )
            if not has_reg:
                suggestions.append(
                    Suggestion(
                        id="overparameterized",
                        severity="warning",
                        node_id=output_node.id if output_node else None,
                        message=f"Model has {val.total_params:,} params for {meta.n_train} training samples (ratio {ratio:.0f}x). Consider adding Dropout or L2 regularization.",
                    )
                )
        if meta.kind == "image" and meta.n_train < 1000 and val.total_params > 500_000:
            suggestions.append(
                Suggestion(
                    id="small_image_dataset",
                    severity="warning",
                    message=f"Small image dataset ({meta.n_train} train images) with {val.total_params:,} params risks overfitting; prefer GlobalAveragePooling2D and fewer filters.",
                )
            )

    # Trainer hyperparameter & export checks
    if trainer is not None:
        opt = str(trainer.params.get("optimizer", "adam"))
        lr = _as_float(trainer.params.get("learning_rate"), 0.001)
        bs = _as_int(trainer.params.get("batch_size"), 32)
        mixed = bool(trainer.params.get("mixed_precision", False))

        if opt in OPTIMIZER_BY_ID and framework not in OPTIMIZER_BY_ID[opt]["frameworks"]:
            suggestions.append(
                Suggestion(
                    id="unsupported_optimizer",
                    severity="error",
                    node_id=trainer.id,
                    message=f"Optimizer {opt!r} is not supported in {framework}. Switch to 'adamw'.",
                    fix=FixOp(op="set_param", node_id=trainer.id, param="optimizer", value="adamw"),
                )
            )

        if opt in ("adam", "adamw", "nadam", "rmsprop") and lr is not None and lr > 0.01:
            suggestions.append(
                Suggestion(
                    id="lr_high_adaptive",
                    severity="warning",
                    node_id=trainer.id,
                    message=f"Learning rate {lr} is high for {opt}; try 0.001.",
                    fix=FixOp(op="set_param", node_id=trainer.id, param="learning_rate", value=0.001),
                )
            )
        elif opt == "sgd" and lr is not None and (lr < 1e-4 or lr > 0.5):
            suggestions.append(
                Suggestion(
                    id="lr_sgd_range",
                    severity="warning",
                    node_id=trainer.id,
                    message=f"SGD learning rate {lr} is outside typical [1e-4, 0.5] range; try 0.01.",
                    fix=FixOp(op="set_param", node_id=trainer.id, param="learning_rate", value=0.01),
                )
            )

        if meta is not None and meta.n_train > 0 and bs is not None and bs > meta.n_train:
            suggestions.append(
                Suggestion(
                    id="batch_size_exceeds_train",
                    severity="warning",
                    node_id=trainer.id,
                    message=f"Batch size ({bs}) exceeds training sample count ({meta.n_train}).",
                    fix=FixOp(
                        op="set_param",
                        node_id=trainer.id,
                        param="batch_size",
                        value=min(32, max(1, meta.n_train // 2)),
                    ),
                )
            )

        if mixed and 0 < val.total_params < 50_000:
            suggestions.append(
                Suggestion(
                    id="mixed_precision_tiny",
                    severity="tip",
                    node_id=trainer.id,
                    message="Mixed precision adds casting overhead on small models (<50k params) with little speedup.",
                    fix=FixOp(op="set_param", node_id=trainer.id, param="mixed_precision", value=False),
                )
            )

        raw_exports = trainer.params.get("exports")
        exports = raw_exports if isinstance(raw_exports, list) else []
        has_conv = any(n.type in ("Conv1D", "Conv2D") for n in graph.nodes)
        has_dense_or_emb = any(n.type in ("Dense", "Embedding") for n in graph.nodes)
        for exp in exports:
            if not isinstance(exp, dict):
                continue
            fmt = str(exp.get("format", ""))
            quant = str(exp.get("quantization", "none"))
            ok, msg = is_valid_export_spec(framework, fmt, quant, capabilities)
            if not ok:
                suggestions.append(
                    Suggestion(
                        id=f"invalid_export_{fmt}_{quant}",
                        severity="error",
                        node_id=trainer.id,
                        message=msg or f"Export {fmt}/{quant} is unavailable.",
                        fix=FixOp(
                            op="set_param",
                            node_id=trainer.id,
                            param="exports",
                            value=DEFAULT_EXPORT_BY_FRAMEWORK.get(framework, []),
                        ),
                    )
                )
            if framework == "pytorch" and fmt == "torchscript" and quant == "dynamic_int8" and has_conv:
                suggestions.append(
                    Suggestion(
                        id="torch_dyn_int8_conv",
                        severity="tip",
                        node_id=trainer.id,
                        message="PyTorch dynamic_int8 only quantizes Linear/LSTM/GRU layers; Conv layers remain float32.",
                    )
                )
            if framework == "tensorflow" and fmt == "keras" and quant == "int8" and not has_dense_or_emb:
                suggestions.append(
                    Suggestion(
                        id="keras_int8_no_dense",
                        severity="warning",
                        node_id=trainer.id,
                        message="Keras int8 quantization affects Dense/Embedding layers; this graph has no hidden Dense/Embedding layers.",
                    )
                )

    return suggestions
