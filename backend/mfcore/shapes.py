from __future__ import annotations

import math
from typing import Any

from .catalog import (
    ACTIVATION_BY_ID,
    INITIALIZER_BY_ID,
    LAYER_BY_TYPE,
    LOSS_BY_ID,
    METRIC_BY_ID,
    OPTIMIZER_BY_ID,
    OUTPUT_ACTIVATION_BY_ID,
)
from .schemas import DatasetMeta, Node


def _conv_out_dim(n: int, k: int, s: int, d: int, padding: str) -> int:
    if padding == "valid":
        return ((n - d * (k - 1) - 1) // s) + 1
    if padding == "same":
        return (n + s - 1) // s
    raise ValueError(f"Unknown padding {padding!r}")


def _as_int_pair(val: Any, default: tuple[int, int]) -> tuple[int, int] | None:
    if val is None:
        return default
    if isinstance(val, int) and not isinstance(val, bool):
        return (val, val)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        try:
            return (int(val[0]), int(val[1]))
        except (TypeError, ValueError):
            return None
    return None


def resolve_auto_config(
    output_params: dict[str, Any],
    trainer_params: dict[str, Any],
    meta: DatasetMeta | None,
) -> dict[str, Any]:
    """Resolve 'auto' units, output activation, loss, and metrics from DatasetMeta."""
    task = meta.task if meta else "multiclass"
    num_classes = meta.num_classes if meta and meta.num_classes >= 2 else 2
    n_targets = meta.n_targets if meta and meta.n_targets >= 1 else 1

    if task == "binary":
        default_units = 1
        default_act = "sigmoid"
        default_loss = "binary_crossentropy"
        default_metric = "accuracy"
    elif task == "multiclass":
        default_units = num_classes
        default_act = "softmax"
        default_loss = "sparse_categorical_crossentropy"
        default_metric = "accuracy"
    else:  # regression
        default_units = n_targets
        default_act = "linear"
        default_loss = "mse"
        default_metric = "mae"

    raw_units = output_params.get("units", "auto")
    if raw_units == "auto" or raw_units is None:
        units = default_units
    else:
        try:
            units = int(raw_units)
        except (TypeError, ValueError):
            units = default_units

    raw_act = output_params.get("activation", "auto")
    act = default_act if (raw_act == "auto" or raw_act is None) else str(raw_act)

    raw_loss = trainer_params.get("loss", "auto")
    loss = default_loss if (raw_loss == "auto" or raw_loss is None) else str(raw_loss)

    raw_metrics = trainer_params.get("metrics", ["auto"])
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raw_metrics = ["auto"]
    metrics: list[str] = []
    for m in raw_metrics:
        resolved_m = default_metric if m == "auto" else str(m)
        if resolved_m not in metrics:
            metrics.append(resolved_m)

    return {
        "task": task,
        "output_units": units,
        "output_activation": act,
        "loss": loss,
        "metrics": metrics,
    }


def _check_choice_framework(
    mapping: dict[str, dict[str, Any]],
    item_id: str,
    kind_label: str,
    framework: str,
    errors: list[str],
) -> None:
    spec = mapping.get(item_id)
    if spec is None:
        errors.append(f"Unknown {kind_label} {item_id!r}.")
    elif framework not in spec["frameworks"]:
        errors.append(f"{kind_label.capitalize()} {item_id!r} is not supported in {framework}.")


def infer_node(
    node: Node,
    in_shapes: list[tuple[int, ...] | None],
    in_is_tokens: list[bool],
    meta: DatasetMeta | None,
    framework: str,
    resolved_auto: dict[str, Any],
) -> tuple[tuple[int, ...] | None, bool, int, int, list[str], list[str]]:
    """
    Compute (output_shape, out_is_tokens, total_params, trainable_params, errors, warnings)
    for a single node given its ordered inputs.
    """
    errors: list[str] = []
    warnings: list[str] = []
    ntype = node.type
    p = node.params

    spec = LAYER_BY_TYPE.get(ntype)
    if spec is None:
        errors.append(f"Unknown layer type {ntype!r}.")
        return None, False, 0, 0, errors, warnings

    if framework not in spec["frameworks"]:
        errors.append(f"Layer {ntype} is not supported in {framework}.")

    # Validate common choice parameters when present
    if "activation" in p and ntype not in ("Output",):
        _check_choice_framework(ACTIVATION_BY_ID, str(p["activation"]), "activation", framework, errors)
    if ntype == "Output":
        act_val = str(p.get("activation", "auto"))
        if act_val != "auto":
            _check_choice_framework(OUTPUT_ACTIVATION_BY_ID, act_val, "output activation", framework, errors)
    if "kernel_initializer" in p:
        _check_choice_framework(INITIALIZER_BY_ID, str(p["kernel_initializer"]), "initializer", framework, errors)

    # Regularization sanity
    for reg_key in ("l1", "l2"):
        if reg_key in p:
            try:
                if float(p[reg_key]) < 0:
                    errors.append(f"{reg_key} must be >= 0.")
            except (TypeError, ValueError):
                errors.append(f"{reg_key} must be a number.")

    if ntype == "Dataset":
        if meta is None:
            ds_id = p.get("dataset_id")
            if ds_id:
                errors.append(f"Dataset {ds_id!r} is not prepared or not found.")
            else:
                warnings.append("Select and prepare a dataset on this node.")
            return None, False, 0, 0, errors, warnings
        out_shape = tuple(int(x) for x in meta.input_shape)
        is_tok = meta.kind == "text" or meta.input_dtype == "int32"
        return out_shape, is_tok, 0, 0, errors, warnings

    # Non-Dataset nodes require upstream shape(s)
    if any(s is None for s in in_shapes) or not in_shapes:
        return None, False, 0, 0, errors, warnings

    in_shape = in_shapes[0]
    assert in_shape is not None
    in_tok = in_is_tokens[0] if in_is_tokens else False

    if in_tok and ntype not in ("Embedding", "Trainer"):
        errors.append(
            "Integer token sequences must pass through an Embedding layer before this layer."
        )

    if ntype == "Dense":
        if len(in_shape) < 1:
            errors.append("Dense requires at least 1D input.")
            return None, False, 0, 0, errors, warnings
        if len(in_shape) >= 3:
            warnings.append(
                "Dense on a 4D+ tensor applies only to the last axis; insert Flatten or GlobalAveragePooling2D first."
            )
        units = int(p.get("units", 64))
        if units <= 0:
            errors.append("Dense units must be > 0.")
            return None, False, 0, 0, errors, warnings
        use_bias = bool(p.get("use_bias", True))
        in_dim = in_shape[-1]
        params = in_dim * units + (units if use_bias else 0)
        return (*in_shape[:-1], units), False, params, params, errors, warnings

    if ntype == "Conv1D":
        if len(in_shape) != 2:
            errors.append(f"Conv1D expects 2D sequence input (steps, channels), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        filters = int(p.get("filters", 32))
        k = int(p.get("kernel_size", 3))
        s = int(p.get("strides", 1))
        d = int(p.get("dilation_rate", 1))
        pad = str(p.get("padding", "same"))
        use_bias = bool(p.get("use_bias", True))
        if filters <= 0 or k <= 0 or s <= 0 or d <= 0:
            errors.append("Conv1D filters, kernel_size, strides, and dilation_rate must be > 0.")
            return None, False, 0, 0, errors, warnings
        if pad not in ("valid", "same"):
            errors.append(f"Invalid padding {pad!r}.")
            return None, False, 0, 0, errors, warnings
        out_steps = _conv_out_dim(in_shape[0], k, s, d, pad)
        if out_steps <= 0:
            errors.append(
                f"Conv1D output sequence length became {out_steps} (<= 0) for input {list(in_shape)}."
            )
            return None, False, 0, 0, errors, warnings
        params = k * in_shape[1] * filters + (filters if use_bias else 0)
        return (out_steps, filters), False, params, params, errors, warnings

    if ntype == "Conv2D":
        if len(in_shape) != 3:
            errors.append(f"Conv2D expects 3D image input (H, W, C), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        filters = int(p.get("filters", 32))
        ks = _as_int_pair(p.get("kernel_size"), (3, 3))
        st = _as_int_pair(p.get("strides"), (1, 1))
        dl = _as_int_pair(p.get("dilation_rate"), (1, 1))
        pad = str(p.get("padding", "same"))
        use_bias = bool(p.get("use_bias", True))
        if not ks or not st or not dl:
            errors.append("Conv2D kernel_size, strides, and dilation_rate must be 2-element integer tuples.")
            return None, False, 0, 0, errors, warnings
        kh, kw = ks
        sh, sw = st
        dh, dw = dl
        if filters <= 0 or kh <= 0 or kw <= 0 or sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0:
            errors.append("Conv2D filters, kernel_size, strides, and dilation_rate must be > 0.")
            return None, False, 0, 0, errors, warnings
        if pad not in ("valid", "same"):
            errors.append(f"Invalid padding {pad!r}.")
            return None, False, 0, 0, errors, warnings
        out_h = _conv_out_dim(in_shape[0], kh, sh, dh, pad)
        out_w = _conv_out_dim(in_shape[1], kw, sw, dw, pad)
        if out_h <= 0 or out_w <= 0:
            errors.append(
                f"Conv2D output spatial dimensions became ({out_h}, {out_w}) <= 0 for input {list(in_shape)}."
            )
            return None, False, 0, 0, errors, warnings
        params = kh * kw * in_shape[2] * filters + (filters if use_bias else 0)
        return (out_h, out_w, filters), False, params, params, errors, warnings

    if ntype == "MaxPooling1D":
        if len(in_shape) != 2:
            errors.append(f"MaxPooling1D expects 2D sequence input (steps, channels), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        ps = int(p.get("pool_size", 2))
        st = int(p.get("strides", ps))
        pad = str(p.get("padding", "valid"))
        if ps <= 0 or st <= 0:
            errors.append("MaxPooling1D pool_size and strides must be > 0.")
            return None, False, 0, 0, errors, warnings
        out_steps = _conv_out_dim(in_shape[0], ps, st, 1, pad)
        if out_steps <= 0:
            errors.append(f"MaxPooling1D output length became {out_steps} (<= 0).")
            return None, False, 0, 0, errors, warnings
        return (out_steps, in_shape[1]), False, 0, 0, errors, warnings

    if ntype in ("MaxPooling2D", "AveragePooling2D"):
        if len(in_shape) != 3:
            errors.append(f"{ntype} expects 3D image input (H, W, C), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        ps = _as_int_pair(p.get("pool_size"), (2, 2))
        st = _as_int_pair(p.get("strides"), (2, 2))
        pad = str(p.get("padding", "valid"))
        if not ps or not st:
            errors.append(f"{ntype} pool_size and strides must be 2-element integer tuples.")
            return None, False, 0, 0, errors, warnings
        ph, pw = ps
        sh, sw = st
        if ph <= 0 or pw <= 0 or sh <= 0 or sw <= 0:
            errors.append(f"{ntype} pool_size and strides must be > 0.")
            return None, False, 0, 0, errors, warnings
        if pad not in ("valid", "same"):
            errors.append(f"Invalid padding {pad!r}.")
            return None, False, 0, 0, errors, warnings
        if ntype == "AveragePooling2D" and framework == "pytorch" and pad == "same":
            if sh != 1 or sw != 1 or ph % 2 == 0 or pw % 2 == 0:
                errors.append(
                    "AveragePooling2D with padding='same' is not supported in PyTorch unless strides=[1,1] and pool_size has odd dimensions."
                )
        out_h = _conv_out_dim(in_shape[0], ph, sh, 1, pad)
        out_w = _conv_out_dim(in_shape[1], pw, sw, 1, pad)
        if out_h <= 0 or out_w <= 0:
            errors.append(
                f"{ntype} output spatial dimensions became ({out_h}, {out_w}) <= 0 for input {list(in_shape)}."
            )
            return None, False, 0, 0, errors, warnings
        return (out_h, out_w, in_shape[2]), False, 0, 0, errors, warnings

    if ntype == "GlobalAveragePooling1D":
        if len(in_shape) != 2:
            errors.append(f"GlobalAveragePooling1D expects 2D sequence input (steps, channels), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        return (in_shape[1],), False, 0, 0, errors, warnings

    if ntype == "GlobalAveragePooling2D":
        if len(in_shape) != 3:
            errors.append(f"GlobalAveragePooling2D expects 3D image input (H, W, C), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        return (in_shape[2],), False, 0, 0, errors, warnings

    if ntype == "Flatten":
        if len(in_shape) < 1:
            errors.append("Flatten requires at least 1D input.")
            return None, False, 0, 0, errors, warnings
        return (math.prod(in_shape),), False, 0, 0, errors, warnings

    if ntype == "Reshape":
        raw_target = p.get("target_shape", [])
        if not isinstance(raw_target, list) or not raw_target:
            errors.append("Reshape target_shape must be a non-empty list of integers.")
            return None, False, 0, 0, errors, warnings
        try:
            target = [int(x) for x in raw_target]
        except (TypeError, ValueError):
            errors.append("Reshape target_shape elements must be integers.")
            return None, False, 0, 0, errors, warnings
        neg_count = sum(1 for x in target if x == -1)
        if neg_count > 1 or any(x == 0 or x < -1 for x in target):
            errors.append("Reshape target_shape may contain positive dims and at most one -1.")
            return None, False, 0, 0, errors, warnings
        total_in = math.prod(in_shape)
        if neg_count == 1:
            known = math.prod(x for x in target if x != -1)
            if total_in % known != 0:
                errors.append(f"Cannot reshape {list(in_shape)} ({total_in} elements) into {target}.")
                return None, False, 0, 0, errors, warnings
            inferred = total_in // known
            resolved_shape = tuple(inferred if x == -1 else x for x in target)
        else:
            if math.prod(target) != total_in:
                errors.append(f"Cannot reshape {list(in_shape)} ({total_in} elements) into {target}.")
                return None, False, 0, 0, errors, warnings
            resolved_shape = tuple(target)
        return resolved_shape, False, 0, 0, errors, warnings

    if ntype == "Dropout":
        rate = float(p.get("rate", 0.3))
        if rate < 0.0 or rate >= 1.0:
            errors.append("Dropout rate must be in [0.0, 1.0).")
        return in_shape, False, 0, 0, errors, warnings

    if ntype == "BatchNormalization":
        if len(in_shape) < 1:
            errors.append("BatchNormalization requires at least 1D input.")
            return None, False, 0, 0, errors, warnings
        c = in_shape[-1]
        return in_shape, False, 4 * c, 2 * c, errors, warnings

    if ntype == "LayerNormalization":
        if len(in_shape) < 1:
            errors.append("LayerNormalization requires at least 1D input.")
            return None, False, 0, 0, errors, warnings
        c = in_shape[-1]
        return in_shape, False, 2 * c, 2 * c, errors, warnings

    if ntype == "Activation":
        return in_shape, False, 0, 0, errors, warnings

    if ntype == "LeakyReLU":
        slope = float(p.get("negative_slope", 0.2))
        if slope < 0.0:
            errors.append("LeakyReLU negative_slope must be >= 0.")
        return in_shape, False, 0, 0, errors, warnings

    if ntype == "Embedding":
        if not in_tok:
            errors.append("Embedding requires an integer token sequence input (text dataset).")
            return None, False, 0, 0, errors, warnings
        if len(in_shape) != 1:
            errors.append(f"Embedding expects 1D sequence input (seq_len,), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        raw_in_dim = p.get("input_dim", "auto")
        if raw_in_dim == "auto" or raw_in_dim is None:
            in_dim = meta.vocab_size if meta and meta.vocab_size >= 2 else 20000
        else:
            in_dim = int(raw_in_dim)
        out_dim = int(p.get("output_dim", 64))
        if in_dim < 2 or out_dim < 1:
            errors.append("Embedding input_dim must be >= 2 and output_dim >= 1.")
            return None, False, 0, 0, errors, warnings
        params = in_dim * out_dim
        return (in_shape[0], out_dim), False, params, params, errors, warnings

    if ntype in ("LSTM", "GRU", "Bidirectional"):
        if len(in_shape) != 2:
            errors.append(f"{ntype} expects 2D sequence input (steps, features), got {list(in_shape)}.")
            return None, False, 0, 0, errors, warnings
        units = int(p.get("units", 64))
        ret_seq = bool(p.get("return_sequences", False))
        if units <= 0:
            errors.append(f"{ntype} units must be > 0.")
            return None, False, 0, 0, errors, warnings
        in_f = in_shape[1]
        cell = ntype.lower() if ntype in ("LSTM", "GRU") else str(p.get("cell", "lstm")).lower()
        if cell == "lstm":
            if framework == "tensorflow":
                cell_params = 4 * (units * (in_f + units) + units)
            else:
                cell_params = 4 * (units * (in_f + units) + 2 * units)
        elif cell == "gru":
            cell_params = 3 * (units * (in_f + units) + 2 * units)
        else:
            errors.append(f"Unknown RNN cell {cell!r}.")
            return None, False, 0, 0, errors, warnings
        mult = 2 if ntype == "Bidirectional" else 1
        params = mult * cell_params
        out_dim = mult * units
        out_shape = (in_shape[0], out_dim) if ret_seq else (out_dim,)
        return out_shape, False, params, params, errors, warnings

    if ntype == "Add":
        if len(in_shapes) < 2:
            warnings.append("Add normally merges 2 or more branches.")
        if any(tok for tok in in_is_tokens):
            errors.append("Cannot Add integer token sequences directly.")
        ref = in_shapes[0]
        assert ref is not None
        for other in in_shapes[1:]:
            if other != ref:
                errors.append(f"Add requires identical input shapes, got {[list(s) for s in in_shapes if s is not None]}.")
                return None, False, 0, 0, errors, warnings
        return ref, False, 0, 0, errors, warnings

    if ntype == "Concatenate":
        if len(in_shapes) < 2:
            warnings.append("Concatenate normally merges 2 or more branches.")
        if any(tok for tok in in_is_tokens):
            errors.append("Cannot Concatenate integer token sequences directly.")
        axis = int(p.get("axis", -1))
        if axis != -1:
            errors.append("Only Concatenate(axis=-1) is supported across frameworks.")
        ref = in_shapes[0]
        assert ref is not None
        if len(ref) < 1:
            errors.append("Concatenate requires at least 1D inputs.")
            return None, False, 0, 0, errors, warnings
        for other in in_shapes[1:]:
            assert other is not None
            if len(other) != len(ref) or other[:-1] != ref[:-1]:
                errors.append(
                    f"Concatenate requires matching shapes on all axes except the last, got {[list(s) for s in in_shapes if s is not None]}."
                )
                return None, False, 0, 0, errors, warnings
        last_dim = sum(s[-1] for s in in_shapes if s is not None)
        return (*ref[:-1], last_dim), False, 0, 0, errors, warnings

    if ntype == "Output":
        if len(in_shape) != 1:
            errors.append(
                f"Output expects a 1D vector input, got {list(in_shape)}. Insert Flatten or GlobalAveragePooling before Output."
            )
            return None, False, 0, 0, errors, warnings
        units = resolved_auto["output_units"]
        if units <= 0:
            errors.append("Output units must be > 0.")
            return None, False, 0, 0, errors, warnings
        use_bias = bool(p.get("use_bias", True))
        params = in_shape[0] * units + (units if use_bias else 0)
        return (units,), False, params, params, errors, warnings

    if ntype == "Trainer":
        return in_shape, False, 0, 0, errors, warnings

    errors.append(f"Unhandled layer type {ntype!r}.")
    return None, False, 0, 0, errors, warnings


def validate_trainer_params(
    trainer_params: dict[str, Any],
    framework: str,
    resolved_auto: dict[str, Any],
    capabilities: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    from .exports import is_valid_export_spec

    errors: list[str] = []
    warnings: list[str] = []

    if framework not in ("tensorflow", "pytorch"):
        errors.append(f"Unknown framework {framework!r}.")
        return errors, warnings

    if capabilities and framework in capabilities:
        cap = capabilities[framework]
        if isinstance(cap, dict) and not cap.get("available", True):
            errors.append(cap.get("error") or f"Runtime for {framework} is not available.")

    opt_id = str(trainer_params.get("optimizer", "adam"))
    _check_choice_framework(OPTIMIZER_BY_ID, opt_id, "optimizer", framework, errors)

    lr = float(trainer_params.get("learning_rate", 0.001))
    if lr <= 0:
        errors.append("learning_rate must be > 0.")

    loss_id = resolved_auto["loss"]
    _check_choice_framework(LOSS_BY_ID, loss_id, "loss", framework, errors)

    for m in resolved_auto["metrics"]:
        _check_choice_framework(METRIC_BY_ID, m, "metric", framework, errors)

    epochs = int(trainer_params.get("epochs", 10))
    batch_size = int(trainer_params.get("batch_size", 32))
    if epochs < 1:
        errors.append("epochs must be >= 1.")
    if batch_size < 1:
        errors.append("batch_size must be >= 1.")

    exports = trainer_params.get("exports", [])
    if not isinstance(exports, list):
        errors.append("exports must be a list.")
    else:
        seen: set[tuple[str, str]] = set()
        for exp in exports:
            if not isinstance(exp, dict):
                errors.append("Invalid export entry.")
                continue
            fmt = str(exp.get("format", ""))
            quant = str(exp.get("quantization", "none"))
            ok, msg = is_valid_export_spec(framework, fmt, quant, capabilities)
            if not ok and msg:
                errors.append(msg)
            key = (fmt, quant)
            if key in seen:
                warnings.append(f"Duplicate export specification: {fmt} ({quant}).")
            seen.add(key)

    return errors, warnings
