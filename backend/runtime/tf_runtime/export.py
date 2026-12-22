from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from mfcore.exports import export_filename
from ..common import (
    chmod_private_file,
    compute_eval_metrics,
    emit,
    evaluate_onnx_file,
    primary_metric_name,
    quantize_onnx_model,
)


def _zip_directory(src_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(src_dir))


def _eval_keras_model(model: Any, x_val: np.ndarray, y_val: np.ndarray, meta: dict[str, Any]) -> tuple[str, float | None]:
    metric_name = primary_metric_name(meta)
    n = min(len(x_val), 2000)
    y_pred = model.predict(x_val[:n], batch_size=64, verbose=0)
    eval_dict, _ = compute_eval_metrics(y_val[:n], y_pred, meta)
    return metric_name, eval_dict.get(metric_name)


def _eval_tflite_model(
    tflite_path: Path,
    x_val: np.ndarray,
    y_val: np.ndarray,
    meta: dict[str, Any],
) -> tuple[str, float | None, list[str]]:
    from ai_edge_litert.interpreter import Interpreter

    metric_name = primary_metric_name(meta)
    warnings: list[str] = []
    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    n = min(len(x_val), 2000)
    xs = x_val[:n]
    in_dtype = in_det["dtype"]
    if in_dtype == np.int8:
        scale, zp = in_det.get("quantization", (1.0, 0))
        if scale == 0:
            scale = 1.0
        xs_q = np.clip(np.round(xs.astype(np.float32) / scale + zp), -128, 127).astype(np.int8)
    elif in_dtype == np.int32:
        xs_q = xs.astype(np.int32)
    elif in_dtype == np.int64:
        xs_q = xs.astype(np.int64)
    else:
        xs_q = xs.astype(np.float32)

    preds = []
    # Try resizing batch tensor once for fast evaluation; fallback to 1-by-1 if not resizable
    batch_supported = False
    try:
        bs = min(64, n)
        interp.resize_tensor_input(in_det["index"], [bs, *xs_q.shape[1:]])
        interp.allocate_tensors()
        batch_supported = True
    except Exception:
        interp = Interpreter(model_path=str(tflite_path))
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]

    if batch_supported:
        for i in range(0, n, 64):
            chunk = xs_q[i : i + 64]
            if len(chunk) != in_det["shape"][0]:
                interp.resize_tensor_input(in_det["index"], list(chunk.shape))
                interp.allocate_tensors()
            interp.set_tensor(in_det["index"], chunk)
            interp.invoke()
            out = interp.get_tensor(out_det["index"])
            if out_det["dtype"] == np.int8:
                o_scale, o_zp = out_det.get("quantization", (1.0, 0))
                out = (out.astype(np.float32) - o_zp) * o_scale
            preds.append(out.copy())
    else:
        eval_n = min(n, 500)
        if eval_n < n:
            warnings.append(f"Evaluated TFLite model sample-by-sample on {eval_n} samples.")
        for i in range(eval_n):
            interp.set_tensor(in_det["index"], xs_q[i : i + 1])
            interp.invoke()
            out = interp.get_tensor(out_det["index"])
            if out_det["dtype"] == np.int8:
                o_scale, o_zp = out_det.get("quantization", (1.0, 0))
                out = (out.astype(np.float32) - o_zp) * o_scale
            preds.append(out.copy())
        y_val = y_val[:eval_n]

    y_pred = np.concatenate(preds, axis=0)
    eval_dict, _ = compute_eval_metrics(y_val[: len(y_pred)], y_pred, meta)
    return metric_name, eval_dict.get(metric_name), warnings


def _convert_tflite(
    model: Any,
    job_dir: Path,
    out_path: Path,
    quant: str,
    options: dict[str, Any],
    x_train: np.ndarray,
    meta: dict[str, Any],
) -> list[str]:
    import tensorflow as tf

    warnings: list[str] = []
    if quant == "int8" and meta.get("input_dtype") == "int32":
        raise RuntimeError("Full int8 TFLite quantization is incompatible with integer token (Embedding) models.")

    sm_tmp = job_dir / "_tflite_savedmodel_tmp"
    shutil.rmtree(sm_tmp, ignore_errors=True)
    converter = None
    try:
        model.export(str(sm_tmp), format="tf_saved_model")
        converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_tmp))
    except Exception as exc:
        warnings.append(f"SavedModel->TFLite fell back to from_keras_model ({exc}).")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)

    def _apply_quant(conv: Any) -> None:
        if quant == "dynamic":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        elif quant == "float16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        elif quant == "int8":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]

            def rep_dataset():
                n = min(200, len(x_train))
                for i in range(n):
                    yield [x_train[i : i + 1].astype(np.float32)]

            conv.representative_dataset = rep_dataset
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            if options.get("int8_io"):
                conv.inference_input_type = tf.int8
                conv.inference_output_type = tf.int8

    _apply_quant(converter)
    try:
        tflite_bytes = converter.convert()
    except Exception:
        # Retry with SELECT_TF_OPS for recurrent layers (LSTM/GRU)
        if sm_tmp.exists():
            converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_tmp))
        else:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
        _apply_quant(converter)
        base_ops = list(converter.target_spec.supported_ops or [tf.lite.OpsSet.TFLITE_BUILTINS])
        if tf.lite.OpsSet.SELECT_TF_OPS not in base_ops:
            base_ops.append(tf.lite.OpsSet.SELECT_TF_OPS)
        converter.target_spec.supported_ops = base_ops
        converter._experimental_lower_tensor_list_ops = False
        tflite_bytes = converter.convert()
        warnings.append("Used SELECT_TF_OPS fallback for recurrent/tensor-list operations.")
    finally:
        shutil.rmtree(sm_tmp, ignore_errors=True)

    out_path.write_bytes(tflite_bytes)
    return warnings


def run_tf_exports(
    model: Any,
    baseline_path: Path,
    eval_metrics: dict[str, float],
    exports: list[dict[str, Any]],
    job_dir: Path,
    meta: dict[str, Any],
    data: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    import keras
    import tensorflow as tf

    baseline_size = baseline_path.stat().st_size
    metric_name = primary_metric_name(meta)
    baseline_metric = eval_metrics.get(metric_name)

    x_train = data["x_train"]
    x_val = data["x_val"]
    y_val = data["y_val"]

    # Reload a clean float32 copy if mixed_precision was used so exports don't carry mixed policies unexpectedly
    clean_model = model
    if keras.mixed_precision.global_policy().name == "mixed_float16":
        keras.mixed_precision.set_global_policy("float32")
        try:
            clean_model = keras.models.load_model(baseline_path, safe_mode=True)
        except Exception:
            clean_model = model

    results: list[dict[str, Any]] = []
    for spec in exports:
        fmt = str(spec["format"])
        quant = str(spec.get("quantization", "none"))
        options = dict(spec.get("options") or {})
        out_name = export_filename("tensorflow", fmt, quant)
        out_path = job_dir / out_name
        warnings: list[str] = []
        metric_val: float | None = None
        err_msg: str | None = None

        try:
            if fmt == "keras":
                if quant == "none":
                    if out_path != baseline_path:
                        shutil.copy2(baseline_path, out_path)
                    metric_val = baseline_metric
                elif quant == "int8":
                    eligible = any(
                        isinstance(l, (keras.layers.Dense, keras.layers.EinsumDense, keras.layers.Embedding))
                        for l in clean_model.layers
                    )
                    if not eligible:
                        warnings.append(
                            "Keras model.quantize('int8') only quantizes Dense/Embedding layers; none found."
                        )
                    q_model = keras.models.load_model(baseline_path, safe_mode=True)
                    q_model.quantize("int8")
                    q_model.save(out_path)
                    reloaded = keras.models.load_model(out_path, safe_mode=True)
                    _, metric_val = _eval_keras_model(reloaded, x_val, y_val, meta)
                else:
                    raise ValueError(f"Unsupported keras quantization {quant!r}")

            elif fmt == "h5":
                clean_model.save(out_path)
                reloaded = keras.models.load_model(out_path, safe_mode=True)
                _, metric_val = _eval_keras_model(reloaded, x_val, y_val, meta)

            elif fmt == "savedmodel":
                sm_dir = job_dir / "_savedmodel_export_tmp"
                shutil.rmtree(sm_dir, ignore_errors=True)
                clean_model.export(str(sm_dir), format="tf_saved_model")
                _zip_directory(sm_dir, out_path)
                try:
                    loaded = tf.saved_model.load(str(sm_dir))
                    fn = loaded.signatures["serving_default"]
                    n = min(len(x_val), 500)
                    inp_tensor = tf.convert_to_tensor(
                        x_val[:n].astype(np.int32 if meta.get("input_dtype") == "int32" else np.float32)
                    )
                    out_dict = fn(inp_tensor)
                    y_pred = next(iter(out_dict.values())).numpy()
                    ev, _ = compute_eval_metrics(y_val[:n], y_pred, meta)
                    metric_val = ev.get(metric_name)
                except Exception as exc:
                    warnings.append(f"SavedModel evaluation skipped: {exc}")
                finally:
                    shutil.rmtree(sm_dir, ignore_errors=True)

            elif fmt == "tflite":
                w = _convert_tflite(clean_model, job_dir, out_path, quant, options, x_train, meta)
                warnings.extend(w)
                try:
                    import ai_edge_litert.interpreter  # noqa: F401
                except Exception:
                    warnings.append("TFLite evaluation skipped because ai-edge-litert is not installed.")
                else:
                    _, metric_val, eval_w = _eval_tflite_model(out_path, x_val, y_val, meta)
                    warnings.extend(eval_w)

            elif fmt == "onnx":
                base_onnx = job_dir / "_base_tf.onnx"
                base_onnx_data = Path(f"{base_onnx}.data")
                base_onnx.unlink(missing_ok=True)
                base_onnx_data.unlink(missing_ok=True)
                try:
                    try:
                        clean_model.export(str(base_onnx), format="onnx")
                    except Exception:
                        import tf2onnx
                        inp_dtype = tf.int32 if meta.get("input_dtype") == "int32" else tf.float32
                        sig = [tf.TensorSpec([None, *meta["input_shape"]], inp_dtype, name="input")]
                        tf2onnx.convert.from_keras(clean_model, input_signature=sig, output_path=str(base_onnx))
                    qw = quantize_onnx_model(base_onnx, out_path, quant, x_train, meta)
                    warnings.extend(qw)
                    _, metric_val, ew = evaluate_onnx_file(out_path, x_val, y_val, meta)
                    warnings.extend(ew)
                finally:
                    if base_onnx != out_path:
                        base_onnx.unlink(missing_ok=True)
                    base_onnx_data.unlink(missing_ok=True)
            else:
                raise ValueError(f"Unsupported TensorFlow export format {fmt!r}")

            if out_path.exists():
                chmod_private_file(out_path)
                size_bytes = out_path.stat().st_size
            else:
                size_bytes = 0
        except Exception as exc:
            err_msg = str(exc)
            warnings.append(f"Export failed: {exc}")
            # Never leave a corrupt/partial artifact downloadable on export failure
            if out_path != baseline_path and out_path.exists():
                out_path.unlink(missing_ok=True)
            Path(f"{out_path}.data").unlink(missing_ok=True)
            size_bytes = 0

        rec = {
            "format": fmt,
            "quantization": quant,
            "file": out_name,
            "size_bytes": size_bytes,
            "baseline_size_bytes": baseline_size,
            "metric_name": metric_name,
            "metric_value": metric_val,
            "baseline_metric_value": baseline_metric,
            "warnings": warnings,
            "error": err_msg,
        }
        results.append(rec)
        emit("export", result=rec)

    return results
