from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

DIR_MODE = 0o700
FILE_MODE = 0o600

_UNSAFE_FALLBACK_PARENTS = frozenset(
    {
        Path("/"),
        Path("/tmp"),
        Path("/var"),
        Path("/var/tmp"),
        Path("/home"),
        Path("/root"),
        Path("/etc"),
    }
)


def chmod_private_dir(path: Path) -> Path:
    try:
        os.chmod(path, DIR_MODE)
    except OSError:
        pass
    return path


def chmod_private_file(path: Path) -> Path:
    try:
        os.chmod(path, FILE_MODE)
    except OSError:
        pass
    return path


def resolve_allowed_dataset_npz(job_dir: Path, raw_dataset_npz: str | Path) -> Path:
    """Validate that job['dataset_npz'] resolves to a .npz file inside allowed dataset/data dirs."""
    if not raw_dataset_npz or not isinstance(raw_dataset_npz, (str, Path)):
        raise ValueError("Job specification is missing a valid dataset_npz path.")

    job_dir_resolved = job_dir.resolve()
    raw_p = Path(raw_dataset_npz)
    ds_path = (job_dir_resolved / raw_p).resolve() if not raw_p.is_absolute() else raw_p.resolve()

    if ds_path.suffix.lower() != ".npz":
        raise ValueError(f"Dataset path {str(raw_dataset_npz)!r} must refer to a .npz file.")

    env_data_dir = os.environ.get("MODELFLOW_DATA_DIR")
    if env_data_dir:
        data_root = Path(env_data_dir).resolve()
    else:
        data_root = (Path(__file__).resolve().parents[2] / "data").resolve()

    allowed_roots: list[Path] = [job_dir_resolved]

    if job_dir_resolved.is_relative_to(data_root):
        allowed_roots.append((data_root / "datasets").resolve())
    elif job_dir_resolved.parent.name == "jobs":
        allowed_roots.append((job_dir_resolved.parent.parent / "datasets").resolve())
        if env_data_dir:
            allowed_roots.append((data_root / "datasets").resolve())
    else:
        if env_data_dir:
            allowed_roots.append((data_root / "datasets").resolve())
        parent = job_dir_resolved.parent
        unsafe = set(_UNSAFE_FALLBACK_PARENTS)
        try:
            unsafe.add(Path.home().resolve())
        except Exception:
            pass
        if parent not in unsafe and len(parent.parts) >= 3:
            allowed_roots.append(parent)

    for root in allowed_roots:
        if ds_path != root and ds_path.is_relative_to(root):
            return ds_path

    raise ValueError(
        f"Blocked dataset_npz path {str(raw_dataset_npz)!r}: resolves outside allowed dataset directories."
    )

import numpy as np


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.floating):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def emit(event_type: str, **payload: Any) -> None:
    msg = _sanitize_json({"type": event_type, **payload})
    sys.stdout.write(json.dumps(msg, default=str, allow_nan=False) + "\n")
    sys.stdout.flush()


def should_stop(job_dir: Path) -> bool:
    return (job_dir / "STOP").exists()


def load_job_and_data(job_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    meta_path = job_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else job["meta"]

    ds_path = resolve_allowed_dataset_npz(job_dir, job["dataset_npz"])
    raw = np.load(ds_path)
    x_train = raw["x_train"]
    y_train = raw["y_train"]
    x_val = raw["x_val"]
    y_val = raw["y_val"]

    if meta.get("input_dtype") == "int32":
        x_train = x_train.astype(np.int32)
        x_val = x_val.astype(np.int32)
    else:
        scale = float(meta.get("scale", 1.0))
        x_train = x_train.astype(np.float32) * scale
        x_val = x_val.astype(np.float32) * scale

    return job, meta, {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
    }


def compute_eval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta: dict[str, Any],
) -> tuple[dict[str, float], dict[str, Any] | None]:
    task = meta.get("task", "multiclass")
    num_classes = int(meta.get("num_classes", 2))
    class_names = meta.get("class_names") or []

    if task in ("binary", "multiclass"):
        if y_pred.ndim == 2 and y_pred.shape[1] > 1:
            pred_cls = np.argmax(y_pred, axis=-1).astype(np.int64)
            k = y_pred.shape[1]
        else:
            pred_cls = (y_pred.reshape(-1) >= 0.5).astype(np.int64)
            k = 2
        true_cls = y_true.reshape(-1).astype(np.int64)
        acc = float(np.mean(pred_cls == true_cls)) if len(true_cls) else 0.0
        cm_data: dict[str, Any] | None = None
        eff_k = max(k, num_classes) if task == "multiclass" else 2
        if eff_k <= 50:
            mat = np.zeros((eff_k, eff_k), dtype=np.int64)
            valid_mask = (true_cls >= 0) & (true_cls < eff_k) & (pred_cls >= 0) & (pred_cls < eff_k)
            np.add.at(mat, (true_cls[valid_mask], pred_cls[valid_mask]), 1)
            labels = class_names if len(class_names) == eff_k else [str(i) for i in range(eff_k)]
            cm_data = {"labels": labels, "matrix": mat.tolist()}
        return {"accuracy": acc}, cm_data

    # regression
    y_p = y_pred.reshape(len(y_pred), -1).astype(np.float32)
    y_t = y_true.reshape(len(y_true), -1).astype(np.float32)
    mae = float(np.mean(np.abs(y_p - y_t))) if len(y_t) else 0.0
    mse = float(np.mean((y_p - y_t) ** 2)) if len(y_t) else 0.0
    return {"mae": mae, "mse": mse}, None


def primary_metric_name(meta: dict[str, Any]) -> str:
    return "accuracy" if meta.get("task", "multiclass") in ("binary", "multiclass") else "mae"


def evaluate_onnx_file(
    onnx_path: Path,
    x_val: np.ndarray,
    y_val: np.ndarray,
    meta: dict[str, Any],
) -> tuple[str, float | None, list[str]]:
    import onnxruntime as ort

    warnings: list[str] = []
    metric_name = primary_metric_name(meta)
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        inp_name = inp.name
        n = min(len(x_val), 2000)
        xs = x_val[:n]
        if "int64" in inp.type:
            xs = xs.astype(np.int64)
        elif "int32" in inp.type:
            xs = xs.astype(np.int32)
        else:
            xs = xs.astype(np.float32)

        preds = []
        bs = 64
        for i in range(0, n, bs):
            out = sess.run(None, {inp_name: xs[i : i + bs]})[0]
            preds.append(out)
        y_pred = np.concatenate(preds, axis=0)
        eval_dict, _ = compute_eval_metrics(y_val[:n], y_pred, meta)
        return metric_name, eval_dict.get(metric_name), warnings
    except Exception as exc:
        warnings.append(f"ONNX evaluation failed: {exc}")
        return metric_name, None, warnings


def quantize_onnx_model(
    base_onnx: Path,
    out_path: Path,
    quantization: str,
    x_train: np.ndarray,
    meta: dict[str, Any],
) -> list[str]:
    warnings: list[str] = []
    out_sidecar = Path(f"{out_path}.data")
    if quantization == "none":
        import onnx

        model = onnx.load(str(base_onnx), load_external_data=True)
        out_sidecar.unlink(missing_ok=True)
        onnx.save_model(model, str(out_path), save_as_external_data=False)
        return warnings

    if quantization == "dynamic_int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic

        out_sidecar.unlink(missing_ok=True)
        quantize_dynamic(str(base_onnx), str(out_path), weight_type=QuantType.QInt8)
        return warnings

    if quantization == "static_int8":
        import onnxruntime as ort
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static

        sess = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        inp_name = inp.name
        if "int64" in inp.type:
            cal_data = x_train[:200].astype(np.int64)
        elif "int32" in inp.type:
            cal_data = x_train[:200].astype(np.int32)
        else:
            cal_data = x_train[:200].astype(np.float32)

        class _Reader(CalibrationDataReader):
            def __init__(self) -> None:
                self._idx = 0

            def get_next(self) -> dict[str, np.ndarray] | None:
                if self._idx >= len(cal_data):
                    return None
                batch = cal_data[self._idx : self._idx + 16]
                self._idx += 16
                return {inp_name: batch}

            def rewind(self) -> None:
                self._idx = 0

        # Pre-process if available, fallback to direct quantize_static
        prep_path = out_path.with_suffix(".prep.onnx")
        src_for_quant = base_onnx
        try:
            from onnxruntime.quantization import shape_inference

            shape_inference.quant_pre_process(str(base_onnx), str(prep_path))
            src_for_quant = prep_path
        except Exception:
            pass

        try:
            out_sidecar.unlink(missing_ok=True)
            quantize_static(
                str(src_for_quant),
                str(out_path),
                _Reader(),
                quant_format=QuantFormat.QDQ,
            )
        finally:
            prep_path.unlink(missing_ok=True)
            Path(f"{prep_path}.data").unlink(missing_ok=True)
        return warnings

    if quantization == "float16":
        import onnx
        from onnxconverter_common import float16

        model = onnx.load(str(base_onnx), load_external_data=True)
        model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
        out_sidecar.unlink(missing_ok=True)
        onnx.save_model(model_fp16, str(out_path), save_as_external_data=False)
        return warnings

    raise ValueError(f"Unsupported ONNX quantization {quantization!r}")
