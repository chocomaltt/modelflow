from __future__ import annotations

import copy
import shutil
import sys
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


def _example_tensor(x_arr: np.ndarray, meta: dict[str, Any], n: int = 2):
    import torch

    sample = x_arr[:n]
    if len(sample) < n and len(sample) > 0:
        reps = [n] + [1] * (sample.ndim - 1)
        sample = np.tile(sample[:1], reps)
    if meta.get("input_dtype") == "int32":
        return torch.from_numpy(sample.astype(np.int64))
    return torch.from_numpy(sample.astype(np.float32))


def _eval_torch_callable(fn: Any, x_val: np.ndarray, y_val: np.ndarray, meta: dict[str, Any], device: str = "cpu", dtype: Any = None) -> tuple[str, float | None]:
    import torch

    metric_name = primary_metric_name(meta)
    n = min(len(x_val), 2000)
    if meta.get("input_dtype") == "int32":
        xt = torch.from_numpy(x_val[:n].astype(np.int64))
    else:
        xt = torch.from_numpy(x_val[:n].astype(np.float32))
        if dtype is not None:
            xt = xt.to(dtype)

    preds = []
    with torch.no_grad():
        for i in range(0, n, 64):
            xb = xt[i : i + 64].to(device)
            out = fn(xb).float().cpu().numpy()
            preds.append(out)
    y_pred = np.concatenate(preds, axis=0)
    ev, _ = compute_eval_metrics(y_val[:n], y_pred, meta)
    return metric_name, ev.get(metric_name)


def run_torch_exports(
    model_cpu: Any,
    baseline_path: Path,
    eval_metrics: dict[str, float],
    exports: list[dict[str, Any]],
    job_dir: Path,
    meta: dict[str, Any],
    data: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    import torch

    if str(job_dir) not in sys.path:
        sys.path.insert(0, str(job_dir))
    from model_def import build_model  # type: ignore[import-not-found]

    baseline_size = baseline_path.stat().st_size
    metric_name = primary_metric_name(meta)
    baseline_metric = eval_metrics.get(metric_name)

    x_train = data["x_train"]
    x_val = data["x_val"]
    y_val = data["y_val"]

    model_cpu = model_cpu.cpu().eval()
    ex2 = _example_tensor(x_val if len(x_val) else x_train, meta, n=2)
    is_int_in = meta.get("input_dtype") == "int32"

    results: list[dict[str, Any]] = []
    for spec in exports:
        fmt = str(spec["format"])
        quant = str(spec.get("quantization", "none"))
        out_name = export_filename("pytorch", fmt, quant)
        out_path = job_dir / out_name
        warnings: list[str] = []
        metric_val: float | None = None
        err_msg: str | None = None

        try:
            if fmt == "pt_state_dict":
                if quant == "none":
                    if out_path != baseline_path:
                        shutil.copy2(baseline_path, out_path)
                    reloaded = build_model().eval()
                    reloaded.load_state_dict(torch.load(out_path, map_location="cpu", weights_only=True))
                    _, metric_val = _eval_torch_callable(reloaded, x_val, y_val, meta, device="cpu")
                elif quant in ("float16", "bfloat16"):
                    dt = torch.float16 if quant == "float16" else torch.bfloat16
                    m_cast = copy.deepcopy(model_cpu).to(dt)
                    torch.save(m_cast.state_dict(), out_path)
                    if torch.cuda.is_available():
                        reloaded = build_model().to(dt).to("cuda").eval()
                        reloaded.load_state_dict(torch.load(out_path, map_location="cuda", weights_only=True))
                        _, metric_val = _eval_torch_callable(
                            reloaded, x_val, y_val, meta, device="cuda", dtype=None if is_int_in else dt
                        )
                    elif quant == "bfloat16":
                        reloaded = build_model().to(dt).eval()
                        reloaded.load_state_dict(torch.load(out_path, map_location="cpu", weights_only=True))
                        _, metric_val = _eval_torch_callable(
                            reloaded, x_val, y_val, meta, device="cpu", dtype=None if is_int_in else dt
                        )
                    else:
                        warnings.append("float16 evaluation skipped because CUDA is unavailable.")
                else:
                    raise ValueError(f"Unsupported pt_state_dict quantization {quant!r}")

            elif fmt == "torchscript":
                if quant == "none":
                    with torch.no_grad():
                        traced = torch.jit.trace(model_cpu, ex2)
                    traced.save(str(out_path))
                    loaded = torch.jit.load(str(out_path), map_location="cpu").eval()
                    _, metric_val = _eval_torch_callable(loaded, x_val, y_val, meta, device="cpu")
                elif quant == "float16":
                    if not torch.cuda.is_available():
                        raise RuntimeError("TorchScript float16 export requires CUDA.")
                    m_half = copy.deepcopy(model_cpu).half().cuda().eval()
                    ex_cuda = ex2.cuda() if is_int_in else ex2.half().cuda()
                    with torch.no_grad():
                        traced = torch.jit.trace(m_half, ex_cuda)
                    traced.save(str(out_path))
                    loaded = torch.jit.load(str(out_path), map_location="cuda").eval()
                    _, metric_val = _eval_torch_callable(
                        loaded, x_val, y_val, meta, device="cuda", dtype=None if is_int_in else torch.float16
                    )
                elif quant == "dynamic_int8":
                    eligible = any(isinstance(m, (torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU)) for m in model_cpu.modules())
                    if not eligible:
                        warnings.append("dynamic_int8 only quantizes Linear/LSTM/GRU layers; none found.")
                    q_model = torch.ao.quantization.quantize_dynamic(
                        copy.deepcopy(model_cpu),
                        {torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU},
                        dtype=torch.qint8,
                    ).eval()
                    with torch.no_grad():
                        traced = torch.jit.trace(q_model, ex2)
                    traced.save(str(out_path))
                    loaded = torch.jit.load(str(out_path), map_location="cpu").eval()
                    _, metric_val = _eval_torch_callable(loaded, x_val, y_val, meta, device="cpu")
                else:
                    raise ValueError(f"Unsupported torchscript quantization {quant!r}")

            elif fmt == "torch_export":
                batch_dim = torch.export.Dim("batch", min=1)
                try:
                    ep = torch.export.export(
                        model_cpu,
                        (ex2,),
                        dynamic_shapes={"x": {0: batch_dim}},
                    )
                except Exception:
                    ep = torch.export.export(model_cpu, (ex2,))
                    warnings.append("Exported with static batch dimension fallback.")
                torch.export.save(ep, str(out_path))
                loaded_ep = torch.export.load(str(out_path))
                mod = loaded_ep.module()
                try:
                    _, metric_val = _eval_torch_callable(mod, x_val, y_val, meta, device="cpu")
                except Exception as exc:
                    warnings.append(f"torch.export evaluation skipped: {exc}")

            elif fmt == "onnx":
                base_onnx = job_dir / "_base_torch.onnx"
                base_onnx_data = Path(f"{base_onnx}.data")
                base_onnx.unlink(missing_ok=True)
                base_onnx_data.unlink(missing_ok=True)
                exported = False
                try:
                    try:
                        batch_dim = torch.export.Dim("batch", min=1)
                        torch.onnx.export(
                            model_cpu,
                            (ex2,),
                            str(base_onnx),
                            input_names=["input"],
                            output_names=["output"],
                            dynamic_shapes={"x": {0: batch_dim}},
                            dynamo=True,
                            external_data=False,
                        )
                        exported = True
                    except Exception as exc:
                        warnings.append(f"dynamo ONNX export fell back to legacy exporter ({exc}).")
                    if not exported:
                        base_onnx.unlink(missing_ok=True)
                        base_onnx_data.unlink(missing_ok=True)
                        torch.onnx.export(
                            model_cpu,
                            (ex2,),
                            str(base_onnx),
                            input_names=["input"],
                            output_names=["output"],
                            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                            dynamo=False,
                        )
                    qw = quantize_onnx_model(base_onnx, out_path, quant, x_train, meta)
                    warnings.extend(qw)
                    _, metric_val, ew = evaluate_onnx_file(out_path, x_val, y_val, meta)
                    warnings.extend(ew)
                finally:
                    if base_onnx != out_path:
                        base_onnx.unlink(missing_ok=True)
                    base_onnx_data.unlink(missing_ok=True)
            else:
                raise ValueError(f"Unsupported PyTorch export format {fmt!r}")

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
