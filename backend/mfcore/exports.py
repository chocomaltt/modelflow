from __future__ import annotations

from typing import Any

# Static export & quantization capability matrix.
# Runtime capability detection filters this further based on installed optional packages.
EXPORT_MATRIX: dict[str, dict[str, dict[str, Any]]] = {
    "tensorflow": {
        "keras": {
            "label": "Keras (.keras)",
            "file": "model.keras",
            "quantizations": ["none", "int8"],
            "description": "Native Keras 3 archive format. 'int8' applies Keras post-training quantization to Dense/Embedding layers.",
            "options": [],
        },
        "h5": {
            "label": "Legacy HDF5 (.h5)",
            "file": "model.h5",
            "quantizations": ["none"],
            "description": "Legacy Keras HDF5 format.",
            "options": [],
        },
        "savedmodel": {
            "label": "TF SavedModel (.zip)",
            "file": "savedmodel.zip",
            "quantizations": ["none"],
            "description": "TensorFlow SavedModel directory packaged as a zip archive.",
            "options": [],
        },
        "tflite": {
            "label": "TensorFlow Lite (.tflite)",
            "file": "model.tflite",
            "quantizations": ["none", "dynamic", "float16", "int8"],
            "description": "Edge deployment format for LiteRT / TFLite.",
            "options": [
                {
                    "name": "int8_io",
                    "kind": "bool",
                    "default": False,
                    "for_quantization": ["int8"],
                    "help": "Use int8 input and output tensors for full integer microcontrollers/accelerators.",
                }
            ],
        },
        "onnx": {
            "label": "ONNX (.onnx)",
            "file": "model.onnx",
            "quantizations": ["none", "dynamic_int8", "static_int8", "float16"],
            "description": "Open Neural Network Exchange format (requires tf2onnx).",
            "options": [],
        },
    },
    "pytorch": {
        "pt_state_dict": {
            "label": "PyTorch State Dict (.pt)",
            "file": "model_state.pt",
            "quantizations": ["none", "float16", "bfloat16"],
            "description": "PyTorch state_dict paired with model_def.py and mf_torch_layers.py.",
            "options": [],
        },
        "torchscript": {
            "label": "TorchScript (.pt)",
            "file": "model_scripted.pt",
            "quantizations": ["none", "float16", "dynamic_int8"],
            "description": "Traced standalone TorchScript module.",
            "options": [],
        },
        "torch_export": {
            "label": "PyTorch ExportedProgram (.pt2)",
            "file": "model.pt2",
            "quantizations": ["none"],
            "description": "torch.export.save archive with dynamic batch dimension.",
            "options": [],
        },
        "onnx": {
            "label": "ONNX (.onnx)",
            "file": "model.onnx",
            "quantizations": ["none", "dynamic_int8", "static_int8", "float16"],
            "description": "Open Neural Network Exchange format exported via torch.onnx.export.",
            "options": [],
        },
    },
}

DEFAULT_EXPORT_BY_FRAMEWORK: dict[str, list[dict[str, Any]]] = {
    "tensorflow": [{"format": "keras", "quantization": "none", "options": {}}],
    "pytorch": [{"format": "pt_state_dict", "quantization": "none", "options": {}}],
}


def export_filename(framework: str, fmt: str, quantization: str) -> str:
    base = EXPORT_MATRIX[framework][fmt]["file"]
    if quantization == "none":
        return base
    stem, dot, ext = base.rpartition(".")
    if not dot:
        return f"{base}_{quantization}"
    return f"{stem}_{quantization}.{ext}"


def is_valid_export_spec(
    framework: str,
    fmt: str,
    quantization: str,
    capabilities: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    fw_formats = EXPORT_MATRIX.get(framework)
    if not fw_formats:
        return False, f"Unsupported framework {framework!r}"
    fmt_info = fw_formats.get(fmt)
    if not fmt_info:
        return False, f"Save format {fmt!r} is not supported for {framework}"
    if quantization not in fmt_info["quantizations"]:
        return (
            False,
            f"Quantization {quantization!r} is not supported for {framework}/{fmt}",
        )
    if capabilities is not None:
        fw_cap = capabilities.get(framework)
        if isinstance(fw_cap, dict):
            if not fw_cap.get("available", True):
                return False, fw_cap.get("error") or f"Framework {framework} is not available"
            cap_formats = fw_cap.get("formats", {})
            if cap_formats:
                if fmt not in cap_formats:
                    return False, f"Save format {fmt!r} is unavailable in current {framework} runtime"
                if quantization not in cap_formats[fmt]:
                    return (
                        False,
                        f"Quantization {quantization!r} for {fmt!r} is unavailable in current {framework} runtime",
                    )
    return True, None
