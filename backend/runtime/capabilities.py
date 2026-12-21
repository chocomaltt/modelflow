from __future__ import annotations

import argparse
import json
import warnings
from typing import Any


def detect_tensorflow() -> dict[str, Any]:
    try:
        import os

        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        import keras

        gpus: list[str] = []
        for d in tf.config.list_physical_devices("GPU"):
            try:
                details = tf.config.experimental.get_device_details(d)
                gpus.append(details.get("device_name") or d.name)
            except Exception:
                gpus.append(d.name)

        formats: dict[str, list[str]] = {
            "keras": ["none", "int8"],
            "h5": ["none"],
            "savedmodel": ["none"],
            "tflite": ["none", "dynamic", "float16", "int8"],
        }
        has_litert = False
        try:
            import ai_edge_litert.interpreter  # noqa: F401

            has_litert = True
        except Exception:
            pass
        try:
            import tf2onnx  # noqa: F401
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401

            onnx_quants = ["none"]
            try:
                import onnxruntime.quantization  # noqa: F401

                onnx_quants.extend(["dynamic_int8", "static_int8"])
            except Exception:
                pass
            try:
                import onnxconverter_common  # noqa: F401

                onnx_quants.append("float16")
            except Exception:
                pass
            formats["onnx"] = onnx_quants
        except Exception:
            pass

        return {
            "available": True,
            "version": f"TF {tf.__version__} / Keras {keras.__version__}",
            "gpus": gpus,
            "formats": formats,
            "tflite_eval": has_litert,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "version": None,
            "gpus": [],
            "formats": {},
            "error": str(exc),
        }


def detect_pytorch() -> dict[str, Any]:
    try:
        import torch

        gpus: list[str] = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpus.append(torch.cuda.get_device_name(i))

        ts_quants = ["none", "float16"]
        try:
            if hasattr(torch, "ao") and hasattr(torch.ao, "quantization"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = torch.nn.Linear(4, 2)
                    _ = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
                ts_quants.append("dynamic_int8")
        except Exception:
            pass

        formats: dict[str, list[str]] = {
            "pt_state_dict": ["none", "float16", "bfloat16"],
            "torchscript": ts_quants,
        }
        if hasattr(torch, "export"):
            formats["torch_export"] = ["none"]

        try:
            import onnx  # noqa: F401
            import onnxscript  # noqa: F401
            import onnxruntime  # noqa: F401

            onnx_quants = ["none"]
            try:
                import onnxruntime.quantization  # noqa: F401

                onnx_quants.extend(["dynamic_int8", "static_int8"])
            except Exception:
                pass
            try:
                import onnxconverter_common  # noqa: F401

                onnx_quants.append("float16")
            except Exception:
                pass
            formats["onnx"] = onnx_quants
        except Exception:
            pass

        return {
            "available": True,
            "version": f"PyTorch {torch.__version__}",
            "gpus": gpus,
            "formats": formats,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "version": None,
            "gpus": [],
            "formats": {},
            "error": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=["tensorflow", "pytorch"], required=True)
    args = parser.parse_args()
    if args.framework == "tensorflow":
        res = detect_tensorflow()
    else:
        res = detect_pytorch()
    print(json.dumps(res))


if __name__ == "__main__":
    main()
