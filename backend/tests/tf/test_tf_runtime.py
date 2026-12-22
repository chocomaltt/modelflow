from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mfcore.jobspec import write_job_dir
from runtime.capabilities import detect_tensorflow
from tests.helpers import build_parity_cases, chain_graph, make_image_npz, make_iris_npz, make_text_npz

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _import_from_dir(job_dir: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, job_dir / "model_def.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tf_parity_shapes_and_params(tmp_path: Path):
    _, tab_meta = make_iris_npz(tmp_path)
    _, img_meta = make_image_npz(tmp_path)
    _, txt_meta = make_text_npz(tmp_path)
    dummy_npz = tmp_path / "prepared_iris.npz"

    cases = build_parity_cases("tensorflow", tab_meta, img_meta, txt_meta)
    assert len(cases) >= 15

    for idx, (name, graph, meta) in enumerate(cases):
        jdir = tmp_path / f"parity_{idx}_{name}"
        val = write_job_dir(jdir, graph, meta, dummy_npz)
        mod = _import_from_dir(jdir, f"tf_parity_mod_{idx}_{name}")
        model = mod.build_model()

        assert model.count_params() == val.total_params, f"{name}: count_params {model.count_params()} != {val.total_params}"
        for nid, nv in val.nodes.items():
            if nid in ("d", "tr"):
                continue
            layer = model.get_layer(nid)
            actual_shape = [int(x) for x in layer.output.shape[1:]]
            assert actual_shape == nv.output_shape, f"{name}/{nid}: {actual_shape} != {nv.output_shape}"


def test_tf_run_job_exports_and_train_py(tmp_path: Path):
    cap = {"tensorflow": detect_tensorflow()}
    assert cap["tensorflow"]["available"]
    assert cap["tensorflow"]["gpus"], "Expected GPU in TensorFlow runtime"

    # Use 32 features + wider MLP so tflite int8 is strictly smaller than float32
    npz_path, meta = make_iris_npz(tmp_path, n_features=32)
    exports = [
        {"format": "keras", "quantization": "none", "options": {}},
        {"format": "keras", "quantization": "int8", "options": {}},
        {"format": "h5", "quantization": "none", "options": {}},
        {"format": "savedmodel", "quantization": "none", "options": {}},
        {"format": "tflite", "quantization": "none", "options": {}},
        {"format": "tflite", "quantization": "dynamic", "options": {}},
        {"format": "tflite", "quantization": "float16", "options": {}},
        {"format": "tflite", "quantization": "int8", "options": {"int8_io": True}},
    ]
    if "onnx" in cap["tensorflow"]["formats"]:
        for q in cap["tensorflow"]["formats"]["onnx"]:
            exports.append({"format": "onnx", "quantization": q, "options": {}})

    g = chain_graph(
        [
            ("d", "Dataset", {"dataset_id": meta.dataset_id}),
            ("h1", "Dense", {"units": 128, "activation": "relu"}),
            ("h2", "Dense", {"units": 64, "activation": "relu"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ],
        framework="tensorflow",
        exports=exports,
        epochs=3,
    )

    job_dir = tmp_path / "tf_job"
    write_job_dir(job_dir, g, meta, npz_path, capabilities=cap)

    env = {"PATH": "", "PYTHONPATH": str(BACKEND_DIR)}
    import os

    full_env = os.environ.copy()
    full_env["PYTHONPATH"] = str(BACKEND_DIR)
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.run_job", str(job_dir)],
        cwd=BACKEND_DIR,
        env=full_env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"run_job failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    assert sum(1 for e in events if e["type"] == "epoch") == 3
    assert events[-1]["type"] == "done"
    assert not any(e["type"] == "error" for e in events)

    exp_records = json.loads((job_dir / "exports.json").read_text())
    assert len(exp_records) == len(exports)
    by_key = {(r["format"], r["quantization"]): r for r in exp_records}
    for r in exp_records:
        assert r["error"] is None, f"Export {r['format']}/{r['quantization']} failed: {r['error']}"
        assert (job_dir / r["file"]).exists()
        assert r["size_bytes"] > 0
        assert r["metric_value"] is not None, f"Export {r['format']}/{r['quantization']} missing metric"

    assert by_key[("tflite", "int8")]["size_bytes"] < by_key[("tflite", "none")]["size_bytes"]

    # Standalone train.py test
    run_dir = tmp_path / "standalone_tf"
    run_dir.mkdir()
    for fname in ("model_def.py", "meta.json"):
        shutil.copy2(job_dir / fname, run_dir / fname)
    shutil.copy2(npz_path, run_dir / "dataset.npz")
    train_txt = (job_dir / "train.py").read_text().replace("epochs=3", "epochs=1")
    (run_dir / "train.py").write_text(train_txt)

    subprocess.run([sys.executable, "train.py"], cwd=run_dir, env=full_env, check=True, capture_output=True, text=True)
    assert (run_dir / "model.keras").exists()


def test_tf_bundle_requirements_and_nan_safe_json_cpu(tmp_path: Path, monkeypatch):
    import os
    import zipfile
    import runtime.tf_runtime.train as tf_train

    cap = {"tensorflow": detect_tensorflow()}
    assert cap["tensorflow"]["available"]

    npz_path, meta = make_iris_npz(tmp_path, n_features=8)
    exports = [{"format": "keras", "quantization": "none", "options": {}}]
    if "onnx" in cap["tensorflow"]["formats"]:
        exports.append({"format": "onnx", "quantization": "none", "options": {}})
    g = chain_graph(
        [
            ("d", "Dataset", {"dataset_id": meta.dataset_id}),
            ("h1", "Dense", {"units": 8, "activation": "relu"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ],
        framework="tensorflow",
        exports=exports,
        epochs=1,
    )

    # 1. Verify bundle.zip requirements.txt excludes pytest via CPU run_job (and ONNX export has no sidecar)
    job_dir = tmp_path / "tf_cpu_bundle_job"
    write_job_dir(job_dir, g, meta, npz_path, capabilities=cap)
    full_env = os.environ.copy()
    full_env["PYTHONPATH"] = str(BACKEND_DIR)
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.run_job", str(job_dir)],
        cwd=BACKEND_DIR,
        env=full_env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"run_job failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert not list(job_dir.glob("*.onnx.data"))

    with zipfile.ZipFile(job_dir / "bundle.zip", "r") as zf:
        req_text = zf.read("requirements.txt").decode("utf-8")
    pkgs = [
        ln.strip().split("[")[0].split("=")[0].split(">")[0].split("<")[0].strip().lower()
        for ln in req_text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert "tensorflow" in pkgs
    assert "keras" in pkgs
    assert "pytest" not in pkgs

    # 2. Verify NaN/Inf metrics in BOTH history.json and eval.json serialize cleanly with allow_nan=False
    raw = np.load(npz_path)
    x_train_nan = np.full_like(raw["x_train"], np.nan)
    x_val_nan = np.full_like(raw["x_val"], np.nan)
    nan_npz = tmp_path / "prepared_nan.npz"
    np.savez(nan_npz, x_train=x_train_nan, y_train=raw["y_train"], x_val=x_val_nan, y_val=raw["y_val"])

    nan_dir = tmp_path / "tf_nan_job"
    g_nan = chain_graph(
        [
            ("d", "Dataset", {"dataset_id": meta.dataset_id}),
            ("h1", "Dense", {"units": 8, "activation": "linear"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ],
        framework="tensorflow",
        exports=[{"format": "keras", "quantization": "none", "options": {}}],
        epochs=1,
    )
    write_job_dir(nan_dir, g_nan, meta, nan_npz, capabilities=cap)
    monkeypatch.setattr(
        tf_train,
        "compute_eval_metrics",
        lambda *_args, **_kwargs: ({"accuracy": float("nan"), "loss": float("-inf")}, None),
    )
    _, eval_metrics, _, _, _ = tf_train.run_tf_training(nan_dir)
    assert eval_metrics == {"accuracy": None, "loss": None}

    for fname in ("history.json", "eval.json"):
        text = (nan_dir / fname).read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert json.loads((nan_dir / "eval.json").read_text(encoding="utf-8"))["metrics"] == {
        "accuracy": None,
        "loss": None,
    }
    hist_logs = json.loads((nan_dir / "history.json").read_text(encoding="utf-8"))["epochs"][0]["logs"]
    assert hist_logs["loss"] is None
