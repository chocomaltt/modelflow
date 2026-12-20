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
