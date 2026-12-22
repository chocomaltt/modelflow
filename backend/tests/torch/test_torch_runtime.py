from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mfcore.jobspec import write_job_dir
from runtime.capabilities import detect_pytorch
from tests.helpers import build_parity_cases, chain_graph, make_image_npz, make_iris_npz, make_text_npz

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _import_from_dir(job_dir: Path, name: str):
    if str(job_dir) not in sys.path:
        sys.path.insert(0, str(job_dir))
    # Clear cached mf_torch_layers if needed
    spec = importlib.util.spec_from_file_location(name, job_dir / "model_def.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _count_torch_params_and_buffers(model: torch.nn.Module) -> int:
    p_count = sum(p.numel() for p in model.parameters())
    b_count = sum(
        b.numel() for name, b in model.named_buffers() if not name.endswith("num_batches_tracked")
    )
    return p_count + b_count


def test_torch_parity_shapes_and_params(tmp_path: Path):
    _, tab_meta = make_iris_npz(tmp_path)
    _, img_meta = make_image_npz(tmp_path)
    _, txt_meta = make_text_npz(tmp_path)
    dummy_npz = tmp_path / "prepared_iris.npz"

    cases = build_parity_cases("pytorch", tab_meta, img_meta, txt_meta)
    assert len(cases) >= 15

    for idx, (name, graph, meta) in enumerate(cases):
        jdir = tmp_path / f"pt_parity_{idx}_{name}"
        val = write_job_dir(jdir, graph, meta, dummy_npz)
        mod = _import_from_dir(jdir, f"pt_parity_mod_{idx}_{name}")
        model = mod.build_model().eval()

        actual_params = _count_torch_params_and_buffers(model)
        assert actual_params == val.total_params, f"{name}: torch params {actual_params} != {val.total_params}"

        # Verify end-to-end forward output shape and intermediate shapes via hooks
        observed: dict[str, list[int]] = {}
        hooks = []
        for nid in val.nodes:
            if nid in ("d", "tr"):
                continue
            attr = f"m_{nid.replace('-', '_')}"
            sub = getattr(model, attr, None)
            if sub is not None:
                def _make_hook(k: str):
                    def _hook(_m, _inp, out):
                        observed[k] = list(out.shape[1:])
                    return _hook
                hooks.append(sub.register_forward_hook(_make_hook(nid)))

        if meta.input_dtype == "int32":
            x_ex = torch.ones((2, *meta.input_shape), dtype=torch.long)
        else:
            x_ex = torch.randn((2, *meta.input_shape), dtype=torch.float32)

        with torch.no_grad():
            y = model(x_ex)
        for h in hooks:
            h.remove()

        assert list(y.shape[1:]) == val.nodes["out"].output_shape, f"{name} final shape mismatch"
        for nid, obs_shape in observed.items():
            assert obs_shape == val.nodes[nid].output_shape, f"{name}/{nid}: {obs_shape} != {val.nodes[nid].output_shape}"


def test_torch_run_job_exports_and_train_py(tmp_path: Path):
    cap = {"pytorch": detect_pytorch()}
    assert cap["pytorch"]["available"]
    assert cap["pytorch"]["gpus"], "Expected CUDA GPU in PyTorch runtime"

    npz_path, meta = make_iris_npz(tmp_path, n_features=16)
    exports = [
        {"format": "pt_state_dict", "quantization": "none", "options": {}},
        {"format": "pt_state_dict", "quantization": "float16", "options": {}},
        {"format": "pt_state_dict", "quantization": "bfloat16", "options": {}},
        {"format": "torchscript", "quantization": "none", "options": {}},
        {"format": "torchscript", "quantization": "float16", "options": {}},
        {"format": "torch_export", "quantization": "none", "options": {}},
    ]
    if "dynamic_int8" in cap["pytorch"]["formats"].get("torchscript", []):
        exports.append({"format": "torchscript", "quantization": "dynamic_int8", "options": {}})
    if "onnx" in cap["pytorch"]["formats"]:
        for q in cap["pytorch"]["formats"]["onnx"]:
            exports.append({"format": "onnx", "quantization": q, "options": {}})

    g = chain_graph(
        [
            ("d", "Dataset", {"dataset_id": meta.dataset_id}),
            ("h1", "Dense", {"units": 64, "activation": "relu"}),
            ("h2", "Dense", {"units": 32, "activation": "relu"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ],
        framework="pytorch",
        exports=exports,
        epochs=3,
    )

    job_dir = tmp_path / "pt_job"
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
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    assert sum(1 for e in events if e["type"] == "epoch") == 3
    assert events[-1]["type"] == "done"
    assert not any(e["type"] == "error" for e in events)

    exp_records = json.loads((job_dir / "exports.json").read_text())
    assert len(exp_records) == len(exports)
    for r in exp_records:
        assert r["error"] is None, f"Export {r['format']}/{r['quantization']} failed: {r['error']}"
        assert (job_dir / r["file"]).exists()
        assert r["size_bytes"] > 0
        assert r["metric_value"] is not None, f"Export {r['format']}/{r['quantization']} missing metric"
        # Check we didn't fall back to static batch in torch_export
        if r["format"] == "torch_export":
            assert not any("static batch" in w for w in r["warnings"]), f"torch_export fell back to static batch: {r['warnings']}"

    # Standalone train.py test
    run_dir = tmp_path / "standalone_pt"
    run_dir.mkdir()
    for fname in ("model_def.py", "mf_torch_layers.py", "meta.json"):
        shutil.copy2(job_dir / fname, run_dir / fname)
    shutil.copy2(npz_path, run_dir / "dataset.npz")
    train_txt = (job_dir / "train.py").read_text().replace("epochs=3", "epochs=1")
    (run_dir / "train.py").write_text(train_txt)

    subprocess.run([sys.executable, "train.py"], cwd=run_dir, env=full_env, check=True, capture_output=True, text=True)
    assert (run_dir / "model_state.pt").exists()


def test_torch_onnx_portable_single_file_and_bundle_requirements_cpu(tmp_path: Path):
    import zipfile
    import numpy as np
    import onnxruntime as ort

    cap = {"pytorch": detect_pytorch()}
    assert cap["pytorch"]["available"]
    assert "onnx" in cap["pytorch"]["formats"]

    npz_path, meta = make_iris_npz(tmp_path, n_features=16)
    onnx_quants = cap["pytorch"]["formats"]["onnx"]
    exports = [{"format": "onnx", "quantization": q, "options": {}} for q in onnx_quants]
    g = chain_graph(
        [
            ("d", "Dataset", {"dataset_id": meta.dataset_id}),
            ("h1", "Dense", {"units": 64, "activation": "relu"}),
            ("h2", "Dense", {"units": 32, "activation": "relu"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ],
        framework="pytorch",
        exports=exports,
        epochs=1,
    )

    job_dir = tmp_path / "pt_onnx_cpu_job"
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

    # No sidecar or temporary base ONNX files remain in job_dir
    assert not (job_dir / "_base_torch.onnx").exists()
    assert not (job_dir / "_base_torch.onnx.data").exists()
    assert not list(job_dir.glob("*.onnx.data")), f"Unexpected sidecars: {list(job_dir.glob('*.onnx.data'))}"

    exp_records = json.loads((job_dir / "exports.json").read_text(encoding="utf-8"))
    assert len(exp_records) == len(exports)
    for r in exp_records:
        assert r["error"] is None, f"ONNX {r['quantization']} failed: {r['error']}"
        assert (job_dir / r["file"]).exists()
        assert r["size_bytes"] == (job_dir / r["file"]).stat().st_size

    rec = next(r for r in exp_records if r["format"] == "onnx" and r["quantization"] == "none")
    model_onnx = job_dir / rec["file"]
    # Size accurately includes inlined model weights (> 3,000 float32 params => > 12 KB)
    assert rec["size_bytes"] == model_onnx.stat().st_size
    assert rec["size_bytes"] > 10_000

    # Copy ONLY model.onnx to an isolated temp directory (no sidecar) and run CPU inference
    isolated_dir = tmp_path / "isolated_onnx"
    isolated_dir.mkdir()
    isolated_model = isolated_dir / model_onnx.name
    shutil.copy2(model_onnx, isolated_model)

    raw = np.load(npz_path)
    x_sample = raw["x_val"][:4].astype(np.float32)
    sess = ort.InferenceSession(str(isolated_model), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out = sess.run(None, {inp_name: x_sample})[0]
    assert out.shape == (4, 3)
    assert np.all(np.isfinite(out))

    # Verify bundle.zip requirements.txt includes torch and excludes pytest
    with zipfile.ZipFile(job_dir / "bundle.zip", "r") as zf:
        req_text = zf.read("requirements.txt").decode("utf-8")
    pkgs = [
        ln.strip().split("[")[0].split("=")[0].split(">")[0].split("<")[0].strip().lower()
        for ln in req_text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert "torch" in pkgs
    assert "pytest" not in pkgs


def test_torch_training_sanitizes_nan_inf_history_and_eval_cpu(tmp_path: Path, monkeypatch):
    import runtime.torch_runtime.train as pt_train

    npz_path, meta = make_iris_npz(tmp_path, n_features=8)
    g = chain_graph(
        [
            ("d", "Dataset", {"dataset_id": meta.dataset_id}),
            ("h1", "Dense", {"units": 8, "activation": "relu"}),
            ("out", "Output", {}),
            ("tr", "Trainer", {}),
        ],
        framework="pytorch",
        exports=[{"format": "pt_state_dict", "quantization": "none", "options": {}}],
        epochs=1,
    )
    job_dir = tmp_path / "pt_nan_job"
    write_job_dir(job_dir, g, meta, npz_path)

    monkeypatch.setattr(
        pt_train,
        "compute_eval_metrics",
        lambda *_args, **_kwargs: ({"accuracy": float("nan"), "loss": float("inf")}, None),
    )
    monkeypatch.setattr(
        pt_train,
        "_batch_metric",
        lambda *_args, **_kwargs: {"accuracy": float("-inf")},
    )

    _, eval_metrics, _, _, _ = pt_train.run_torch_training(job_dir)
    assert eval_metrics == {"accuracy": None, "loss": None}

    for fname in ("history.json", "eval.json"):
        text = (job_dir / fname).read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    eval_data = json.loads((job_dir / "eval.json").read_text(encoding="utf-8"))
    assert eval_data["metrics"] == {"accuracy": None, "loss": None}
    hist_data = json.loads((job_dir / "history.json").read_text(encoding="utf-8"))
    assert hist_data["epochs"][0]["logs"]["accuracy"] is None
    assert hist_data["epochs"][0]["logs"]["val_accuracy"] is None
