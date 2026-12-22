from __future__ import annotations

import ast
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.datasets.registry as reg
import app.jobs.manager as jm_mod
from app.datasets.prepare import prepare_dataset
from app.datasets.sources import load_builtin_source, load_upload_source
from app.jobs.manager import JobManager
from app.main import create_app
from mfcore.catalog import default_params
from mfcore.codegen.keras_gen import generate_keras_model_def, generate_keras_train_py
from mfcore.codegen.torch_gen import generate_torch_model_def, generate_torch_train_py
from mfcore.graph import validate_graph
from mfcore.jobspec import write_job_dir
from mfcore.schemas import DatasetMeta, Edge, Graph, Node
from runtime.common import emit


@pytest.fixture
def temp_env(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    jobs_dir = tmp_path / "jobs"
    monkeypatch.setattr(cfg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(reg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "JOBS_DIR", jobs_dir)
    return tmp_path


def _tab_meta(task="multiclass", num_classes=3, n_features=4) -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_00000001",
        kind="tabular",
        task=task,
        input_shape=[n_features],
        num_classes=num_classes if task != "regression" else 0,
        n_targets=1,
        n_train=100,
        n_val=20,
    )


def _img_meta() -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_00000002",
        kind="image",
        task="multiclass",
        input_shape=[28, 28, 1],
        num_classes=10,
        n_train=100,
        n_val=20,
    )


def _seq_meta() -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_00000003",
        kind="tabular",
        task="multiclass",
        input_shape=[16, 4],
        num_classes=3,
        n_train=100,
        n_val=20,
    )


def _mk(nodes: list[Node], edges: list[Edge]) -> Graph:
    return Graph(nodes=nodes, edges=edges)


def test_scalar_int_conv2d_and_maxpool1d_stride_parity():
    g_img = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000002"}),
            Node(id="c", type="Conv2D", params={**default_params("Conv2D"), "kernel_size": 3, "strides": 1, "dilation_rate": 1}),
            Node(id="p", type="MaxPooling2D", params={**default_params("MaxPooling2D"), "pool_size": 2, "strides": 2}),
            Node(id="f", type="Flatten"),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params=default_params("Trainer")),
        ],
        [
            Edge(id="e1", source="d", target="c"),
            Edge(id="e2", source="c", target="p"),
            Edge(id="e3", source="p", target="f"),
            Edge(id="e4", source="f", target="o"),
            Edge(id="e5", source="o", target="t"),
        ],
    )
    val = validate_graph(g_img, _img_meta())
    assert val.valid
    k_src = generate_keras_model_def(g_img, _img_meta(), val)
    t_src = generate_torch_model_def(g_img, _img_meta(), val)
    ast.parse(k_src)
    ast.parse(t_src)
    assert "kernel_size=(3, 3)" in k_src
    assert "kernel_size=(3, 3)" in t_src

    g_seq = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000003"}),
            Node(id="p", type="MaxPooling1D", params={"pool_size": 4, "padding": "valid"}),
            Node(id="f", type="Flatten"),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params=default_params("Trainer")),
        ],
        [
            Edge(id="e1", source="d", target="p"),
            Edge(id="e2", source="p", target="f"),
            Edge(id="e3", source="f", target="o"),
            Edge(id="e4", source="o", target="t"),
        ],
    )
    v_seq = validate_graph(g_seq, _seq_meta())
    assert v_seq.valid
    assert v_seq.nodes["p"].output_shape == [4, 4]
    assert "pool_size=4, strides=4" in generate_keras_model_def(g_seq, _seq_meta(), v_seq)
    assert "pool_size=4, strides=4" in generate_torch_model_def(g_seq, _seq_meta(), v_seq)


def test_validation_rejects_bad_types_nan_inf_bool_and_padding():
    meta = _tab_meta()
    # Non-numeric units
    g_units = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="h", type="Dense", params={"units": "abc"}),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params=default_params("Trainer")),
        ],
        [
            Edge(id="e1", source="d", target="h"),
            Edge(id="e2", source="h", target="o"),
            Edge(id="e3", source="o", target="t"),
        ],
    )
    assert not validate_graph(g_units, meta).valid

    # Boolean epochs / NaN lr / Inf l2 / NaN dropout rate
    for bad_node in [
        Node(id="t", type="Trainer", params={**default_params("Trainer"), "epochs": True}),
        Node(id="t", type="Trainer", params={**default_params("Trainer"), "learning_rate": float("nan")}),
        Node(id="t", type="Trainer", params={**default_params("Trainer"), "learning_rate": float("inf")}),
        Node(id="t", type="Trainer", params={**default_params("Trainer"), "batch_size": False}),
    ]:
        g_bad = _mk(
            [
                Node(id="d", type="Dataset", params={"dataset_id": "ds_00000001"}),
                Node(id="o", type="Output", params=default_params("Output")),
                bad_node,
            ],
            [Edge(id="e1", source="d", target="o"), Edge(id="e2", source="o", target="t")],
        )
        assert not validate_graph(g_bad, meta).valid

    # MaxPooling1D bogus padding
    g_pad = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000003"}),
            Node(id="p", type="MaxPooling1D", params={"pool_size": 2, "padding": "bogus"}),
            Node(id="f", type="Flatten"),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params=default_params("Trainer")),
        ],
        [
            Edge(id="e1", source="d", target="p"),
            Edge(id="e2", source="p", target="f"),
            Edge(id="e3", source="f", target="o"),
            Edge(id="e4", source="o", target="t"),
        ],
    )
    assert not validate_graph(g_pad, _seq_meta()).valid

    # BatchNormalization with batch_size=1
    g_bn = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="bn", type="BatchNormalization"),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params={**default_params("Trainer"), "batch_size": 1}),
        ],
        [
            Edge(id="e1", source="d", target="bn"),
            Edge(id="e2", source="bn", target="o"),
            Edge(id="e3", source="o", target="t"),
        ],
    )
    assert not validate_graph(g_bn, meta).valid


def test_task_output_loss_mismatches_hard_block():
    cases = [
        (_tab_meta("multiclass", 3), {"units": 99}, {}),
        (_tab_meta("regression", 0), {"activation": "sigmoid"}, {}),
        (_tab_meta("regression", 0), {"activation": "softmax"}, {}),
        (_tab_meta("regression", 0), {}, {"loss": "sparse_categorical_crossentropy"}),
        (_tab_meta("multiclass", 3), {"activation": "sigmoid"}, {}),
        (_tab_meta("multiclass", 3), {}, {"loss": "binary_crossentropy"}),
        (_tab_meta("binary", 2), {"activation": "softmax"}, {}),
        (_tab_meta("binary", 2), {}, {"loss": "sparse_categorical_crossentropy"}),
        (_tab_meta("multiclass", 3), {"activation": "linear"}, {}),
        (_tab_meta("binary", 2), {"activation": "linear"}, {}),
    ]
    for meta, out_p, tr_p in cases:
        g = _mk(
            [
                Node(id="d", type="Dataset", params={"dataset_id": meta.dataset_id}),
                Node(id="o", type="Output", params={**default_params("Output"), **out_p}),
                Node(id="t", type="Trainer", params={**default_params("Trainer"), **tr_p}),
            ],
            [Edge(id="e1", source="d", target="o"), Edge(id="e2", source="o", target="t")],
        )
        res = validate_graph(g, meta)
        assert not res.valid, f"Expected invalid for {meta.task}, out={out_p}, tr={tr_p}"


def test_emit_sanitizes_nan_and_inf(capsys):
    emit("epoch", epoch=1, logs={"loss": float("nan"), "val_loss": float("inf"), "acc": 0.9})
    line = capsys.readouterr().out.strip()
    assert "NaN" not in line and "Infinity" not in line
    parsed = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["logs"]["loss"] is None
    assert parsed["logs"]["val_loss"] is None
    assert parsed["logs"]["acc"] == 0.9


def test_bundle_requirements_for_pytorch_and_tf(tmp_path: Path):
    from runtime.run_job import _build_bundle

    npz = tmp_path / "dataset.npz"
    np.savez(npz, x_train=np.zeros((2, 4), dtype=np.float32), y_train=np.zeros((2,), dtype=np.int64))

    for fw in ("pytorch", "tensorflow"):
        jdir = tmp_path / f"job_{fw}"
        jdir.mkdir()
        (jdir / "train.py").write_text("# train\n", encoding="utf-8")
        (jdir / "model_def.py").write_text("# model\n", encoding="utf-8")
        job = {"framework": fw, "dataset_npz": str(npz)}
        _build_bundle(jdir, job, [])

        bundle = jdir / "bundle.zip"
        assert bundle.exists()
        with zipfile.ZipFile(bundle, "r") as zf:
            assert "requirements.txt" in zf.namelist()
            req_text = zf.read("requirements.txt").decode("utf-8")

        lines = [ln.strip() for ln in req_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        pkgs = [ln.split("[")[0].split("=")[0].split(">")[0].split("<")[0].strip().lower() for ln in lines]
        assert "pytest" not in pkgs, f"{fw} bundle requirements must exclude pytest: {lines}"
        assert "numpy" in pkgs
        if fw == "pytorch":
            assert "torch" in pkgs, f"PyTorch bundle requirements must include torch: {lines}"
            assert "onnx" in pkgs
            assert "onnxruntime" in pkgs
        else:
            assert "tensorflow" in pkgs
            assert "keras" in pkgs

    # Ensure dev requirements files used by Makefile still exist and retain pytest
    backend_root = Path(__file__).resolve().parents[2]
    assert "pytest" in (backend_root / "requirements-torch.txt").read_text(encoding="utf-8")
    assert "pytest" in (backend_root / "requirements-tf.txt").read_text(encoding="utf-8")


def test_generated_train_py_dataset_flag_and_torch_reg_logging():
    meta = _tab_meta()
    g_tf = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="h", type="Dense", params={**default_params("Dense"), "l2": 0.01}),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params={**default_params("Trainer"), "optimizer_params": {"nesterov": True, "x": None}}),
        ],
        [Edge(id="e1", source="d", target="h"), Edge(id="e2", source="h", target="o"), Edge(id="e3", source="o", target="t")],
    )
    val_tf = validate_graph(g_tf, meta)
    src_tf = generate_keras_train_py(g_tf, meta, val_tf)
    ast.parse(src_tf)
    assert "--dataset" in src_tf

    g_pt = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="h", type="Dense", params={**default_params("Dense"), "l2": 0.01}),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params={**default_params("Trainer"), "framework": "pytorch", "exports": [{"format": "pt_state_dict", "quantization": "none", "options": {}}]}),
        ],
        [Edge(id="e1", source="d", target="h"), Edge(id="e2", source="h", target="o"), Edge(id="e3", source="o", target="t")],
    )
    val_pt = validate_graph(g_pt, meta)
    src_pt = generate_torch_train_py(g_pt, meta, val_pt)
    ast.parse(src_pt)
    assert "--dataset" in src_pt
    assert "float(total.detach().item())" in src_pt
    assert "float((lv + reg).item())" in src_pt


def test_write_job_dir_cleans_up_on_failure(tmp_path: Path, monkeypatch):
    import mfcore.jobspec as js

    meta = _tab_meta()
    g = _mk(
        [
            Node(id="d", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="o", type="Output", params=default_params("Output")),
            Node(id="t", type="Trainer", params=default_params("Trainer")),
        ],
        [Edge(id="e1", source="d", target="o"), Edge(id="e2", source="o", target="t")],
    )
    npz = tmp_path / "data.npz"
    npz.write_bytes(b"fake")
    job_dir = tmp_path / "new_job"

    def _boom(*args, **kwargs):
        raise RuntimeError("codegen boom")

    monkeypatch.setattr(js, "generate_keras_model_def", _boom)
    with pytest.raises(RuntimeError, match="codegen boom"):
        write_job_dir(job_dir, g, meta, npz)
    assert not job_dir.exists()


def test_suggest_apply_validates_and_rules_survive_bad_params(temp_env: Path):
    jm = JobManager(tf_python="/nonexistent", torch_python="/nonexistent")
    with TestClient(create_app(jm), base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = {
            "version": 1,
            "nodes": [
                {"id": "d", "type": "Dataset", "params": {"dataset_id": iris["id"]}},
                {"id": "dr", "type": "Dropout", "params": {"rate": "bad"}},
                {"id": "o", "type": "Output", "params": default_params("Output")},
                {"id": "t", "type": "Trainer", "params": {**default_params("Trainer"), "learning_rate": "bad", "batch_size": "bad"}},
            ],
            "edges": [
                {"id": "e1", "source": "d", "target": "dr"},
                {"id": "e2", "source": "dr", "target": "o"},
                {"id": "e3", "source": "o", "target": "t"},
            ],
        }
        # Must not 500
        s_resp = client.post("/api/suggest", json=g)
        assert s_resp.status_code == 200

        # Cannot remove Dataset node via /api/suggest/apply
        bad_fix = client.post("/api/suggest/apply", json={"graph": g, "fix": {"op": "remove_node", "node_id": "d"}})
        assert bad_fix.status_code == 400


def test_dataset_get_is_readonly_and_prepare_handles_inf_and_all_nan(temp_env: Path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.csv", "x1,x2,y\n1.0,2.0,0\ninf,3.0,1\n-inf,4.0,0\n2.0,5.0,1\n3.0,6.0,0\n")
        zf.writestr("b.csv", "nan_col,ok,y\n,1.0,0\n,2.0,1\n,3.0,0\n,4.0,1\n,5.0,0\n")

    info = load_upload_source("multi.zip", buf.getvalue())
    ds_id = info["id"]
    info_path = reg.dataset_dir(ds_id) / "info.json"
    before = info_path.read_text()

    jm = JobManager(tf_python="/nonexistent", torch_python="/nonexistent")
    with TestClient(create_app(jm), base_url="http://127.0.0.1:8000") as client:
        r = client.get(f"/api/datasets/{ds_id}?selected_csv=b.csv")
        assert r.status_code == 200
        assert r.json()["profile"]["selected_csv"] == "b.csv"
    assert info_path.read_text() == before

    # Prepare a.csv with ±inf -> succeeds cleanly
    prep_a = prepare_dataset(ds_id, {"selected_csv": "a.csv", "target": "y", "val_split": 0.2})
    assert prep_a["meta"]["input_shape"] == [2]

    # Prepare b.csv with all-NaN column -> keeps feature_names aligned
    prep_b = prepare_dataset(ds_id, {"selected_csv": "b.csv", "target": "y", "val_split": 0.2})
    assert len(prep_b["meta"]["feature_names"]) == prep_b["meta"]["input_shape"][0]

    # Explicit binary task on 3-class target fails clearly
    iris = load_builtin_source("iris")
    with pytest.raises(ValueError, match="binary"):
        prepare_dataset(iris["id"], {"target": "target", "task": "binary"})


def _make_export_test_runtime(tmp_path: Path) -> str:
    script = tmp_path / "exp_rt.py"
    code = '''#!/usr/bin/env python3
import json, sys
from pathlib import Path

args = sys.argv[1:]
if "-m" in args and "runtime.capabilities" in args:
    print(json.dumps({
        "available": True, "version": "FakeRT", "gpus": [],
        "formats": {"keras": ["none", "int8"], "tflite": ["none"]}, "error": None
    }))
    sys.exit(0)

if "-m" in args and "runtime.run_job" in args:
    job_dir = Path(args[args.index("runtime.run_job") + 1])
    if "--export-only" in args:
        print(json.dumps({"type": "error", "message": "Export boom", "traceback": "secret-tb"}), flush=True)
        sys.exit(1)
    (job_dir / "model.keras").write_bytes(b"OK")
    (job_dir / "eval.json").write_text(json.dumps({"metrics": {"accuracy": 0.9}, "confusion_matrix": None}))
    (job_dir / "history.json").write_text(json.dumps({"epochs": []}))
    (job_dir / "exports.json").write_text(json.dumps([
        {"format": "keras", "quantization": "none", "file": "model.keras", "size_bytes": 2,
         "baseline_size_bytes": 2, "metric_name": "accuracy", "metric_value": 0.9,
         "baseline_metric_value": 0.9, "warnings": [], "error": None},
        {"format": "tflite", "quantization": "none", "file": "model.tflite", "size_bytes": 0,
         "baseline_size_bytes": 2, "metric_name": "accuracy", "metric_value": None,
         "baseline_metric_value": 0.9, "warnings": [], "error": "failed"},
    ]))
    (job_dir / "model.tflite").write_bytes(b"PARTIAL")
    print(json.dumps({"type": "done", "summary": {}}), flush=True)
'''
    wrapper = tmp_path / "exp_rt.sh"
    script.write_text(code)
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    wrapper.chmod(0o755)
    return str(wrapper)


def test_job_rehydration_failed_export_preserves_done_and_ws_origin(temp_env: Path):
    fake_py = _make_export_test_runtime(temp_env)
    jm = JobManager(tf_python=fake_py, torch_python=fake_py)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = {
            "version": 1,
            "nodes": [
                {"id": "d", "type": "Dataset", "params": {"dataset_id": iris["id"]}},
                {"id": "o", "type": "Output", "params": default_params("Output")},
                {"id": "t", "type": "Trainer", "params": default_params("Trainer")},
            ],
            "edges": [{"id": "e1", "source": "d", "target": "o"}, {"id": "e2", "source": "o", "target": "t"}],
        }
        job_id = client.post("/api/jobs", json=g).json()["job_id"]
        for _ in range(50):
            if client.get(f"/api/jobs/{job_id}").json()["status"] == "done":
                break
            time.sleep(0.05)
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"

        # Failed export listed in exports.json must NOT be downloadable
        assert client.get(f"/api/jobs/{job_id}/files/model.tflite").status_code == 403

        # Failed --export-only must NOT overwrite parent job status from done -> error
        er = client.post(f"/api/jobs/{job_id}/export", json={"format": "keras", "quantization": "int8"})
        assert er.status_code == 200
        # Duplicate queued export rejected while in flight or wait briefly
        time.sleep(0.3)
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"

        # WS cross-origin rejected with 4403
        with pytest.raises(Exception) as exc_info:
            with client.websocket_connect(
                f"/ws/jobs/{job_id}",
                headers={"host": "127.0.0.1:8000", "origin": "https://evil.example"},
            ):
                pass
        assert getattr(exc_info.value, "code", None) == 4403

    # Restart simulation: new JobManager rehydrates job from disk
    jm2 = JobManager(tf_python=fake_py, torch_python=fake_py)
    with TestClient(create_app(jm2), base_url="http://127.0.0.1:8000") as client2:
        jobs = client2.get("/api/jobs").json()
        assert any(j["id"] == job_id and j["status"] == "done" for j in jobs)


def test_csrf_enforced_on_mutating_api_routes(temp_env: Path):
    jm = JobManager(tf_python="/nonexistent", torch_python="/nonexistent")
    with TestClient(create_app(jm), base_url="http://127.0.0.1:8000") as client:
        # Safe GET exempt
        assert client.get("/api/health").status_code == 200
        # Missing header rejected with 403 + security headers
        r1 = client.post("/api/datasets/upload", files={"file": ("a.csv", b"a,b\n1,2\n", "text/csv")})
        assert r1.status_code == 403
        assert r1.headers.get("x-content-type-options") == "nosniff"
        assert "no-store" in (r1.headers.get("cache-control") or "")
        # Wrong value rejected with 403
        r2 = client.post("/api/datasets/builtin", json={"name": "iris"}, headers={"X-ModelFlow-CSRF": "0"})
        assert r2.status_code == 403
        # Correct header succeeds
        r3 = client.post("/api/datasets/builtin", json={"name": "iris"}, headers={"X-ModelFlow-CSRF": "1"})
        assert r3.status_code == 200
        # DELETE also requires header
        ds_id = r3.json()["id"]
        assert client.delete(f"/api/datasets/{ds_id}").status_code == 403
        assert client.delete(f"/api/datasets/{ds_id}", headers={"X-ModelFlow-CSRF": "1"}).status_code == 200
