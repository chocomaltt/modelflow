from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.datasets.registry as reg
import app.jobs.manager as jm_mod
from app.datasets.prepare import prepare_dataset
from app.datasets.sources import load_builtin_source
from app.jobs.manager import JobManager, build_worker_env
from app.main import create_app
from mfcore.catalog import default_params


def _make_fake_runtime_script(tmp_path: Path, mode: str = "normal") -> str:
    """Create a lightweight python shim executable that behaves like runtime.capabilities & runtime.run_job."""
    script = tmp_path / f"fake_py_{mode}.py"
    code = f'''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path

args = sys.argv[1:]
if "-m" in args and "runtime.capabilities" in args:
    print(json.dumps({{
        "available": True,
        "version": "FakeRT 1.0",
        "gpus": ["Fake GPU"],
        "formats": {{"keras": ["none", "int8"], "pt_state_dict": ["none"]}},
        "error": None
    }}))
    sys.exit(0)

if "-m" in args and "runtime.run_job" in args:
    job_dir = Path(args[args.index("runtime.run_job") + 1])
    mode = {mode!r}
    if mode == "error":
        print(json.dumps({{"type": "error", "message": "Boom", "traceback": "tb"}}), flush=True)
        sys.exit(1)
    if mode == "slow_stop":
        print(json.dumps({{"type": "status", "status": "running", "message": "Working"}}), flush=True)
        for i in range(50):
            if (job_dir / "STOP").exists():
                print(json.dumps({{"type": "log", "message": "Graceful stop seen"}}), flush=True)
                (job_dir / "eval.json").write_text(json.dumps({{"metrics": {{"accuracy": 0.5}}, "confusion_matrix": None}}))
                (job_dir / "exports.json").write_text(json.dumps([]))
                sys.exit(0)
            time.sleep(0.05)
        sys.exit(0)

    print("plain stdout line", flush=True)
    print(json.dumps({{"type": "status", "status": "running", "message": "Training"}}), flush=True)
    for ep in (1, 2):
        print(json.dumps({{"type": "epoch", "epoch": ep, "logs": {{"loss": 1.0 / ep, "val_loss": 1.1 / ep, "accuracy": 0.8, "val_accuracy": 0.8}}}}), flush=True)
    (job_dir / "model.keras").write_bytes(b"FAKEKERAS")
    (job_dir / "eval.json").write_text(json.dumps({{"metrics": {{"accuracy": 0.8}}, "confusion_matrix": None}}))
    (job_dir / "history.json").write_text(json.dumps({{"epochs": []}}))
    exp = [{{"format": "keras", "quantization": "none", "file": "model.keras", "size_bytes": 9, "baseline_size_bytes": 9, "metric_name": "accuracy", "metric_value": 0.8, "baseline_metric_value": 0.8, "warnings": [], "error": None}}]
    (job_dir / "exports.json").write_text(json.dumps(exp))
    print(json.dumps({{"type": "done", "summary": {{"metrics": {{"accuracy": 0.8}}, "exports": exp}}}}), flush=True)
'''
    wrapper = tmp_path / f"fake_py_{mode}.sh"
    script.write_text(code)
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    wrapper.chmod(0o755)
    return str(wrapper)


@pytest.fixture
def temp_env(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    jobs_dir = tmp_path / "jobs"
    monkeypatch.setattr(cfg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(reg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "JOBS_DIR", jobs_dir)
    return tmp_path


def _sample_graph(ds_id: str) -> dict:
    return {
        "version": 1,
        "nodes": [
            {"id": "d", "type": "Dataset", "position": {"x": 0, "y": 0}, "params": {"dataset_id": ds_id}},
            {"id": "h1", "type": "Dense", "position": {"x": 200, "y": 0}, "params": {**default_params("Dense"), "units": 16}},
            {"id": "out", "type": "Output", "position": {"x": 400, "y": 0}, "params": default_params("Output")},
            {"id": "tr", "type": "Trainer", "position": {"x": 600, "y": 0}, "params": default_params("Trainer")},
        ],
        "edges": [
            {"id": "e1", "source": "d", "target": "h1"},
            {"id": "e2", "source": "h1", "target": "out"},
            {"id": "e3", "source": "out", "target": "tr"},
        ],
    }


def test_job_lifecycle_replay_and_file_security(temp_env: Path):
    fake_py = _make_fake_runtime_script(temp_env, "normal")
    jm = JobManager(tf_python=fake_py, torch_python=fake_py)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        h = client.get("/api/health").json()
        assert h["status"] == "ok"
        assert h["capabilities"]["tensorflow"]["available"]

        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])

        val = client.post("/api/graph/validate", json=g).json()
        assert val["valid"] is True

        res = client.post("/api/jobs", json=g)
        assert res.status_code == 200
        job_id = res.json()["job_id"]

        # Wait for fake worker to finish
        for _ in range(50):
            det = client.get(f"/api/jobs/{job_id}").json()
            if det["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert det["status"] == "done"

        # Late WS client receives full replay including epochs and done
        received = []
        with client.websocket_connect(f"/ws/jobs/{job_id}", headers={"host": "127.0.0.1:8000"}) as ws:
            while True:
                ev = ws.receive_json()
                received.append(ev)
                if ev["type"] == "done" or (ev["type"] == "status" and ev.get("status") == "done"):
                    break
        assert any(e["type"] == "epoch" for e in received)
        assert any(e["type"] == "log" and e["message"] == "plain stdout line" for e in received)

        # Allowed download works, traversal/unlisted fails
        dl = client.get(f"/api/jobs/{job_id}/files/model.keras")
        assert dl.status_code == 200
        assert dl.content == b"FAKEKERAS"
        assert client.get(f"/api/jobs/{job_id}/files/job.json").status_code == 403


def test_job_stop_and_error_handling(temp_env: Path):
    slow_py = _make_fake_runtime_script(temp_env, "slow_stop")
    err_py = _make_fake_runtime_script(temp_env, "error")

    jm_slow = JobManager(tf_python=slow_py, torch_python=slow_py)
    with TestClient(create_app(jm_slow), base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])
        jid = client.post("/api/jobs", json=g).json()["job_id"]
        time.sleep(0.15)
        stop_res = client.post(f"/api/jobs/{jid}/stop")
        assert stop_res.status_code == 200
        for _ in range(50):
            det = client.get(f"/api/jobs/{jid}").json()
            if det["status"] == "stopped":
                break
            time.sleep(0.05)
        assert det["status"] == "stopped"

    jm_err = JobManager(tf_python=err_py, torch_python=err_py)
    with TestClient(create_app(jm_err), base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        jid = client.post("/api/jobs", json=_sample_graph(iris["id"])).json()["job_id"]
        for _ in range(50):
            det = client.get(f"/api/jobs/{jid}").json()
            if det["status"] == "error":
                break
            time.sleep(0.05)
        assert det["status"] == "error"
        assert det["error"] == "Boom"


def _make_slice1a_runtime_script(tmp_path: Path, mode: str) -> str:
    """Create a fake runtime shim for testing export timeouts, export /stop, and done ordering."""
    script = tmp_path / f"slice1a_{mode}.py"
    code = f'''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path

args = sys.argv[1:]
if "-m" in args and "runtime.capabilities" in args:
    print(json.dumps({{
        "available": True,
        "version": "FakeRT 1.0",
        "gpus": ["Fake GPU"],
        "formats": {{"keras": ["none", "int8"], "tflite": ["none"]}},
        "error": None,
    }}))
    sys.exit(0)

if "-m" in args and "runtime.run_job" in args:
    job_dir = Path(args[args.index("runtime.run_job") + 1])
    mode = {mode!r}
    is_export = "--export-only" in args

    if is_export:
        if mode in ("hang_export", "stop_export"):
            print(json.dumps({{"type": "log", "message": "export started"}}), flush=True)
            time.sleep(60)
            sys.exit(0)
        sys.exit(0)

    if mode == "hang_train":
        print(json.dumps({{"type": "status", "status": "running", "message": "Hanging train"}}), flush=True)
        time.sleep(60)
        sys.exit(0)

    print(json.dumps({{"type": "status", "status": "running", "message": "Training"}}), flush=True)
    (job_dir / "model.keras").write_bytes(b"FAKEKERAS")
    (job_dir / "eval.json").write_text(json.dumps({{"metrics": {{"accuracy": 0.9}}, "confusion_matrix": None}}))
    (job_dir / "history.json").write_text(json.dumps({{"epochs": [{{"epoch": 1, "logs": {{"loss": 0.2}}}}]}}))
    exp = [{{"format": "keras", "quantization": "none", "file": "model.keras", "size_bytes": 9, "baseline_size_bytes": 9, "metric_name": "accuracy", "metric_value": 0.9, "baseline_metric_value": 0.9, "warnings": [], "error": None}}]
    (job_dir / "exports.json").write_text(json.dumps(exp))
    print(json.dumps({{"type": "done", "summary": {{"metrics": {{"accuracy": 0.9}}, "exports": exp}}}}), flush=True)
    if mode == "slow_teardown_after_done":
        time.sleep(1.5)
'''
    wrapper = tmp_path / f"slice1a_{mode}.sh"
    script.write_text(code)
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    wrapper.chmod(0o755)
    return str(wrapper)


def test_get_job_sanitizes_legacy_nan_inf_json(temp_env: Path):
    fake_py = _make_fake_runtime_script(temp_env, "normal")
    jm = JobManager(tf_python=fake_py, torch_python=fake_py)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        jid = client.post("/api/jobs", json=_sample_graph(iris["id"])).json()["job_id"]
        for _ in range(50):
            if client.get(f"/api/jobs/{jid}").json()["status"] == "done":
                break
            time.sleep(0.05)

        # Simulate legacy/corrupt files containing literal NaN / Infinity / -Infinity
        job_dir = jm.jobs[jid].job_dir
        (job_dir / "history.json").write_text(
            '{"epochs": [{"epoch": 1, "logs": {"loss": NaN, "val_loss": Infinity, "mae": -Infinity, "acc": 0.75}}]}',
            encoding="utf-8",
        )
        (job_dir / "eval.json").write_text(
            '{"metrics": {"mae": NaN, "mse": Infinity, "accuracy": 0.75}, "confusion_matrix": null}',
            encoding="utf-8",
        )
        (job_dir / "exports.json").write_text(
            '[{"format": "keras", "quantization": "none", "file": "model.keras", "size_bytes": 9, '
            '"baseline_size_bytes": 9, "metric_name": "mae", "metric_value": NaN, '
            '"baseline_metric_value": Infinity, "warnings": [], "error": null}]',
            encoding="utf-8",
        )

        resp = client.get(f"/api/jobs/{jid}")
        assert resp.status_code == 200
        assert "NaN" not in resp.text and "Infinity" not in resp.text
        body = json.loads(resp.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert body["history"]["epochs"][0]["logs"] == {
            "loss": None,
            "val_loss": None,
            "mae": None,
            "acc": 0.75,
        }
        assert body["eval"]["metrics"] == {"mae": None, "mse": None, "accuracy": 0.75}
        assert body["exports"][0]["metric_value"] is None
        assert body["exports"][0]["baseline_metric_value"] is None


def test_export_timeout_releases_worker_queue(temp_env: Path):
    hang_py = _make_slice1a_runtime_script(temp_env, "hang_export")
    jm = JobManager(tf_python=hang_py, torch_python=hang_py, export_timeout_sec=0.4)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])

        jid1 = client.post("/api/jobs", json=g).json()["job_id"]
        for _ in range(50):
            if client.get(f"/api/jobs/{jid1}").json()["status"] == "done":
                break
            time.sleep(0.05)
        assert client.get(f"/api/jobs/{jid1}").json()["status"] == "done"

        # Enqueue hanging --export-only and immediately enqueue Job 2 behind it
        er = client.post(f"/api/jobs/{jid1}/export", json={"format": "keras", "quantization": "int8"})
        assert er.status_code == 200
        jid2 = client.post("/api/jobs", json=g).json()["job_id"]

        # Job 2 must complete once Job 1's hung export times out and releases the worker queue
        for _ in range(80):
            if client.get(f"/api/jobs/{jid2}").json()["status"] == "done":
                break
            time.sleep(0.05)
        assert client.get(f"/api/jobs/{jid2}").json()["status"] == "done"
        assert client.get(f"/api/jobs/{jid1}").json()["status"] == "done"
        rec1 = jm.jobs[jid1]
        assert rec1.export_in_progress is False
        assert rec1.pending_exports == set()
        assert any(
            e.get("type") == "export" and "timed out" in str((e.get("result") or {}).get("error", "")).lower()
            for e in rec1.events
        )
        assert any(
            e.get("type") == "error" and e.get("scope") == "export" and "timed out" in str(e.get("message", "")).lower()
            for e in rec1.events
        )


def test_train_timeout_marks_error_and_releases_worker_queue(temp_env: Path):
    hang_train_py = _make_slice1a_runtime_script(temp_env, "hang_train")
    normal_py = _make_slice1a_runtime_script(temp_env, "normal")
    # Use hang_train for tensorflow and normal for pytorch so Job 2 can succeed right after Job 1 times out
    jm = JobManager(tf_python=hang_train_py, torch_python=normal_py, train_timeout_sec=0.4)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g_tf = _sample_graph(iris["id"])
        g_pt = _sample_graph(iris["id"])
        for n in g_pt["nodes"]:
            if n["type"] == "Trainer":
                n["params"]["framework"] = "pytorch"
                n["params"]["exports"] = []

        jid1 = client.post("/api/jobs", json=g_tf).json()["job_id"]
        jid2 = client.post("/api/jobs", json=g_pt).json()["job_id"]

        for _ in range(80):
            d1 = client.get(f"/api/jobs/{jid1}").json()
            d2 = client.get(f"/api/jobs/{jid2}").json()
            if d1["status"] == "error" and d2["status"] == "done":
                break
            time.sleep(0.05)

        assert d1["status"] == "error"
        assert "timed out" in (d1["error"] or "").lower()
        assert d2["status"] == "done"


def test_stop_cancels_active_export_and_does_not_mutate_idle_finished_job(temp_env: Path):
    stop_py = _make_slice1a_runtime_script(temp_env, "stop_export")
    jm = JobManager(tf_python=stop_py, torch_python=stop_py, export_timeout_sec=30.0)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])

        jid1 = client.post("/api/jobs", json=g).json()["job_id"]
        for _ in range(50):
            if client.get(f"/api/jobs/{jid1}").json()["status"] == "done":
                break
            time.sleep(0.05)
        assert client.get(f"/api/jobs/{jid1}").json()["status"] == "done"

        # Calling /stop on an idle finished job must NOT mutate stop_requested
        idle_stop = client.post(f"/api/jobs/{jid1}/stop")
        assert idle_stop.status_code == 200
        assert idle_stop.json()["status"] == "done"
        assert jm.jobs[jid1].stop_requested is False

        # Start a hung --export-only and cancel it via /stop
        er = client.post(f"/api/jobs/{jid1}/export", json={"format": "keras", "quantization": "int8"})
        assert er.status_code == 200
        for _ in range(60):
            if jm.jobs[jid1].export_in_progress and jm.jobs[jid1].process is not None:
                break
            time.sleep(0.05)
        assert jm.jobs[jid1].export_in_progress is True

        t0 = time.monotonic()
        cancel_res = client.post(f"/api/jobs/{jid1}/stop")
        assert cancel_res.status_code == 200

        for _ in range(80):
            if not jm.jobs[jid1].export_in_progress:
                break
            time.sleep(0.05)
        assert jm.jobs[jid1].export_in_progress is False
        assert time.monotonic() - t0 < 5.0
        assert jm.jobs[jid1].stop_requested is False
        assert jm.jobs[jid1].pending_exports == set()
        assert client.get(f"/api/jobs/{jid1}").json()["status"] == "done"
        assert any(
            e.get("type") == "export" and "cancelled" in str((e.get("result") or {}).get("error", "")).lower()
            for e in jm.jobs[jid1].events
        )

        # Queue remains unblocked for subsequent jobs
        jid2 = client.post("/api/jobs", json=g).json()["job_id"]
        for _ in range(50):
            if client.get(f"/api/jobs/{jid2}").json()["status"] == "done":
                break
            time.sleep(0.05)
        assert client.get(f"/api/jobs/{jid2}").json()["status"] == "done"


def test_ws_done_event_sets_status_done_before_broadcast(temp_env: Path):
    slow_done_py = _make_slice1a_runtime_script(temp_env, "slow_teardown_after_done")
    jm = JobManager(tf_python=slow_done_py, torch_python=slow_done_py)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])

        jid = client.post("/api/jobs", json=g).json()["job_id"]

        with client.websocket_connect(f"/ws/jobs/{jid}", headers={"host": "127.0.0.1:8000"}) as ws:
            saw_done = False
            while True:
                ev = ws.receive_json()
                if ev.get("type") == "done":
                    saw_done = True
                    # Immediately query GET /api/jobs/{jid} while subprocess is still tearing down
                    det = client.get(f"/api/jobs/{jid}").json()
                    assert det["status"] == "done", f"Expected status='done' on WS done event, got {det['status']!r}"
                    persisted = json.loads((jm.jobs[jid].job_dir / "status.json").read_text(encoding="utf-8"))
                    assert persisted["status"] == "done"
                    break
            assert saw_done


def _make_fake_venv_with_nvidia(base_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Create a synthetic Linux venv layout with nvidia/*/lib dirs and a symlinked bin/python."""
    venv = base_dir / "tf_venv"
    (venv / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py_bin = bin_dir / "python"
    py_bin.symlink_to(sys.executable)

    nvidia_root = venv / "lib" / "python3.13" / "site-packages" / "nvidia"
    cublas_lib = nvidia_root / "cublas" / "lib"
    cudnn_lib = nvidia_root / "cudnn" / "lib"
    cublas_lib.mkdir(parents=True, exist_ok=True)
    cudnn_lib.mkdir(parents=True, exist_ok=True)

    # Mirror real venv lib64 -> lib symlink to verify resolved deduplication
    (venv / "lib64").symlink_to("lib")
    return venv, py_bin, cublas_lib.resolve(), cudnn_lib.resolve()


def test_build_worker_env_discovers_and_prepends_venv_nvidia_libs(tmp_path: Path, monkeypatch):
    venv, py_bin, cublas_lib, cudnn_lib = _make_fake_venv_with_nvidia(tmp_path)
    nvidia_root = venv / "lib" / "python3.13" / "site-packages" / "nvidia"

    # Non-directory entry and symlink escaping outside venv must be ignored
    not_a_dir_pkg = nvidia_root / "notadir"
    not_a_dir_pkg.mkdir(parents=True)
    (not_a_dir_pkg / "lib").write_text("not a dir", encoding="utf-8")

    outside_dir = tmp_path / "outside_libs"
    outside_dir.mkdir()
    escape_pkg = nvidia_root / "escape"
    escape_pkg.mkdir(parents=True)
    (escape_pkg / "lib").symlink_to(outside_dir)

    # 1. LD_LIBRARY_PATH unset: venv nvidia/*/lib dirs are discovered in deterministic order
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    env = build_worker_env(python_bin=str(py_bin))
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(cublas_lib), str(cudnn_lib)]
    assert str(outside_dir.resolve()) not in env["LD_LIBRARY_PATH"]
    assert "notadir" not in env["LD_LIBRARY_PATH"]

    # 2. Existing LD_LIBRARY_PATH preserved afterward, deduplicated (exact + lib64 alias + empty segments)
    lib64_cublas = venv / "lib64" / "python3.13" / "site-packages" / "nvidia" / "cublas" / "lib"
    monkeypatch.setenv(
        "LD_LIBRARY_PATH",
        os.pathsep.join(
            [
                "",
                "/usr/local/cuda/lib64",
                str(cudnn_lib),
                str(lib64_cublas),
                "/opt/custom/lib",
                "/opt/custom/lib",
                "",
            ]
        ),
    )
    env_merged = build_worker_env(python_bin=py_bin)
    assert env_merged["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(cublas_lib),
        str(cudnn_lib),
        "/usr/local/cuda/lib64",
        "/opt/custom/lib",
    ]


def test_build_worker_env_noop_without_nvidia_dirs_or_non_linux(tmp_path: Path, monkeypatch):
    # Backwards compatibility: no python_bin argument
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    env_no_py = build_worker_env()
    assert "LD_LIBRARY_PATH" not in env_no_py
    assert env_no_py["PYTHONUNBUFFERED"] == "1"

    env_extra = build_worker_env({"CUSTOM_FLAG": "yes"})
    assert env_extra["CUSTOM_FLAG"] == "yes"
    assert "LD_LIBRARY_PATH" not in env_extra

    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/existing/lib")
    assert build_worker_env()["LD_LIBRARY_PATH"] == "/opt/existing/lib"

    # CPU-only venv without nvidia/ directory -> clean no-op
    cpu_venv = tmp_path / "cpu_venv"
    (cpu_venv / "bin").mkdir(parents=True)
    cpu_py = cpu_venv / "bin" / "python"
    cpu_py.symlink_to(sys.executable)
    (cpu_venv / "lib" / "python3.13" / "site-packages").mkdir(parents=True)

    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert "LD_LIBRARY_PATH" not in build_worker_env(python_bin=str(cpu_py))

    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/existing/lib")
    assert build_worker_env(python_bin=str(cpu_py))["LD_LIBRARY_PATH"] == "/opt/existing/lib"

    # Non-bin script path or nonexistent path -> clean no-op
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert "LD_LIBRARY_PATH" not in build_worker_env(python_bin=str(tmp_path / "custom_wrapper.sh"))
    assert "LD_LIBRARY_PATH" not in build_worker_env(python_bin=str(tmp_path / "missing" / "bin" / "python"))

    # Non-Linux platform -> clean no-op even if nvidia/*/lib directories exist
    _, gpu_py, _, _ = _make_fake_venv_with_nvidia(tmp_path)
    monkeypatch.setattr(jm_mod.sys, "platform", "darwin")
    assert "LD_LIBRARY_PATH" not in build_worker_env(python_bin=str(gpu_py))


def test_build_worker_env_preserves_secret_stripping_with_python_bin(tmp_path: Path, monkeypatch):
    _, py_bin, cublas_lib, cudnn_lib = _make_fake_venv_with_nvidia(tmp_path)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-openai-key")
    monkeypatch.setenv("HF_TOKEN", "secret-hf-token")
    monkeypatch.setenv("KAGGLE_KEY", "secret-kaggle-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-aws-key")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "2")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")

    env = build_worker_env(python_bin=str(py_bin))
    for secret_key in (
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "KAGGLE_KEY",
        "AWS_SECRET_ACCESS_KEY",
    ):
        assert secret_key not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["TF_CPP_MIN_LOG_LEVEL"] == "2"
    assert env["NVIDIA_VISIBLE_DEVICES"] == "all"
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(cublas_lib), str(cudnn_lib)]


def test_job_manager_propagates_venv_ld_library_path_to_probe_and_workers(temp_env: Path, monkeypatch):
    venv = temp_env / "fake_rt_venv"
    (venv / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    nvidia_root = venv / "lib" / "python3.13" / "site-packages" / "nvidia"
    cublas_lib = (nvidia_root / "cublas" / "lib")
    cudnn_lib = (nvidia_root / "cudnn" / "lib")
    cublas_lib.mkdir(parents=True, exist_ok=True)
    cudnn_lib.mkdir(parents=True, exist_ok=True)

    capture_file = temp_env / "captured_ld.jsonl"
    script = temp_env / "record_env_runtime.py"
    script.write_text(
        f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

capture = Path({str(capture_file)!r})
args = sys.argv[1:]
ld = os.environ.get("LD_LIBRARY_PATH", "")

if "-m" in args and "runtime.capabilities" in args:
    with capture.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"kind": "probe", "ld": ld}}) + "\\n")
    print(json.dumps({{
        "available": True,
        "version": "FakeRT 1.0",
        "gpus": ["Fake RTX"],
        "formats": {{"keras": ["none", "int8"]}},
        "error": None,
    }}))
    sys.exit(0)

if "-m" in args and "runtime.run_job" in args:
    job_dir = Path(args[args.index("runtime.run_job") + 1])
    is_export = "--export-only" in args
    with capture.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"kind": "export" if is_export else "train", "ld": ld}}) + "\\n")
    if is_export:
        exp_item = {{
            "format": "keras",
            "quantization": "int8",
            "file": "model.keras",
            "size_bytes": 9,
            "baseline_size_bytes": 9,
            "metric_name": "accuracy",
            "metric_value": 0.9,
            "baseline_metric_value": 0.9,
            "warnings": [],
            "error": None,
        }}
        print(json.dumps({{"type": "export", "result": exp_item}}), flush=True)
        sys.exit(0)
    print(json.dumps({{"type": "status", "status": "running", "message": "Training"}}), flush=True)
    (job_dir / "model.keras").write_bytes(b"FAKEKERAS")
    (job_dir / "eval.json").write_text(json.dumps({{"metrics": {{"accuracy": 0.9}}, "confusion_matrix": None}}))
    (job_dir / "history.json").write_text(json.dumps({{"epochs": []}}))
    exp = [{{"format": "keras", "quantization": "none", "file": "model.keras", "size_bytes": 9, "baseline_size_bytes": 9, "metric_name": "accuracy", "metric_value": 0.9, "baseline_metric_value": 0.9, "warnings": [], "error": None}}]
    (job_dir / "exports.json").write_text(json.dumps(exp))
    print(json.dumps({{"type": "done", "summary": {{"metrics": {{"accuracy": 0.9}}, "exports": exp}}}}), flush=True)
""",
        encoding="utf-8",
    )

    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py_wrapper = bin_dir / "python"
    py_wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n", encoding="utf-8")
    py_wrapper.chmod(0o755)

    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    jm = JobManager(tf_python=str(py_wrapper), torch_python=str(py_wrapper))
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        assert client.get("/api/health").status_code == 200
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        jid = client.post("/api/jobs", json=_sample_graph(iris["id"])).json()["job_id"]
        for _ in range(50):
            if client.get(f"/api/jobs/{jid}").json()["status"] == "done":
                break
            time.sleep(0.05)
        assert client.get(f"/api/jobs/{jid}").json()["status"] == "done"

        er = client.post(f"/api/jobs/{jid}/export", json={"format": "keras", "quantization": "int8"})
        assert er.status_code == 200
        for _ in range(50):
            if not jm.jobs[jid].pending_exports:
                break
            time.sleep(0.05)
        assert jm.jobs[jid].pending_exports == set()

    records = [json.loads(ln) for ln in capture_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected = [str(cublas_lib.resolve()), str(cudnn_lib.resolve())]
    by_kind = {r["kind"]: r["ld"].split(os.pathsep) for r in records}
    assert set(by_kind.keys()) >= {"probe", "train", "export"}
    assert by_kind["probe"] == expected
    assert by_kind["train"] == expected
    assert by_kind["export"] == expected
