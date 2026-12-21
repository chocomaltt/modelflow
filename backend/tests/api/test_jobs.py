from __future__ import annotations

import json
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
from app.jobs.manager import JobManager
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
