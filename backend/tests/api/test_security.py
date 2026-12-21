from __future__ import annotations

import ast
import io
import json
import os
import stat
import sys
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.datasets.registry as reg
import app.datasets.safety as safety
import app.jobs.manager as jm_mod
from app.datasets.prepare import prepare_dataset
from app.datasets.safety import safe_extract_zip, stream_download, validate_http_url
from app.datasets.sources import (
    load_builtin_source,
    load_gdrive_source,
    load_hf_source,
    load_kaggle_source,
    load_upload_source,
    load_url_source,
)
from app.jobs.manager import JobManager, load_dataset_meta
from app.main import create_app
from mfcore.catalog import default_params
from mfcore.codegen.keras_gen import generate_keras_train_py
from mfcore.codegen.torch_gen import generate_torch_train_py
from mfcore.graph import validate_graph
from mfcore.schemas import DatasetMeta, Edge, Graph, Node


@pytest.fixture
def temp_env(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    jobs_dir = tmp_path / "jobs"
    monkeypatch.setattr(cfg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(reg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "JOBS_DIR", jobs_dir)
    return tmp_path


def _sample_graph(ds_id: str, framework: str = "tensorflow", trainer_overrides: dict | None = None) -> dict:
    tp = {**default_params("Trainer"), "framework": framework, **(trainer_overrides or {})}
    return {
        "version": 1,
        "nodes": [
            {"id": "d", "type": "Dataset", "position": {"x": 0, "y": 0}, "params": {"dataset_id": ds_id}},
            {"id": "h1", "type": "Dense", "position": {"x": 200, "y": 0}, "params": {**default_params("Dense"), "units": 8}},
            {"id": "out", "type": "Output", "position": {"x": 400, "y": 0}, "params": default_params("Output")},
            {"id": "tr", "type": "Trainer", "position": {"x": 600, "y": 0}, "params": tp},
        ],
        "edges": [
            {"id": "e1", "source": "d", "target": "h1"},
            {"id": "e2", "source": "h1", "target": "out"},
            {"id": "e3", "source": "out", "target": "tr"},
        ],
    }


def _make_env_dump_runtime(tmp_path: Path) -> str:
    script = tmp_path / "env_dump_rt.py"
    script.write_text(
        """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
if "-m" in args and "runtime.capabilities" in args:
    print(json.dumps({
        "available": True,
        "version": "SecRT 1.0",
        "gpus": [],
        "formats": {"keras": ["none"]},
        "error": None,
        "env_gemini": os.environ.get("GEMINI_API_KEY"),
        "env_secret": os.environ.get("MODELFLOW_TEST_SECRET"),
    }))
    sys.exit(0)

if "-m" in args and "runtime.run_job" in args:
    job_dir = Path(args[args.index("runtime.run_job") + 1])
    leaked = {
        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY"),
        "MODELFLOW_TEST_SECRET": os.environ.get("MODELFLOW_TEST_SECRET"),
    }
    (job_dir / "eval.json").write_text(json.dumps({"metrics": {"accuracy": 1.0}, "confusion_matrix": None}))
    (job_dir / "history.json").write_text(json.dumps({"epochs": []}))
    (job_dir / "exports.json").write_text(json.dumps([]))
    print(json.dumps({"type": "log", "message": json.dumps(leaked)}), flush=True)
    print(json.dumps({"type": "done", "summary": {"metrics": {"accuracy": 1.0}, "exports": []}}), flush=True)
"""
    )
    wrapper = tmp_path / "env_dump_rt.sh"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    wrapper.chmod(0o755)
    return str(wrapper)


# ---------------------------------------------------------------------------
# 1. SSRF Protection (validate_http_url + stream_download redirects)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/data.csv",
        "gopher://127.0.0.1:6379/_INFO",
        "http://127.0.0.1:8000/api/health",
        "http://localhost:8000/api/health",
        "http://[::1]:8000/api/health",
        "http://[::ffff:127.0.0.1]:8000/api/health",
        "http://0.0.0.0:8000/",
        "http://0x7f000001/",
        "http://2130706433/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/secret.csv",
        "http://172.16.0.1/secret.csv",
        "http://192.168.1.1/secret.csv",
    ],
)
def test_ssrf_blocks_non_global_and_bad_schemes(bad_url: str):
    with pytest.raises(ValueError):
        validate_http_url(bad_url)


def test_stream_download_blocks_redirect_to_loopback(tmp_path: Path):
    dest = tmp_path / "out.csv"

    class _FakeStreamResp:
        def __init__(self, status_code: int, headers: dict[str, str], body: bytes = b""):
            self.status_code = status_code
            self.headers = headers
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)

        def iter_bytes(self, chunk_size: int = 65536):
            if self._body:
                yield self._body

    calls: list[str] = []

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method: str, url: str, **kwargs):
            calls.append(url)
            if url.startswith("https://public.example/"):
                return _FakeStreamResp(302, {"location": "http://169.254.169.254/latest/meta-data/"})
            return _FakeStreamResp(200, {}, b"secret")

    # Stub DNS resolution only for public.example -> public IP
    fake_public_addr = [(2, 1, 6, "", ("93.184.216.34", 443))]
    with patch("socket.getaddrinfo", return_value=fake_public_addr), patch.object(
        httpx, "Client", _FakeClient
    ):
        with pytest.raises(ValueError):
            stream_download("https://public.example/start.csv", dest)

    assert not dest.exists()
    assert not any("169.254.169.254" in u for u in calls)


# ---------------------------------------------------------------------------
# 2. Hugging Face Arbitrary Local Path Read Prevention
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_repo",
    [
        "/tmp",
        "/etc",
        "./local_dir",
        "../parent_dir",
        "file:///etc/passwd",
        "https://huggingface.co/datasets/ylecun/mnist",
        "ylecun/../evil",
        "",
        "owner/repo/extra",
        "owner/repo?foo=bar",
    ],
)
def test_hf_rejects_local_paths_and_invalid_repo_ids(bad_repo: str):
    with pytest.raises(ValueError):
        load_hf_source(bad_repo)


# ---------------------------------------------------------------------------
# 3. Path Traversal Prevention (dataset_dir, load_dataset_meta, load_url_source)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_ds_id",
    [
        "",
        ".",
        "..",
        "../secret",
        "ds_../../../../etc",
        "ds_abc\\def",
        "ds_abc\x00def",
        "/etc",
    ],
)
def test_dataset_dir_and_load_dataset_meta_reject_traversal(temp_env: Path, bad_ds_id: str):
    with pytest.raises(ValueError):
        reg.dataset_dir(bad_ds_id)

    # load_dataset_meta must never return data from outside DATASETS_DIR
    outside = temp_env / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    (outside / "meta.json").write_text(
        DatasetMeta(kind="tabular", task="binary", input_shape=[2], num_classes=2).model_dump_json()
    )
    (outside / "prepared.npz").write_bytes(b"FAKE")
    meta, npz_p = load_dataset_meta("../outside")
    assert meta is None and npz_p is None


def test_load_url_source_name_cannot_escape_raw_dir(temp_env: Path):
    escape_target = temp_env / "pwned.csv"

    def _fake_download(url: str, dest_path: Path, **kwargs):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text("a,b\n1,2\n3,4\n")
        return dest_path

    with patch("app.datasets.sources.validate_http_url", side_effect=lambda u: u), patch(
        "app.datasets.sources.stream_download", side_effect=_fake_download
    ):
        for evil_name in ("../../../../pwned.csv", str(escape_target), "..\\..\\pwned.csv"):
            try:
                info = load_url_source("https://public.example/data.csv", name=evil_name)
                ds_root = reg.dataset_dir(info["id"]).resolve()
                assert ds_root.is_relative_to(reg.DATASETS_DIR.resolve())
            except ValueError:
                pass
            assert not escape_target.exists()


# ---------------------------------------------------------------------------
# 4. Kaggle Slug Injection & GDrive Host Allowlist
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_slug",
    [
        "../evil",
        "owner/../evil",
        "owner/data?x=1",
        "owner/data#frag",
        "owner/data%2f..%2fevil",
        "onlyone",
        "a/b/c",
        "",
    ],
)
def test_kaggle_rejects_malformed_slugs(temp_env: Path, bad_slug: str):
    with pytest.raises(ValueError):
        load_kaggle_source(bad_slug, username="user", key="secret")


@pytest.mark.parametrize(
    "bad_gdrive_url",
    [
        "http://127.0.0.1:8000/api/health",
        "http://169.254.169.254/latest/meta-data/",
        "https://evil.example/file/d/123/view",
        "file:///etc/passwd",
        "https://drive.google.com.evil.example/file/d/123/view",
    ],
)
def test_gdrive_rejects_non_google_drive_hosts(temp_env: Path, bad_gdrive_url: str):
    with pytest.raises(ValueError):
        load_gdrive_source(bad_gdrive_url)


# ---------------------------------------------------------------------------
# 5. Archive Hardening (Zip-Slip, Symlinks, Backslash, Zip-Bomb)
# ---------------------------------------------------------------------------

def test_safe_extract_zip_rejects_slip_backslash_symlink_and_bomb(tmp_path: Path):
    # Backslash traversal
    bs_zip = tmp_path / "backslash.zip"
    with zipfile.ZipFile(bs_zip, "w") as zf:
        zf.writestr("..\\..\\evil.csv", "a,b\n1,2\n")
    with pytest.raises(ValueError):
        safe_extract_zip(bs_zip, tmp_path / "ext_bs")

    # Symlink entry
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link.csv")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        safe_extract_zip(sym_zip, tmp_path / "ext_sym")

    # Zip bomb (> 50x compression ratio on file >= 1 MB)
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.csv", b"0" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="ratio|bomb|compression"):
        safe_extract_zip(bomb_zip, tmp_path / "ext_bomb")


# ---------------------------------------------------------------------------
# 6. Prepare Resource Caps (image_size, max_len, vocab_size)
# ---------------------------------------------------------------------------

def test_prepare_caps_reject_extreme_dimensions(temp_env: Path):
    from PIL import Image

    # Oversized image_size
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for cls in ("a", "b"):
            for i in range(3):
                im = Image.new("RGB", (8, 8), (10, 20, 30))
                ib = io.BytesIO()
                im.save(ib, format="PNG")
                zf.writestr(f"{cls}/{i}.png", ib.getvalue())
    img_ds = load_upload_source("tiny.zip", buf.getvalue())
    with pytest.raises(ValueError):
        prepare_dataset(img_ds["id"], {"image_size": [4096, 4096]})

    # Oversized text max_len / vocab_size
    rows = ["text,label"] + [
        f'"{"word " * 12}sample sentence number {i}",{"a" if i % 2 == 0 else "b"}' for i in range(8)
    ]
    txt_ds = load_upload_source("txt.csv", "\n".join(rows).encode("utf-8"))
    with pytest.raises(ValueError):
        prepare_dataset(txt_ds["id"], {"target": "label", "max_len": 100_000})
    with pytest.raises(ValueError):
        prepare_dataset(txt_ds["id"], {"target": "label", "vocab_size": 10_000_000})


# ---------------------------------------------------------------------------
# 7. TrustedHostMiddleware, Security Headers, and WebSocket Origin (CSWSH)
# ---------------------------------------------------------------------------

def test_trusted_host_security_headers_and_ws_origin(temp_env: Path):
    fake_py = _make_env_dump_runtime(temp_env)
    jm = JobManager(tf_python=fake_py, torch_python=fake_py)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Allowed local host succeeds + sets security headers
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("referrer-policy") == "no-referrer"
        assert "no-store" in (resp.headers.get("cache-control") or "")

        # DNS rebinding host rejected
        bad_host = client.get("/api/health", headers={"host": "evil.example"})
        assert bad_host.status_code == 400

        # Submit job for WS Origin test (CSRF required on mutating /api/* routes)
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])
        assert client.post("/api/jobs", json=g).status_code == 403
        assert (
            client.post(
                "/api/datasets/upload",
                files={"file": ("tiny.csv", b"a,b\n1,2\n", "text/csv")},
            ).status_code
            == 403
        )
        job_id = client.post(
            "/api/jobs",
            json=g,
            headers={"X-ModelFlow-CSRF": "1"},
        ).json()["job_id"]

        # Cross-origin WebSocket rejected by Origin check (with valid local Host)
        with pytest.raises(Exception) as ws_exc:
            with client.websocket_connect(
                f"/ws/jobs/{job_id}",
                headers={"host": "127.0.0.1:8000", "origin": "https://evil.example"},
            ):
                pass
        assert "4403" in str(ws_exc.value) or getattr(ws_exc.value, "code", None) == 4403


# ---------------------------------------------------------------------------
# 8. Subprocess Environment Secret Isolation
# ---------------------------------------------------------------------------

def test_worker_subprocess_does_not_inherit_secrets(temp_env: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")
    monkeypatch.setenv("MODELFLOW_TEST_SECRET", "super-secret-host-token")

    fake_py = _make_env_dump_runtime(temp_env)
    jm = JobManager(tf_python=fake_py, torch_python=fake_py)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        health = client.get("/api/health").json()
        tf_cap = health["capabilities"]["tensorflow"]
        assert tf_cap.get("env_gemini") is None
        assert tf_cap.get("env_secret") is None

        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])
        job_id = client.post(
            "/api/jobs",
            json=g,
            headers={"X-ModelFlow-CSRF": "1"},
        ).json()["job_id"]

        for _ in range(50):
            det = client.get(f"/api/jobs/{job_id}").json()
            if det["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert det["status"] == "done"

        events = []
        with client.websocket_connect(
            f"/ws/jobs/{job_id}",
            headers={"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"},
        ) as ws:
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "done" or (ev["type"] == "status" and ev.get("status") == "done"):
                    break
        logs = [json.loads(e["message"]) for e in events if e["type"] == "log" and e["message"].startswith("{")]
        assert logs
        assert logs[0]["GEMINI_API_KEY"] is None
        assert logs[0]["MODELFLOW_TEST_SECRET"] is None


# ---------------------------------------------------------------------------
# 9. Codegen Validity (`repr()` vs `json.dumps()`) & Non-Finite Validation
# ---------------------------------------------------------------------------

def test_codegen_emits_valid_python_for_bool_and_none_opt_params():
    meta = DatasetMeta(kind="tabular", task="binary", input_shape=[4], num_classes=2)
    g = Graph(
        nodes=[
            Node(id="ds", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="d1", type="Dense", params={"units": 4}),
            Node(id="out", type="Output", params={}),
            Node(
                id="tr",
                type="Trainer",
                params={"optimizer": "sgd", "optimizer_params": {"nesterov": True, "momentum": 0.9, "extra": None}},
            ),
        ],
        edges=[
            Edge(id="e1", source="ds", target="d1"),
            Edge(id="e2", source="d1", target="out"),
            Edge(id="e3", source="out", target="tr"),
        ],
    )
    val = validate_graph(g, meta)
    keras_code = generate_keras_train_py(g, meta, val)
    torch_code = generate_torch_train_py(g, meta, val)

    # Must parse cleanly as Python and never emit JSON lowercase literals
    ast.parse(keras_code)
    ast.parse(torch_code)
    for code in (keras_code, torch_code):
        assert ": true" not in code
        assert ": false" not in code
        assert ": null" not in code


@pytest.mark.parametrize("bad_lr", [float("nan"), float("inf"), float("-inf"), -0.1, 0.0])
def test_validate_graph_rejects_non_finite_and_invalid_learning_rate(bad_lr: float):
    meta = DatasetMeta(kind="tabular", task="binary", input_shape=[4], num_classes=2)
    g = Graph(
        nodes=[
            Node(id="ds", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="out", type="Output", params={}),
            Node(id="tr", type="Trainer", params={"learning_rate": bad_lr}),
        ],
        edges=[
            Edge(id="e1", source="ds", target="out"),
            Edge(id="e2", source="out", target="tr"),
        ],
    )
    val = validate_graph(g, meta)
    assert val.valid is False


def test_validate_graph_enforces_epochs_batch_and_node_limits():
    meta = DatasetMeta(kind="tabular", task="binary", input_shape=[4], num_classes=2)
    g_ep = Graph(
        nodes=[
            Node(id="ds", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="out", type="Output", params={}),
            Node(id="tr", type="Trainer", params={"epochs": 999999}),
        ],
        edges=[Edge(id="e1", source="ds", target="out"), Edge(id="e2", source="out", target="tr")],
    )
    assert validate_graph(g_ep, meta).valid is False

    g_bs = Graph(
        nodes=[
            Node(id="ds", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="out", type="Output", params={}),
            Node(id="tr", type="Trainer", params={"batch_size": 999999}),
        ],
        edges=[Edge(id="e1", source="ds", target="out"), Edge(id="e2", source="out", target="tr")],
    )
    assert validate_graph(g_bs, meta).valid is False

    # > 200 nodes limit
    nodes = [Node(id="ds", type="Dataset", params={"dataset_id": "ds_00000001"})]
    edges = []
    prev = "ds"
    for i in range(205):
        nid = f"h_{i}"
        nodes.append(Node(id=nid, type="Dense", params={"units": 4}))
        edges.append(Edge(id=f"e_{i}", source=prev, target=nid))
        prev = nid
    nodes.append(Node(id="out", type="Output", params={}))
    edges.append(Edge(id="e_out", source=prev, target="out"))
    nodes.append(Node(id="tr", type="Trainer", params={}))
    edges.append(Edge(id="e_tr", source="out", target="tr"))
    assert validate_graph(Graph(nodes=nodes, edges=edges), meta).valid is False
