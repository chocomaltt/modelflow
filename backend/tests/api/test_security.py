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


# ---------------------------------------------------------------------------
# 10. Slice 1B: Hugging Face Packaged Builders, Local Paths & Pre-Download Size
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "builder_name",
    ["text", "csv", "json", "imagefolder", "parquet", "xml", "audiofolder", "TEXT", "CSV"],
)
def test_hf_rejects_packaged_builder_names(builder_name: str):
    with pytest.raises(ValueError, match="Packaged|owner/repo|Invalid"):
        safety.validate_hf_repo_id(builder_name)
    with pytest.raises(ValueError):
        load_hf_source(builder_name)


def test_hf_rejects_local_relative_paths(tmp_path: Path, monkeypatch):
    # Repo/backend relative paths like 'app' and 'data/jobs' must be rejected
    for rel in ("app", "data/jobs", "app/datasets"):
        with pytest.raises(ValueError, match="Local path|owner/repo|Invalid"):
            safety.validate_hf_repo_id(rel)

    # Even a valid owner/repo-shaped directory existing in CWD must be rejected
    local_repo = tmp_path / "owner" / "repo"
    local_repo.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Local path"):
        safety.validate_hf_repo_id("owner/repo")


def test_hf_pre_download_size_check_and_cache_cleanup(temp_env: Path, monkeypatch):
    import datasets as hf_datasets
    import huggingface_hub
    import app.datasets.sources as sources_mod

    class _FakeSibling:
        def __init__(self, size: int | None = None, lfs: dict | None = None):
            self.size = size
            self.lfs = lfs

    class _FakeDatasetInfo:
        def __init__(self, siblings):
            self.siblings = siblings
            self.used_storage = None

    load_called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal load_called
        load_called = True
        raise AssertionError("load_dataset should not be called for oversized repos")

    # 1. Oversized Hub repo rejected BEFORE load_dataset is called
    class _OversizedApi:
        def dataset_info(self, repo_id: str, *, files_metadata: bool = False, timeout=None, **kwargs):
            assert repo_id == "acme/giant-dataset"
            assert files_metadata is True
            assert timeout is not None and timeout > 0
            return _FakeDatasetInfo([_FakeSibling(size=600 * 1024 * 1024)])

    monkeypatch.setattr(sources_mod, "MAX_DOWNLOAD_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(huggingface_hub, "HfApi", _OversizedApi)
    monkeypatch.setattr(hf_datasets, "load_dataset", _fail_if_called)

    with pytest.raises(ValueError, match="size limit"):
        load_hf_source("acme/giant-dataset")
    assert load_called is False

    # 2. Failed load_dataset cleans up isolated temporary cache and dataset dir
    seen_cache_dirs: list[Path] = []

    class _SmallApi:
        def dataset_info(self, repo_id: str, *, files_metadata: bool = False, timeout=None, **kwargs):
            return _FakeDatasetInfo([_FakeSibling(size=1024)])

    def _boom_load_dataset(repo_id: str, **kwargs):
        cdir = Path(kwargs["cache_dir"])
        seen_cache_dirs.append(cdir)
        (cdir / "partial.bin").write_bytes(b"temp")
        raise RuntimeError("simulated network failure")

    monkeypatch.setattr(huggingface_hub, "HfApi", _SmallApi)
    monkeypatch.setattr(hf_datasets, "load_dataset", _boom_load_dataset)

    with pytest.raises(RuntimeError, match="simulated network failure"):
        load_hf_source("acme/small-dataset")
    assert len(seen_cache_dirs) == 1
    assert not seen_cache_dirs[0].exists()
    assert not seen_cache_dirs[0].parent.exists()


# ---------------------------------------------------------------------------
# 11. Slice 1B: SSRF IPv6/NAT64/Multicast, Userinfo, trust_env, Redirects, IP Pinning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_url",
    [
        "http://[64:ff9b::127.0.0.1]/secret.csv",
        "http://[64:ff9b:1::127.0.0.1]/secret.csv",
        "http://[::ffff:0:127.0.0.1]/secret.csv",
        "http://[2002:7f00:1::1]/secret.csv",
        "http://[2001:0000:4136:e378:8000:63bf:3fff:fdd2]/secret.csv",
        "http://224.0.0.1/multicast.csv",
        "http://[ff0e::1]/multicast.csv",
        "http://user:pass@93.184.216.34/data.csv",
        "https://token@93.184.216.34/data.csv",
        "https://@93.184.216.34/data.csv",
    ],
)
def test_ssrf_blocks_nat64_translated_multicast_teredo_6to4_and_userinfo(bad_url: str):
    with pytest.raises(ValueError):
        validate_http_url(bad_url)


def test_stream_download_sets_trust_env_false_and_strips_auth_on_downgrade_or_port_change(tmp_path: Path):
    client_kwargs_seen: list[dict] = []
    requests_seen: list[tuple[str, object, dict]] = []

    class _FakeResp:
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

    def _run_scenario(redirect_target: str):
        client_kwargs_seen.clear()
        requests_seen.clear()
        dest = tmp_path / f"out_{len(redirect_target)}.csv"

        class _RecordingClient:
            def __init__(self, *args, **kwargs):
                client_kwargs_seen.append(dict(kwargs))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def stream(self, method: str, url: str, auth=None, headers=None, **kwargs):
                requests_seen.append((url, auth, dict(headers or {})))
                if len(requests_seen) == 1:
                    return _FakeResp(302, {"location": redirect_target})
                return _FakeResp(200, {"content-length": "6"}, b"a,b\n1\n")

        fake_public_addr = [(2, 1, 6, "", ("93.184.216.34", 443))]
        with patch("socket.getaddrinfo", return_value=fake_public_addr), patch.object(
            httpx, "Client", _RecordingClient
        ):
            stream_download(
                "https://public.example/start.csv",
                dest,
                auth=("alice", "secret"),
                headers={
                    "Authorization": "Bearer topsecret",
                    "Proxy-Authorization": "Basic proxysecret",
                    "Cookie": "session=xyz",
                    "X-Safe": "keep-me",
                },
            )
        return client_kwargs_seen[0], requests_seen

    # 1. Same-host HTTPS -> HTTP downgrade must strip auth + sensitive headers
    ck, reqs = _run_scenario("http://public.example/downgraded.csv")
    assert ck.get("trust_env") is False
    assert len(reqs) == 2
    assert reqs[0][1] == ("alice", "secret")
    assert reqs[1][1] is None
    hop2_hdrs_lower = {k.lower() for k in reqs[1][2]}
    assert "authorization" not in hop2_hdrs_lower
    assert "proxy-authorization" not in hop2_hdrs_lower
    assert "cookie" not in hop2_hdrs_lower
    assert reqs[1][2].get("X-Safe") == "keep-me"

    # 2. Same-host port change (443 -> 8443) must strip auth + sensitive headers
    ck2, reqs2 = _run_scenario("https://public.example:8443/otherport.csv")
    assert ck2.get("trust_env") is False
    assert reqs2[1][1] is None
    hop2_hdrs_lower2 = {k.lower() for k in reqs2[1][2]}
    assert "authorization" not in hop2_hdrs_lower2
    assert "proxy-authorization" not in hop2_hdrs_lower2
    assert "cookie" not in hop2_hdrs_lower2
    assert reqs2[1][2].get("X-Safe") == "keep-me"


def test_stream_download_pins_resolved_ip_preserving_host_and_sni(tmp_path: Path):
    """Simulate DNS rebinding: getaddrinfo returns public IP first, loopback second.
    Pinned backend must resolve only once, connect strictly to the public IP,
    and preserve both TLS SNI server_hostname and HTTP Host header."""
    import httpcore

    dns_calls: list[str] = []
    connected_targets: list[tuple[str, int]] = []
    tls_hostnames: list[str | None] = []
    raw_requests: list[bytes] = []

    def _rebinding_getaddrinfo(host, port, *args, **kwargs):
        dns_calls.append(str(host))
        if len(dns_calls) == 1:
            return [(2, 1, 6, "", ("93.184.216.34", 0))]
        # Second lookup would return loopback if TOCTOU occurred!
        return [(2, 1, 6, "", ("127.0.0.1", 0))]

    class _FakePinnedStream(httpcore.NetworkStream):
        def __init__(self) -> None:
            self._resp = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\na,b\n1,2\n"
            self._pos = 0

        def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            if self._pos >= len(self._resp):
                return b""
            chunk = self._resp[self._pos : self._pos + max_bytes]
            self._pos += len(chunk)
            return chunk

        def write(self, buffer: bytes, timeout: float | None = None) -> None:
            raw_requests.append(bytes(buffer))

        def close(self) -> None:
            pass

        def start_tls(
            self,
            ssl_context,
            server_hostname: str | None = None,
            timeout: float | None = None,
        ) -> httpcore.NetworkStream:
            tls_hostnames.append(server_hostname)
            return self

        def get_extra_info(self, info: str):
            return None

    def _fake_connect_ip_literal(self, ip_str: str, port: int, timeout, local_address, socket_options):
        connected_targets.append((ip_str, port))
        return _FakePinnedStream()

    dest = tmp_path / "pinned.csv"
    with patch("socket.getaddrinfo", side_effect=_rebinding_getaddrinfo), patch.object(
        safety._PinnedNetworkBackend, "_connect_ip_literal", _fake_connect_ip_literal
    ):
        out = stream_download("https://public.example/data.csv", dest)

    assert out.exists()
    assert out.read_bytes() == b"a,b\n1,2\n"
    # DNS resolved only once — no TOCTOU re-resolution at TCP connect time
    assert dns_calls == ["public.example"]
    # Connected strictly to the validated public IP, never 127.0.0.1
    assert connected_targets == [("93.184.216.34", 443)]
    # TLS SNI and HTTP Host header preserved as the original hostname
    assert tls_hostnames == ["public.example"]
    wire = b"".join(raw_requests).decode("latin-1")
    assert "host: public.example" in wire.lower()


def test_stream_download_enforces_total_wall_clock_timeout(tmp_path: Path):
    dest = tmp_path / "slow.csv"

    class _SlowResp:
        status_code = 200
        headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size: int = 65536):
            for _ in range(10):
                time.sleep(0.03)
                yield b"chunk"

    class _SlowClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method: str, url: str, **kwargs):
            return _SlowResp()

    fake_public_addr = [(2, 1, 6, "", ("93.184.216.34", 443))]
    with patch("socket.getaddrinfo", return_value=fake_public_addr), patch.object(
        httpx, "Client", _SlowClient
    ):
        with pytest.raises(ValueError, match="total timeout"):
            stream_download("https://public.example/slow.csv", dest, total_timeout=0.05)
    assert not dest.exists()


# ---------------------------------------------------------------------------
# 12. Slice 1B: Strict PrepareConfig, Text Mode, 1-Class, OOM/Param/Queue Caps
# ---------------------------------------------------------------------------

def test_prepare_config_strict_validation_and_short_text_mode(temp_env: Path):
    jm = JobManager(tf_python="/nonexistent", torch_python="/nonexistent")
    app = create_app(job_manager=jm)

    csv_bytes = (
        b"msg,x,label\n"
        b"hi there,1,pos\n"
        b"bye now,2,neg\n"
        b"good day,3,pos\n"
        b"bad luck,4,neg\n"
        b"nice job,5,pos\n"
        b"oh no,6,neg\n"
        b"great,7,pos\n"
        b"sorry,8,neg\n"
    )
    info = load_upload_source("short_text.csv", csv_bytes)
    assert info["profile"]["kind"] == "tabular"  # short strings initially inferred as tabular

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        ds_id = info["id"]
        # Bare string features rejected (422)
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "features": "x"}).status_code == 422
        # Duplicate features rejected (422)
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "features": ["x", "x"]}).status_code == 422
        # Bool coercion for numeric/int fields rejected (422)
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "seed": True}).status_code == 422
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "val_split": True}).status_code == 422
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "max_len": True}).status_code == 422
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "vocab_size": False}).status_code == 422
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "image_size": [True, 16]}).status_code == 422
        # Unknown extra field rejected (422)
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "bogus": 1}).status_code == 422
        # Out-of-range val_split rejected (422)
        assert client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "label", "val_split": 0.9}).status_code == 422
        # Nonexistent selected_csv rejected (400) instead of silent fallback
        assert client.post(
            f"/api/datasets/{ds_id}/prepare",
            json={"target": "label", "selected_csv": "does_not_exist.csv"},
        ).status_code == 400

        # Explicit mode="text" with valid text_column works even on short-text CSV
        r_txt = client.post(
            f"/api/datasets/{ds_id}/prepare",
            json={"target": "label", "mode": "text", "text_column": "msg", "max_len": 10, "vocab_size": 50},
        )
        assert r_txt.status_code == 200, r_txt.text
        meta = r_txt.json()["meta"]
        assert meta["kind"] == "text"
        assert meta["input_dtype"] == "int32"
        assert meta["input_shape"] == [10]
        assert meta["feature_names"] == ["msg"]


def test_prepare_rejects_single_class_image_datasets(temp_env: Path):
    import numpy as np
    from PIL import Image

    # 1. image_folder with only 1 class
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(4):
            im = Image.new("RGB", (8, 8), (10, 20, 30))
            ib = io.BytesIO()
            im.save(ib, format="PNG")
            zf.writestr(f"only_cats/{i}.png", ib.getvalue())
    img_ds = load_upload_source("one_class.zip", buf.getvalue())
    with pytest.raises(ValueError, match="at least 2 classes"):
        prepare_dataset(img_ds["id"], {"image_size": [8, 8]})

    # 2. hf_image with only 1 class
    did, ddir = reg.create_dataset_dir(name="hf_one_cls", source="hf:acme/one")
    raw_dir = ddir / "raw"
    np.savez(raw_dir / "hf_dataset.npz", images=np.zeros((6, 8, 8, 3), dtype=np.uint8), labels=np.zeros(6, dtype=np.int64))
    (raw_dir / "hf_meta.json").write_text(
        json.dumps({"count": 6, "image_shape": [8, 8, 3], "class_names": ["only_one"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 2 classes"):
        prepare_dataset(did, {"image_size": [8, 8]})


def test_prepare_enforces_aggregate_byte_cap_and_pil_pixel_cap(temp_env: Path, monkeypatch):
    from PIL import Image
    import app.datasets.prepare as prep_mod

    assert Image.MAX_IMAGE_PIXELS == 25_000_000

    # Image folder cap must reject BEFORE calling Image.open
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for cls in ("cats", "dogs"):
            for i in range(4):
                im = Image.new("RGB", (8, 8), (10, 20, 30))
                ib = io.BytesIO()
                im.save(ib, format="PNG")
                zf.writestr(f"{cls}/{i}.png", ib.getvalue())
    img_ds = load_upload_source("cap_img.zip", buf.getvalue())

    # 8 images * 16 * 16 * 3 * 4 = 24,576 bytes -> set cap to 10,000 bytes
    monkeypatch.setattr(prep_mod, "MAX_PREPARE_BYTES", 10_000)

    def _forbid_open(*args, **kwargs):
        raise AssertionError("Image.open should not be called when aggregate byte cap is exceeded")

    with patch.object(Image, "open", side_effect=_forbid_open):
        with pytest.raises(ValueError, match="exceeds limit"):
            prepare_dataset(img_ds["id"], {"image_size": [16, 16], "grayscale": False})

    # Text array cap: 10 rows * max_len=500 * 4 = 20,000 bytes > 10,000 bytes
    rows = ["text,label"] + [f'"short sample {i}",{"a" if i % 2 == 0 else "b"}' for i in range(10)]
    txt_ds = load_upload_source("cap_txt.csv", "\n".join(rows).encode("utf-8"))
    with pytest.raises(ValueError, match="exceeds limit"):
        prepare_dataset(txt_ds["id"], {"target": "label", "mode": "text", "text_column": "text", "max_len": 500})


def test_mfcore_rejects_oversized_layer_and_total_params(monkeypatch):
    import mfcore.shapes as shapes_mod

    meta = DatasetMeta(kind="tabular", task="binary", input_shape=[16], num_classes=2)

    # 1. Single oversized Dense(units=100_000_000) rejected by per-layer cap
    g_huge = Graph(
        nodes=[
            Node(id="ds", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="h1", type="Dense", params={"units": 100_000_000}),
            Node(id="out", type="Output", params={}),
            Node(id="tr", type="Trainer", params={}),
        ],
        edges=[
            Edge(id="e1", source="ds", target="h1"),
            Edge(id="e2", source="h1", target="out"),
            Edge(id="e3", source="out", target="tr"),
        ],
    )
    res_huge = validate_graph(g_huge, meta)
    assert res_huge.valid is False
    assert any("Dense units must be <=" in e for e in res_huge.nodes["h1"].errors)

    # 2. Aggregate MAX_TOTAL_PARAMS rejected even when individual layers are within per-layer caps
    monkeypatch.setattr(shapes_mod, "MAX_TOTAL_PARAMS", 10_000)
    g_agg = Graph(
        nodes=[
            Node(id="ds", type="Dataset", params={"dataset_id": "ds_00000001"}),
            Node(id="h1", type="Dense", params={"units": 128}),
            Node(id="h2", type="Dense", params={"units": 128}),
            Node(id="out", type="Output", params={}),
            Node(id="tr", type="Trainer", params={}),
        ],
        edges=[
            Edge(id="e1", source="ds", target="h1"),
            Edge(id="e2", source="h1", target="h2"),
            Edge(id="e3", source="h2", target="out"),
            Edge(id="e4", source="out", target="tr"),
        ],
    )
    res_agg = validate_graph(g_agg, meta)
    assert res_agg.valid is False
    assert any("maximum allowed total parameters" in e for e in res_agg.global_errors)


def test_job_queue_cap_returns_http_429_without_leaking_job_dirs(temp_env: Path):
    # Create a slow worker that blocks the single running slot while the bounded queue fills up
    script = temp_env / "slow_q_rt.py"
    script.write_text(
        """#!/usr/bin/env python3
import json, sys, time
args = sys.argv[1:]
if "-m" in args and "runtime.capabilities" in args:
    print(json.dumps({"available": True, "version": "SlowQ 1.0", "gpus": [], "formats": {"keras": ["none"]}, "error": None}))
    sys.exit(0)
if "-m" in args and "runtime.run_job" in args:
    print(json.dumps({"type": "status", "status": "running", "message": "Busy"}), flush=True)
    time.sleep(30)
"""
    )
    wrapper = temp_env / "slow_q_rt.sh"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    wrapper.chmod(0o755)

    jm = JobManager(tf_python=str(wrapper), torch_python=str(wrapper), max_queued_jobs=1, train_timeout_sec=5.0)
    app = create_app(job_manager=jm)

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})
        g = _sample_graph(iris["id"])

        # Job 1 is picked up by the worker loop
        r1 = client.post("/api/jobs", json=g)
        assert r1.status_code == 200
        job1_id = r1.json()["job_id"]
        for _ in range(40):
            if client.get(f"/api/jobs/{job1_id}").json()["status"] == "running":
                break
            time.sleep(0.05)

        # Job 2 occupies the single bounded queue slot (maxsize=1)
        r2 = client.post("/api/jobs", json=g)
        assert r2.status_code == 200

        jobs_before = list((temp_env / "jobs").iterdir())
        # Job 3 must be rejected cleanly with HTTP 429 and no leaked job dir
        r3 = client.post("/api/jobs", json=g)
        assert r3.status_code == 429
        assert "full" in r3.json()["detail"].lower()
        assert len(list((temp_env / "jobs").iterdir())) == len(jobs_before)


# ---------------------------------------------------------------------------
# 13. Slice 1B: Data Permissions (0700/0600), dataset_npz Containment & Keras safe_mode
# ---------------------------------------------------------------------------

def test_data_directories_and_files_enforce_0700_and_0600_under_permissive_umask(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    ds_dir = data_dir / "datasets"
    jobs_dir = data_dir / "jobs"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(cfg, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(reg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(jm_mod, "JOBS_DIR", jobs_dir)

    fake_py = _make_env_dump_runtime(tmp_path)
    old_umask = os.umask(0o000)
    try:
        iris = load_builtin_source("iris")
        prepare_dataset(iris["id"], {"target": "target"})

        jm = JobManager(tf_python=fake_py, torch_python=fake_py)
        app = create_app(job_manager=jm)
        with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
            r = client.post("/api/jobs", json=_sample_graph(iris["id"], framework="pytorch", trainer_overrides={"exports": []}))
            assert r.status_code == 200
            job_id = r.json()["job_id"]
            for _ in range(50):
                if client.get(f"/api/jobs/{job_id}").json()["status"] in ("done", "error"):
                    break
                time.sleep(0.05)

        # Verify directory modes are strictly 0o700
        d_root = reg.dataset_dir(iris["id"])
        j_root = jobs_dir / job_id
        for d in (data_dir, ds_dir, jobs_dir, d_root, d_root / "raw", j_root):
            mode = stat.S_IMODE(d.stat().st_mode)
            assert mode == 0o700, f"Expected 0o700 on dir {d}, got {oct(mode)}"

        # Verify written dataset & job files are strictly 0o600
        expected_files = [
            d_root / "info.json",
            d_root / "meta.json",
            d_root / "prepared.npz",
            d_root / "raw" / "iris.csv",
            j_root / "job.json",
            j_root / "meta.json",
            j_root / "graph.json",
            j_root / "model_def.py",
            j_root / "mf_torch_layers.py",
            j_root / "train.py",
            j_root / "status.json",
        ]
        for f in expected_files:
            assert f.exists(), f"Expected file {f} to exist"
            mode = stat.S_IMODE(f.stat().st_mode)
            assert mode == 0o600, f"Expected 0o600 on file {f}, got {oct(mode)}"
    finally:
        os.umask(old_umask)


def test_run_job_and_common_reject_out_of_tree_dataset_npz(tmp_path: Path):
    import subprocess
    import numpy as np
    from runtime.common import load_job_and_data, resolve_allowed_dataset_npz
    from runtime.run_job import _build_bundle

    data_root = tmp_path / "data"
    ds_root = data_root / "datasets" / "ds_00000001"
    job_dir = data_root / "jobs" / "job_00000001"
    outside_dir = tmp_path / "outside"
    ds_root.mkdir(parents=True)
    job_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    # Create valid in-tree and out-of-tree .npz files
    in_tree_npz = ds_root / "prepared.npz"
    out_of_tree_npz = outside_dir / "secret.npz"
    for p in (in_tree_npz, out_of_tree_npz):
        np.savez(
            p,
            x_train=np.zeros((4, 2), dtype=np.float32),
            y_train=np.array([0, 1, 0, 1], dtype=np.int64),
            x_val=np.zeros((2, 2), dtype=np.float32),
            y_val=np.array([0, 1], dtype=np.int64),
        )

    # Symlink inside datasets pointing out of tree must also be blocked
    symlink_npz = ds_root / "escape.npz"
    symlink_npz.symlink_to(out_of_tree_npz)

    meta = {"kind": "tabular", "task": "binary", "input_shape": [2], "input_dtype": "float32", "scale": 1.0}
    (job_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # 1. Valid in-tree path succeeds
    assert resolve_allowed_dataset_npz(job_dir, in_tree_npz) == in_tree_npz.resolve()

    # 2. Out-of-tree path, non-.npz path, and escaping symlink all rejected
    for bad_path in (out_of_tree_npz, symlink_npz, Path("/etc/passwd")):
        job_payload = {
            "framework": "tensorflow",
            "trainer_params": {"exports": []},
            "dataset_npz": str(bad_path),
            "meta": meta,
        }
        (job_dir / "job.json").write_text(json.dumps(job_payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Blocked dataset_npz|must refer to a .npz"):
            load_job_and_data(job_dir)
        with pytest.raises(ValueError, match="Blocked dataset_npz|must refer to a .npz"):
            _build_bundle(job_dir, job_payload, [])

    # 3. Subprocess invocation of runtime.run_job rejects tampered out-of-tree dataset_npz
    tampered_job = {
        "framework": "tensorflow",
        "trainer_params": {"exports": []},
        "dataset_npz": str(out_of_tree_npz),
        "meta": meta,
    }
    (job_dir / "job.json").write_text(json.dumps(tampered_job), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cfg.BACKEND_DIR)
    env["MODELFLOW_DATA_DIR"] = str(data_root)
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.run_job", str(job_dir)],
        cwd=cfg.BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    assert any(e.get("type") == "error" and "dataset_npz" in e.get("message", "") for e in events)
    assert not (job_dir / "bundle.zip").exists()


def test_all_keras_load_model_calls_pass_safe_mode_true():
    targets = [
        cfg.BACKEND_DIR / "runtime" / "run_job.py",
        cfg.BACKEND_DIR / "runtime" / "tf_runtime" / "export.py",
    ]
    found = 0
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load_model":
                found += 1
                kw = {k.arg: k.value for k in node.keywords}
                assert "safe_mode" in kw, f"Missing safe_mode=True in {path}:{node.lineno}"
                assert isinstance(kw["safe_mode"], ast.Constant) and kw["safe_mode"].value is True
    assert found >= 5
