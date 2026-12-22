from __future__ import annotations

import functools
import io
import json
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import app.config as cfg
import app.datasets.registry as reg
import app.datasets.safety as safety
from app.datasets.prepare import get_dataset_preview, prepare_dataset
from app.datasets.safety import safe_extract_zip, validate_http_url
from app.datasets.sources import load_builtin_source, load_upload_source, load_url_source
from app.datasets.text import encode_texts, fit_tokenizer


@pytest.fixture(autouse=True)
def _temp_data_dir(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    monkeypatch.setattr(cfg, "DATASETS_DIR", ds_dir)
    monkeypatch.setattr(reg, "DATASETS_DIR", ds_dir)
    return ds_dir


def test_builtin_sklearn_iris_wine_diabetes():
    iris = load_builtin_source("iris")
    assert iris["profile"]["kind"] == "tabular"
    assert iris["profile"]["n_rows"] == 150
    prep = prepare_dataset(iris["id"], {"target": "target", "task": "auto"})
    assert prep["prepared"] is True
    assert prep["meta"]["task"] == "multiclass"
    assert prep["meta"]["num_classes"] == 3
    assert prep["meta"]["input_shape"] == [4]

    diab = load_builtin_source("diabetes")
    prep_d = prepare_dataset(diab["id"], {"target": "target", "task": "auto"})
    assert prep_d["meta"]["task"] == "regression"


def test_builtin_california_housing_preserves_float_targets():
    import pandas as pd

    # Verify classification builtin still maps class names properly
    iris = load_builtin_source("iris")
    iris_df = pd.read_csv(reg.dataset_dir(iris["id"]) / "raw" / "iris.csv")
    assert set(iris_df["target"].unique()) == {"setosa", "versicolor", "virginica"}

    # Verify california_housing ingests cleanly with continuous float targets preserved
    ch = load_builtin_source("california_housing")
    assert ch["profile"]["kind"] == "tabular"
    assert ch["profile"]["n_rows"] > 1000
    ch_df = pd.read_csv(reg.dataset_dir(ch["id"]) / "raw" / "california_housing.csv")
    assert "MedHouseVal" in ch_df.columns
    assert pd.api.types.is_float_dtype(ch_df["MedHouseVal"])
    assert ch_df["MedHouseVal"].nunique() > 100

    prep_ch = prepare_dataset(ch["id"], {"target": "MedHouseVal", "task": "auto"})
    assert prep_ch["prepared"] is True
    assert prep_ch["meta"]["task"] == "regression"
    assert prep_ch["meta"]["n_targets"] == 1


def test_csv_upload_and_prepare_with_missing_and_cats():
    csv_bytes = (
        b"num1,cat1,label\n"
        b"1.0,red,yes\n"
        b"2.0,blue,no\n"
        b",red,yes\n"
        b"4.0,,no\n"
        b"5.0,green,yes\n"
        b"6.0,blue,no\n"
        b"7.0,red,yes\n"
        b"8.0,blue,no\n"
    )
    info = load_upload_source("toy.csv", csv_bytes)
    assert info["profile"]["kind"] == "tabular"
    prev = get_dataset_preview(info["id"])
    assert len(prev["rows"]) == 8

    prep = prepare_dataset(info["id"], {"target": "label", "val_split": 0.25})
    assert prep["meta"]["task"] == "binary"
    assert prep["meta"]["num_classes"] == 2
    assert prep["meta"]["n_train"] == 6
    assert prep["meta"]["n_val"] == 2


def test_image_folder_zip_upload_and_preview():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for cls, color in [("cats", (200, 50, 50)), ("dogs", (50, 50, 200))]:
            for i in range(6):
                im = Image.new("RGB", (24, 24), color)
                ibuf = io.BytesIO()
                im.save(ibuf, format="PNG")
                zf.writestr(f"animals/{cls}/{i}.png", ibuf.getvalue())

    info = load_upload_source("animals.zip", buf.getvalue())
    assert info["profile"]["kind"] == "image_folder"
    assert info["profile"]["classes"] == ["cats", "dogs"]

    prev = get_dataset_preview(info["id"])
    assert prev["kind"] == "image"
    assert len(prev["samples"]) == 12

    prep = prepare_dataset(info["id"], {"image_size": [16, 16], "grayscale": False, "val_split": 0.25})
    assert prep["meta"]["kind"] == "image"
    assert prep["meta"]["input_shape"] == [16, 16, 3]
    assert prep["meta"]["scale"] == pytest.approx(1.0 / 255.0)


def test_url_source_local_http_server(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(safety, "_resolve_and_check_host", lambda host: None)
    srv_dir = tmp_path / "srv"
    srv_dir.mkdir()
    (srv_dir / "sample.csv").write_text("a,b,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n")

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(srv_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        info = load_url_source(f"http://127.0.0.1:{port}/sample.csv")
        assert info["profile"]["n_rows"] == 5
        prep = prepare_dataset(info["id"], {"target": "target", "val_split": 0.2})
        assert prep["meta"]["task"] == "binary"
    finally:
        server.shutdown()
        server.server_close()


def test_safety_rejects_bad_url_zip_slip_and_oversize(tmp_path: Path, monkeypatch):
    with pytest.raises(ValueError):
        validate_http_url("file:///etc/passwd")

    # Zip-slip test
    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.txt", "boom")
    with pytest.raises(ValueError, match="zip-slip"):
        safe_extract_zip(bad_zip, tmp_path / "extract")

    # Oversize download test (monkeypatch SSRF check only for local test HTTP server)
    monkeypatch.setattr(safety, "_resolve_and_check_host", lambda host: None)
    srv_dir = tmp_path / "big_srv"
    srv_dir.mkdir()
    (srv_dir / "big.csv").write_bytes(b"a,b\n" + b"1,2\n" * 500)
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(srv_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setattr(safety, "MAX_DOWNLOAD_BYTES", 100)
        with pytest.raises(ValueError, match="size limit"):
            load_url_source(f"http://127.0.0.1:{port}/big.csv")
    finally:
        server.shutdown()
        server.server_close()


def test_text_tokenizer_and_csv_prepare():
    vocab = fit_tokenizer(["Hello World! Test.", "World of models"], vocab_size=10)
    arr = encode_texts(["hello unknown world"], vocab, max_len=5)
    assert arr.dtype == np.int32
    assert arr.shape == (1, 5)
    assert arr[0, 1] == 1  # OOV

    rows = ["text,label"]
    for i in range(10):
        txt = f"This is a fairly long sample sentence number {i} for text classification testing."
        rows.append(f'"{txt}",{"pos" if i % 2 == 0 else "neg"}')
    info = load_upload_source("texts.csv", "\n".join(rows).encode("utf-8"))
    assert info["profile"]["kind"] == "text"
    prep = prepare_dataset(info["id"], {"target": "label", "max_len": 12, "vocab_size": 50, "val_split": 0.2})
    assert prep["meta"]["kind"] == "text"
    assert prep["meta"]["input_dtype"] == "int32"
    assert prep["meta"]["input_shape"] == [12]
