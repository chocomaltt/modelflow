from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import (
    HF_INFO_TIMEOUT_SEC,
    MAX_DOWNLOAD_BYTES,
    chmod_private_file,
    ensure_private_dir,
)
from .profile import profile_dataset
from .registry import create_dataset_dir, get_dataset_info, save_info
from .safety import (
    dir_size_bytes,
    ensure_within,
    safe_extract_zip,
    safe_filename,
    sniff_file_kind,
    stream_download,
    validate_gdrive_url,
    validate_hf_repo_id,
    validate_http_url,
    validate_kaggle_slug,
)

MAX_IMAGE_PIXELS = 25_000_000

BUILTIN_DATASETS: dict[str, dict[str, str]] = {
    "iris": {"name": "Iris (tabular, 3 classes)", "kind": "tabular", "source_type": "sklearn"},
    "wine": {"name": "Wine (tabular, 3 classes)", "kind": "tabular", "source_type": "sklearn"},
    "breast_cancer": {"name": "Breast Cancer Wisconsin (tabular, binary)", "kind": "tabular", "source_type": "sklearn"},
    "diabetes": {"name": "Diabetes (tabular, regression)", "kind": "tabular", "source_type": "sklearn"},
    "california_housing": {"name": "California Housing (tabular, regression)", "kind": "tabular", "source_type": "sklearn_fetch"},
    "titanic": {"name": "Titanic Survival (tabular, binary)", "kind": "tabular", "source_type": "url"},
    "mnist": {"name": "MNIST Handwritten Digits (28x28x1, 10 classes)", "kind": "image", "source_type": "hf", "repo": "ylecun/mnist"},
    "fashion_mnist": {"name": "Fashion-MNIST (28x28x1, 10 classes)", "kind": "image", "source_type": "hf", "repo": "zalando-datasets/fashion_mnist"},
    "cifar10": {"name": "CIFAR-10 (32x32x3, 10 classes)", "kind": "image", "source_type": "hf", "repo": "uoft-cs/cifar10"},
    "imdb": {"name": "IMDB Movie Reviews (text, binary)", "kind": "text", "source_type": "hf", "repo": "stanfordnlp/imdb"},
}


_SKLEARN_CLASSIFICATION_BUILTINS = frozenset({"iris", "wine", "breast_cancer"})


def _finalize_profile(ds_id: str, ds_dir: Path, selected_csv: str | None = None) -> dict[str, Any]:
    info = get_dataset_info(ds_id)
    prof = profile_dataset(ds_dir / "raw", selected_csv=selected_csv)
    info["profile"] = prof
    save_info(ds_id, info)
    return get_dataset_info(ds_id)


def _verify_hf_repo_and_size(clean_repo: str) -> None:
    """Confirm the dataset exists on Hugging Face Hub and known file sizes fit within MAX_DOWNLOAD_BYTES."""
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        ds_info = api.dataset_info(clean_repo, files_metadata=True, timeout=HF_INFO_TIMEOUT_SEC)
    except Exception as exc:
        raise ValueError(f"Could not verify Hugging Face dataset {clean_repo!r} on Hub: {exc}") from exc

    siblings = getattr(ds_info, "siblings", None) or []
    total_known_bytes = 0
    for sib in siblings:
        sz = getattr(sib, "size", None)
        if isinstance(sz, int) and sz > 0:
            total_known_bytes += sz
            continue
        lfs = getattr(sib, "lfs", None)
        if isinstance(lfs, dict):
            lsz = lfs.get("size")
        else:
            lsz = getattr(lfs, "size", None)
        if isinstance(lsz, int) and lsz > 0:
            total_known_bytes += lsz

    if total_known_bytes == 0:
        used_storage = getattr(ds_info, "used_storage", None)
        if isinstance(used_storage, int) and used_storage > 0:
            total_known_bytes = used_storage

    if total_known_bytes > MAX_DOWNLOAD_BYTES:
        raise ValueError(
            f"Hugging Face dataset {clean_repo!r} size ({total_known_bytes} bytes) exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes."
        )


def _tighten_tree_permissions(root: Path) -> None:
    for p in root.rglob("*"):
        if p.is_dir():
            ensure_private_dir(p)
        elif p.is_file():
            chmod_private_file(p)


def load_builtin_source(name: str) -> dict[str, Any]:
    if name not in BUILTIN_DATASETS:
        raise ValueError(f"Unknown builtin dataset {name!r}. Options: {list(BUILTIN_DATASETS)}")

    spec = BUILTIN_DATASETS[name]
    stype = spec["source_type"]

    if stype in ("sklearn", "sklearn_fetch"):
        from sklearn import datasets as sk_ds

        ds_id, ds_dir = create_dataset_dir(name=name, source=f"builtin:{name}")
        try:
            if name == "iris":
                bunch = sk_ds.load_iris(as_frame=True)
            elif name == "wine":
                bunch = sk_ds.load_wine(as_frame=True)
            elif name == "breast_cancer":
                bunch = sk_ds.load_breast_cancer(as_frame=True)
            elif name == "diabetes":
                bunch = sk_ds.load_diabetes(as_frame=True)
            elif name == "california_housing":
                bunch = sk_ds.fetch_california_housing(as_frame=True)
            else:
                raise ValueError(name)

            df = bunch.frame.copy()
            target_names = getattr(bunch, "target_names", None)
            tcol = df.columns[-1]
            if (
                name in _SKLEARN_CLASSIFICATION_BUILTINS
                and target_names is not None
                and len(target_names) > 1
                and pd.api.types.is_integer_dtype(df[tcol])
            ):
                df[tcol] = df[tcol].map(lambda idx: str(target_names[int(idx)]))

            out_csv = ds_dir / "raw" / f"{name}.csv"
            df.to_csv(out_csv, index=False)
            chmod_private_file(out_csv)
            return _finalize_profile(ds_id, ds_dir)
        except Exception:
            shutil.rmtree(ds_dir, ignore_errors=True)
            raise

    if stype == "url" and name == "titanic":
        return load_url_source(
            "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
            name="titanic",
        )

    if stype == "hf":
        return load_hf_source(repo_id=spec["repo"], name=name)

    raise ValueError(f"Unhandled builtin {name!r}")


def load_url_source(url: str, name: str | None = None) -> dict[str, Any]:
    clean_url = validate_http_url(url)
    raw_label = name if name is not None else clean_url.rstrip("/").split("/")[-1].split("?")[0]
    ds_name = safe_filename(raw_label, fallback="url_dataset")
    ds_id, ds_dir = create_dataset_dir(name=Path(ds_name).stem or "url_dataset", source=f"url:{clean_url}")
    raw_dir = ds_dir / "raw"
    tmp_file = ds_dir / "_download.tmp"
    try:
        stream_download(clean_url, tmp_file)
        kind = sniff_file_kind(tmp_file)
        if kind == "zip":
            safe_extract_zip(tmp_file, raw_dir)
            tmp_file.unlink(missing_ok=True)
        else:
            fname = ds_name if ds_name.lower().endswith((".csv", ".tsv")) else f"{ds_name}.csv"
            dest = ensure_within(raw_dir, raw_dir / safe_filename(fname, fallback="url_dataset.csv"))
            shutil.move(str(tmp_file), str(dest))
            chmod_private_file(dest)
        return _finalize_profile(ds_id, ds_dir)
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise


def ingest_upload_file(filename: str, tmp_file: Path) -> dict[str, Any]:
    """Ingest a file already streamed to disk (avoids buffering large uploads in RAM)."""
    if tmp_file.stat().st_size > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Upload exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes.")
    clean_name = safe_filename(filename, fallback="upload.csv")
    ds_id, ds_dir = create_dataset_dir(name=Path(clean_name).stem or "upload", source=f"upload:{clean_name}")
    raw_dir = ds_dir / "raw"
    try:
        kind = sniff_file_kind(tmp_file)
        if kind == "zip" or clean_name.lower().endswith(".zip"):
            safe_extract_zip(tmp_file, raw_dir)
            tmp_file.unlink(missing_ok=True)
        else:
            out_name = clean_name if clean_name.lower().endswith((".csv", ".tsv")) else f"{clean_name}.csv"
            dest = ensure_within(raw_dir, raw_dir / safe_filename(out_name, fallback="upload.csv"))
            shutil.move(str(tmp_file), str(dest))
            chmod_private_file(dest)
        return _finalize_profile(ds_id, ds_dir)
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        tmp_file.unlink(missing_ok=True)
        raise


def load_upload_source(filename: str, content: bytes) -> dict[str, Any]:
    if len(content) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Upload exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes.")
    clean_name = safe_filename(filename, fallback="upload.csv")
    ds_id, ds_dir = create_dataset_dir(name=Path(clean_name).stem or "upload", source=f"upload:{clean_name}")
    raw_dir = ds_dir / "raw"
    tmp_file = ds_dir / "_upload.tmp"
    try:
        tmp_file.write_bytes(content)
        chmod_private_file(tmp_file)
        kind = sniff_file_kind(tmp_file)
        if kind == "zip" or clean_name.lower().endswith(".zip"):
            safe_extract_zip(tmp_file, raw_dir)
            tmp_file.unlink(missing_ok=True)
        else:
            out_name = clean_name if clean_name.lower().endswith((".csv", ".tsv")) else f"{clean_name}.csv"
            dest = ensure_within(raw_dir, raw_dir / safe_filename(out_name, fallback="upload.csv"))
            shutil.move(str(tmp_file), str(dest))
            chmod_private_file(dest)
        return _finalize_profile(ds_id, ds_dir)
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise


def load_hf_source(
    repo_id: str,
    config: str | None = None,
    split: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    import datasets as hf_datasets

    clean_repo = validate_hf_repo_id(repo_id)
    _verify_hf_repo_and_size(clean_repo)

    ds_name = safe_filename(name or clean_repo.split("/")[-1], fallback="hf_dataset")
    ds_id, ds_dir = create_dataset_dir(name=Path(ds_name).stem or "hf_dataset", source=f"hf:{clean_repo}")
    raw_dir = ds_dir / "raw"
    hf_cache_dir = ensure_private_dir(ds_dir / "_hf_cache")
    try:
        loaded = hf_datasets.load_dataset(
            clean_repo,
            name=config or None,
            split=split or None,
            cache_dir=str(hf_cache_dir),
        )
        if isinstance(loaded, hf_datasets.DatasetDict):
            if "train" in loaded:
                ds = loaded["train"]
            else:
                ds = loaded[next(iter(loaded.keys()))]
        else:
            ds = loaded

        if len(ds) == 0:
            raise ValueError(f"Hugging Face dataset {clean_repo!r} is empty.")

        # Inspect features for Image + Label
        img_col = None
        label_col = None
        class_names: list[str] = []
        for col, feat in ds.features.items():
            if isinstance(feat, hf_datasets.Image) and img_col is None:
                img_col = col
            elif isinstance(feat, hf_datasets.ClassLabel) and label_col is None:
                label_col = col
                class_names = list(feat.names)

        if img_col is not None and label_col is None and "label" in ds.features:
            label_col = "label"

        if img_col is not None and label_col is not None:
            max_imgs = min(len(ds), 60_000)
            ds = ds.select(range(max_imgs))
            first_arr = np.asarray(ds[0][img_col])
            uniform = True
            target_shape = first_arr.shape
            arrs: list[np.ndarray] = []
            labels: list[int] = []
            running_bytes = 0

            for i in range(max_imgs):
                row = ds[i]
                arr = np.asarray(row[img_col], dtype=np.uint8)
                if arr.shape != target_shape:
                    uniform = False
                    break
                if arr.ndim == 2:
                    arr = arr[..., None]
                running_bytes += arr.nbytes
                if running_bytes > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"Hugging Face dataset exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes.")
                arrs.append(arr)
                labels.append(int(row[label_col]))

            if uniform and arrs:
                images = np.stack(arrs, axis=0)
                lbl_arr = np.asarray(labels, dtype=np.int64)
                if not class_names:
                    uniq = sorted(set(labels))
                    class_names = [str(u) for u in uniq]
                hf_npz = raw_dir / "hf_dataset.npz"
                np.savez(hf_npz, images=images, labels=lbl_arr)
                chmod_private_file(hf_npz)
                hf_meta_p = raw_dir / "hf_meta.json"
                hf_meta_p.write_text(
                    json.dumps(
                        {
                            "count": int(len(images)),
                            "image_shape": list(images.shape[1:]),
                            "class_names": class_names,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                chmod_private_file(hf_meta_p)
            else:
                # Variable-size HF images -> write PNGs up to 20k
                from PIL import Image

                Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
                cap = min(len(ds), 20_000)
                for i in range(cap):
                    row = ds[i]
                    lbl = int(row[label_col])
                    cname = safe_filename(class_names[lbl] if lbl < len(class_names) else str(lbl), fallback=str(lbl))
                    cdir = ensure_within(raw_dir, raw_dir / cname)
                    ensure_private_dir(cdir)
                    pil_img = row[img_col]
                    if not isinstance(pil_img, Image.Image):
                        pil_img = Image.fromarray(np.asarray(pil_img, dtype=np.uint8))
                    out_img = cdir / f"{i:06d}.png"
                    pil_img.save(out_img)
                    chmod_private_file(out_img)
                    if i % 200 == 0 and dir_size_bytes(raw_dir) > MAX_DOWNLOAD_BYTES:
                        raise ValueError(f"Hugging Face dataset exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes.")
        else:
            cap = min(len(ds), 200_000)
            ds_sub = ds.select(range(cap))
            df = ds_sub.to_pandas()
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            hf_csv = raw_dir / "hf_data.csv"
            df.to_csv(hf_csv, index=False)
            chmod_private_file(hf_csv)

        if dir_size_bytes(raw_dir) > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Hugging Face dataset exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes.")
        return _finalize_profile(ds_id, ds_dir)
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(hf_cache_dir, ignore_errors=True)


def load_kaggle_source(slug: str, username: str, key: str) -> dict[str, Any]:
    owner, dataset_name = validate_kaggle_slug(slug)
    if not username or not key:
        raise ValueError("Kaggle username and API key are required.")

    clean_slug = f"{owner}/{dataset_name}"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{dataset_name}"
    ds_id, ds_dir = create_dataset_dir(name=dataset_name, source=f"kaggle:{clean_slug}")
    raw_dir = ds_dir / "raw"
    tmp_zip = ds_dir / "_kaggle.zip"
    try:
        # Credentials passed per request only; never written to disk or logs.
        stream_download(url, tmp_zip, auth=(username, key))
        kind = sniff_file_kind(tmp_zip)
        if kind == "zip":
            safe_extract_zip(tmp_zip, raw_dir)
            tmp_zip.unlink(missing_ok=True)
        else:
            fname = safe_filename(f"{dataset_name}.csv", fallback="kaggle.csv")
            dest = ensure_within(raw_dir, raw_dir / fname)
            shutil.move(str(tmp_zip), str(dest))
            chmod_private_file(dest)
        return _finalize_profile(ds_id, ds_dir)
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise


def load_gdrive_source(url: str, name: str | None = None) -> dict[str, Any]:
    import gdown

    clean_url = validate_gdrive_url(url)
    ds_name = safe_filename(name or "gdrive_dataset", fallback="gdrive_dataset")
    ds_id, ds_dir = create_dataset_dir(name=Path(ds_name).stem or "gdrive_dataset", source=f"gdrive:{clean_url}")
    raw_dir = ds_dir / "raw"
    try:
        if "/folders/" in clean_url:
            gdown.download_folder(clean_url, output=str(raw_dir), quiet=True, use_cookies=False)
            _tighten_tree_permissions(raw_dir)
            if dir_size_bytes(raw_dir) > MAX_DOWNLOAD_BYTES:
                raise ValueError(f"Google Drive download exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes.")
        else:
            tmp_out = ds_dir / "_gdrive.tmp"
            out_path = gdown.download(clean_url, output=str(tmp_out), fuzzy=True, quiet=True)
            if not out_path or not Path(out_path).exists():
                raise RuntimeError("gdown failed to download public Google Drive link.")
            out_p = Path(out_path)
            chmod_private_file(out_p)
            if out_p.stat().st_size > MAX_DOWNLOAD_BYTES:
                raise ValueError(f"Google Drive download exceeds size limit of {MAX_DOWNLOAD_BYTES} bytes.")
            if sniff_file_kind(out_p) == "zip":
                safe_extract_zip(out_p, raw_dir)
                out_p.unlink(missing_ok=True)
            else:
                dest = ensure_within(raw_dir, raw_dir / "gdrive_data.csv")
                shutil.move(str(out_p), str(dest))
                chmod_private_file(dest)
        return _finalize_profile(ds_id, ds_dir)
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise
