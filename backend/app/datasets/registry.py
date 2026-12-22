from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import DATASETS_DIR, chmod_private_file, ensure_data_subdir, ensure_private_dir

DATASET_ID_RE = re.compile(r"^ds_[a-f0-9]{8}$")


def new_dataset_id() -> str:
    return f"ds_{uuid.uuid4().hex[:8]}"


def dataset_dir(ds_id: str) -> Path:
    if not isinstance(ds_id, str) or not DATASET_ID_RE.match(ds_id):
        raise ValueError(f"Invalid dataset id {ds_id!r}")
    root = DATASETS_DIR.resolve()
    target = (root / ds_id).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"Invalid dataset id {ds_id!r}")
    return target


def create_dataset_dir(name: str, source: str, ds_id: str | None = None) -> tuple[str, Path]:
    ensure_data_subdir(DATASETS_DIR)
    did = ds_id or new_dataset_id()
    d = dataset_dir(did)
    ensure_private_dir(d)
    ensure_private_dir(d / "raw")
    info = {
        "id": did,
        "name": name,
        "source": source,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prepared": False,
    }
    info_p = d / "info.json"
    info_p.write_text(json.dumps(info, indent=2), encoding="utf-8")
    chmod_private_file(info_p)
    return did, d


def save_info(ds_id: str, info: dict[str, Any]) -> None:
    d = dataset_dir(ds_id)
    tmp_p = d / "info.json.tmp"
    tmp_p.write_text(json.dumps(info, indent=2), encoding="utf-8")
    chmod_private_file(tmp_p)
    os.replace(tmp_p, d / "info.json")


def get_dataset_info(ds_id: str) -> dict[str, Any]:
    d = dataset_dir(ds_id)
    info_p = d / "info.json"
    if not info_p.exists():
        raise FileNotFoundError(f"Dataset {ds_id!r} not found")
    info = json.loads(info_p.read_text(encoding="utf-8"))
    meta_p = d / "meta.json"
    if meta_p.exists():
        info["meta"] = json.loads(meta_p.read_text(encoding="utf-8"))
        info["prepared"] = True
    else:
        info["meta"] = None
        info["prepared"] = False
    return info


def list_datasets() -> list[dict[str, Any]]:
    if not DATASETS_DIR.exists():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(DATASETS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_dir() and (p / "info.json").exists():
            try:
                items.append(get_dataset_info(p.name))
            except Exception:
                continue
    return items


def delete_dataset(ds_id: str) -> None:
    d = dataset_dir(ds_id)
    if not d.exists():
        raise FileNotFoundError(f"Dataset {ds_id!r} not found")
    shutil.rmtree(d)
