from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel

from ..config import DEBUG, MAX_DOWNLOAD_BYTES
from ..datasets.prepare import PrepareConfig, get_dataset_preview, prepare_dataset
from ..datasets.profile import profile_dataset
from ..datasets.registry import dataset_dir, delete_dataset, get_dataset_info, list_datasets
from ..datasets.sources import (
    BUILTIN_DATASETS,
    ingest_upload_file,
    load_builtin_source,
    load_gdrive_source,
    load_hf_source,
    load_kaggle_source,
    load_url_source,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _err_detail(prefix: str, exc: Exception) -> str:
    if DEBUG:
        return f"{prefix}: {exc}"
    return prefix


class BuiltinRequest(BaseModel):
    name: str


class UrlRequest(BaseModel):
    url: str
    name: str | None = None


class HfRequest(BaseModel):
    repo_id: str
    config: str | None = None
    split: str | None = None
    name: str | None = None


class KaggleRequest(BaseModel):
    slug: str


class GdriveRequest(BaseModel):
    url: str
    name: str | None = None


@router.get("/builtins")
async def get_builtins() -> list[dict[str, str]]:
    return [{"id": k, **v} for k, v in BUILTIN_DATASETS.items()]


@router.post("/builtin")
async def create_builtin(req: BuiltinRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(load_builtin_source, req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_err_detail("Failed to load builtin dataset", exc))


@router.post("/url")
async def create_url(req: UrlRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(load_url_source, req.url, req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_err_detail("Failed to fetch URL dataset", exc))


@router.post("/upload")
async def create_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    tmp_path: Path | None = None
    try:
        total = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=".upload") as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = await file.read(1024 * 256)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded file exceeds max download limit.")
                tmp.write(chunk)
        return await asyncio.to_thread(ingest_upload_file, file.filename or "upload.csv", tmp_path)
    except HTTPException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    except ValueError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=_err_detail("Upload failed", exc))


@router.post("/hf")
async def create_hf(req: HfRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(load_hf_source, req.repo_id, req.config, req.split, req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_err_detail("Hugging Face load failed", exc))


@router.post("/kaggle")
async def create_kaggle(
    req: KaggleRequest,
    x_kaggle_username: str = Header(default=""),
    x_kaggle_key: str = Header(default=""),
) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(load_kaggle_source, req.slug, x_kaggle_username, x_kaggle_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_err_detail("Kaggle download failed", exc))


@router.post("/gdrive")
async def create_gdrive(req: GdriveRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(load_gdrive_source, req.url, req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_err_detail("Google Drive download failed", exc))


@router.get("")
async def get_all() -> list[dict[str, Any]]:
    return list_datasets()


@router.get("/{ds_id}")
async def get_one(ds_id: str, selected_csv: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        info = get_dataset_info(ds_id)
        if selected_csv:
            # Read-only re-profiling (persisted only on POST /prepare)
            prof = profile_dataset(dataset_dir(ds_id) / "raw", selected_csv=selected_csv)
            info = {**info, "profile": prof}
        return info
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/{ds_id}/preview")
async def get_preview(ds_id: str, selected_csv: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(get_dataset_preview, ds_id, selected_csv)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/{ds_id}/prepare")
async def prepare_one(ds_id: str, config: PrepareConfig) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(prepare_dataset, ds_id, config)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_err_detail("Dataset preparation failed", exc))


@router.delete("/{ds_id}")
async def remove_one(ds_id: str) -> dict[str, str]:
    try:
        delete_dataset(ds_id)
        return {"deleted": ds_id}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
