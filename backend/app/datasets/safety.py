from __future__ import annotations

import stat
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..config import MAX_DOWNLOAD_BYTES


def validate_http_url(url: str) -> str:
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Only http/https URLs are allowed, got {parsed.scheme!r}.")
    if not parsed.netloc:
        raise ValueError("URL must include a hostname.")
    return url


def sniff_file_kind(path: Path) -> str:
    head = path.read_bytes()[:8] if path.exists() else b""
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return "zip"
    return "csv"


def stream_download(
    url: str,
    dest_path: Path,
    auth: tuple[str, str] | None = None,
    headers: dict[str, str] | None = None,
    max_bytes: int | None = None,
) -> Path:
    url = validate_http_url(url)
    limit = max_bytes if max_bytes is not None else MAX_DOWNLOAD_BYTES
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        with client.stream("GET", url, auth=auth, headers=headers or {}) as resp:
            resp.raise_for_status()
            cl = resp.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > limit:
                raise ValueError(f"Download exceeds size limit of {limit} bytes.")
            downloaded = 0
            with dest_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                    downloaded += len(chunk)
                    if downloaded > limit:
                        raise ValueError(f"Download exceeded size limit of {limit} bytes.")
                    fh.write(chunk)
    return dest_path


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_files: int = 100_000,
    max_uncompressed_bytes: int = 2 * 1024 * 1024 * 1024,
) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    extracted: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValueError(f"Zip archive contains too many entries ({len(infos)} > {max_files}).")

        total_declared = sum(i.file_size for i in infos)
        if total_declared > max_uncompressed_bytes:
            raise ValueError(
                f"Zip uncompressed size ({total_declared} bytes) exceeds limit ({max_uncompressed_bytes} bytes)."
            )

        for info in infos:
            # Reject symlinks
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Zip archive contains disallowed symlink: {info.filename!r}")
            raw_name = info.filename
            if raw_name.startswith("/") or raw_name.startswith("\\"):
                raise ValueError(f"Zip entry uses absolute path (zip-slip): {raw_name!r}")
            parts = Path(raw_name).parts
            if ".." in parts:
                raise ValueError(f"Zip entry escapes target directory (zip-slip): {raw_name!r}")
            target = (dest_root / raw_name).resolve()
            if target != dest_root and not target.is_relative_to(dest_root):
                raise ValueError(f"Zip entry escapes target directory (zip-slip): {raw_name!r}")

        running_bytes = 0
        for info in infos:
            target = (dest_root / info.filename).resolve()
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 64)
                    if not buf:
                        break
                    running_bytes += len(buf)
                    if running_bytes > max_uncompressed_bytes:
                        raise ValueError("Zip uncompressed bytes exceeded limit during extraction.")
                    dst.write(buf)
            extracted.append(info.filename)

    return extracted
