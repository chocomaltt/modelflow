from __future__ import annotations

import ipaddress
import re
import socket
import stat
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from ..config import MAX_DOWNLOAD_BYTES

MAX_REDIRECTS = 5
HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$")
KAGGLE_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,100}$")
GDRIVE_ALLOWED_HOSTS = {"drive.google.com", "docs.google.com"}
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def _check_ip_global(ip_str: str) -> None:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if not ip.is_global:
        raise ValueError(f"Blocked non-public destination IP: {ip_str}")


def _resolve_and_check_host(hostname: str) -> None:
    host = hostname.strip("[]")
    if not host:
        raise ValueError("URL must include a hostname.")
    if host.lower() == "localhost" or host.lower().endswith(".localhost"):
        raise ValueError(f"Blocked local hostname: {hostname!r}")
    # Direct IP literal check (covers decimal/hex/octal via getaddrinfo below too)
    try:
        _check_ip_global(host)
        return
    except ValueError as exc:
        if "Blocked non-public" in str(exc):
            raise
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host {hostname!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"Host {hostname!r} did not resolve to any IP address.")
    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0]
        _check_ip_global(ip_str)


def validate_http_url(url: str, *, allow_private: bool = False) -> str:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Only http/https URLs are allowed, got {parsed.scheme!r}.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must include a hostname.")
    if not allow_private:
        _resolve_and_check_host(parsed.hostname)
    return url


def validate_gdrive_url(url: str) -> str:
    clean = validate_http_url(url)
    host = (urlparse(clean).hostname or "").lower()
    if host not in GDRIVE_ALLOWED_HOSTS:
        raise ValueError(f"Google Drive URL host must be one of {sorted(GDRIVE_ALLOWED_HOSTS)}, got {host!r}.")
    return clean


def validate_hf_repo_id(repo_id: str) -> str:
    rid = (repo_id or "").strip()
    if not rid or not HF_REPO_RE.match(rid):
        raise ValueError(f"Invalid Hugging Face repo_id {repo_id!r}.")
    if rid.startswith("/") or rid.endswith("/") or ".." in rid.split("/") or "." in rid.split("/"):
        raise ValueError(f"Invalid Hugging Face repo_id {repo_id!r}.")
    return rid


def validate_kaggle_slug(slug: str) -> tuple[str, str]:
    clean_slug = (slug or "").strip().strip("/")
    parts = clean_slug.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("Kaggle dataset slug must be in 'owner/dataset' format.")
    owner, dataset_name = parts
    if not KAGGLE_PART_RE.match(owner) or not KAGGLE_PART_RE.match(dataset_name):
        raise ValueError("Kaggle dataset slug contains invalid characters.")
    if ".." in owner or ".." in dataset_name:
        raise ValueError("Kaggle dataset slug contains invalid path segment.")
    return owner, dataset_name


def safe_filename(raw: str, fallback: str = "dataset.csv") -> str:
    cleaned = CONTROL_CHARS_RE.sub("", (raw or "").replace("\\", "/")).strip()
    name = Path(cleaned).name.strip()
    if not name or name in (".", ".."):
        return fallback
    return name


def ensure_within(root: Path, target: Path) -> Path:
    r = root.resolve()
    t = target.resolve()
    if t != r and not t.is_relative_to(r):
        raise ValueError(f"Path {target!r} escapes target directory {root!r}.")
    return t


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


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
    *,
    allow_private: bool = False,
) -> Path:
    curr_url = validate_http_url(url, allow_private=allow_private)
    limit = max_bytes if max_bytes is not None else MAX_DOWNLOAD_BYTES
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    orig_host = (urlparse(curr_url).hostname or "").lower()
    curr_auth = auth
    curr_headers = dict(headers or {})

    with httpx.Client(follow_redirects=False, timeout=120.0) as client:
        for hop in range(MAX_REDIRECTS + 1):
            with client.stream("GET", curr_url, auth=curr_auth, headers=curr_headers) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    if hop >= MAX_REDIRECTS:
                        raise ValueError("Too many redirects while downloading dataset.")
                    loc = resp.headers.get("location")
                    if not loc:
                        raise ValueError("Redirect response missing Location header.")
                    next_url = urljoin(curr_url, loc)
                    curr_url = validate_http_url(next_url, allow_private=allow_private)
                    next_host = (urlparse(curr_url).hostname or "").lower()
                    if next_host != orig_host:
                        # Never forward credentials across hosts
                        curr_auth = None
                        curr_headers.pop("Authorization", None)
                        curr_headers.pop("authorization", None)
                    continue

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

    raise ValueError("Download failed after following redirects.")


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_files: int = 50_000,
    max_uncompressed_bytes: int = 512 * 1024 * 1024,
    max_ratio: float = 50.0,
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
            if raw_name.startswith("/") or raw_name.startswith("\\") or "\\" in raw_name:
                raise ValueError(f"Zip entry uses disallowed path (zip-slip): {raw_name!r}")
            parts = Path(raw_name).parts
            if ".." in parts:
                raise ValueError(f"Zip entry escapes target directory (zip-slip): {raw_name!r}")
            target = (dest_root / raw_name).resolve()
            if target != dest_root and not target.is_relative_to(dest_root):
                raise ValueError(f"Zip entry escapes target directory (zip-slip): {raw_name!r}")
            if not info.is_dir() and info.file_size >= 1024 * 1024:
                comp = max(1, info.compress_size)
                if (info.file_size / comp) > max_ratio:
                    raise ValueError(
                        f"Zip entry {raw_name!r} exceeds max compression ratio ({max_ratio}x)."
                    )

        running_bytes = 0
        for info in infos:
            target = (dest_root / info.filename).resolve()
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            entry_bytes = 0
            comp_size = max(1, info.compress_size)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 64)
                    if not buf:
                        break
                    entry_bytes += len(buf)
                    running_bytes += len(buf)
                    if running_bytes > max_uncompressed_bytes:
                        raise ValueError("Zip uncompressed bytes exceeded limit during extraction.")
                    if entry_bytes >= 1024 * 1024 and (entry_bytes / comp_size) > max_ratio:
                        raise ValueError(f"Zip entry {info.filename!r} exceeded max compression ratio during extraction.")
                    dst.write(buf)
            extracted.append(info.filename)

    return extracted
