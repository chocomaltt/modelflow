from __future__ import annotations

import ipaddress
import os
import re
import socket
import stat
import time
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpcore
import httpx
from httpcore._backends.sync import SyncStream as _HttpcoreSyncStream
from httpcore._backends.sync import map_exceptions as _httpcore_map_exceptions

from ..config import (
    BACKEND_DIR,
    DOWNLOAD_CONNECT_TIMEOUT_SEC,
    DOWNLOAD_READ_TIMEOUT_SEC,
    DOWNLOAD_TOTAL_TIMEOUT_SEC,
    MAX_DOWNLOAD_BYTES,
    PROJECT_ROOT,
    chmod_private_file,
    ensure_private_dir,
)

MAX_REDIRECTS = 5
HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
KAGGLE_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,100}$")
GDRIVE_ALLOWED_HOSTS = {"drive.google.com", "docs.google.com"}
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

SENSITIVE_REDIRECT_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie"})

_BLOCKED_IPV6_NETWORKS = (
    ipaddress.IPv6Network("64:ff9b::/96"),      # RFC 6052 Well-Known NAT64
    ipaddress.IPv6Network("64:ff9b:1::/48"),    # RFC 8215 Local-Use NAT64
    ipaddress.IPv6Network("::ffff:0:0/96"),     # RFC 2765 IPv4-translated
)

_FALLBACK_PACKAGED_HF_BUILDERS = frozenset(
    {
        "arrow",
        "audiofolder",
        "conll",
        "csv",
        "eval",
        "fasta",
        "fastq",
        "genbank",
        "harbor",
        "hdf5",
        "iceberg",
        "imagefolder",
        "json",
        "lance",
        "meshfolder",
        "mmcif",
        "niftifolder",
        "pandas",
        "parquet",
        "pdb",
        "pdffolder",
        "text",
        "tsfile",
        "videofolder",
        "vortex",
        "webdataset",
        "xml",
    }
)


def _get_packaged_hf_builders() -> frozenset[str]:
    try:
        from datasets.packaged_modules import _PACKAGED_DATASETS_MODULES

        return _FALLBACK_PACKAGED_HF_BUILDERS | frozenset(k.lower() for k in _PACKAGED_DATASETS_MODULES.keys())
    except Exception:
        return _FALLBACK_PACKAGED_HF_BUILDERS


def _check_ip_obj_global(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    raw_label: str,
) -> None:
    if isinstance(ip, ipaddress.IPv6Address):
        for net in _BLOCKED_IPV6_NETWORKS:
            if ip in net:
                raise ValueError(f"Blocked non-public destination IP: {raw_label}")
        if ip.ipv4_mapped is not None:
            _check_ip_obj_global(ip.ipv4_mapped, raw_label)
        if ip.sixtofour is not None:
            _check_ip_obj_global(ip.sixtofour, raw_label)
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            _check_ip_obj_global(server_ip, raw_label)
            _check_ip_obj_global(client_ip, raw_label)

    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise ValueError(f"Blocked non-public destination IP: {raw_label}")


def _check_ip_global(ip_str: str) -> None:
    clean = ip_str.split("%", 1)[0]
    ip = ipaddress.ip_address(clean)
    _check_ip_obj_global(ip, ip_str)


def _resolve_and_check_host(hostname: str) -> list[str]:
    host = hostname.strip("[]")
    if not host:
        raise ValueError("URL must include a hostname.")
    if host.lower() == "localhost" or host.lower().endswith(".localhost"):
        raise ValueError(f"Blocked local hostname: {hostname!r}")
    # Direct IP literal check (covers decimal/hex/octal via getaddrinfo below too)
    try:
        _check_ip_global(host)
        return [host.split("%", 1)[0]]
    except ValueError as exc:
        if "Blocked non-public" in str(exc):
            raise
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host {hostname!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"Host {hostname!r} did not resolve to any IP address.")
    resolved: list[str] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0]
        _check_ip_global(ip_str)
        clean_ip = ip_str.split("%", 1)[0]
        if clean_ip not in seen:
            seen.add(clean_ip)
            resolved.append(clean_ip)
    return resolved


def _origin_key(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip("[]").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _strip_sensitive_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in SENSITIVE_REDIRECT_HEADERS}


def _validate_http_url_with_ips(url: str, *, allow_private: bool = False) -> tuple[str, list[str] | None]:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Only http/https URLs are allowed, got {parsed.scheme!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs with embedded credentials (userinfo) are not allowed.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must include a hostname.")
    # Validate port syntax/range if present
    _ = parsed.port
    if not allow_private:
        resolved = _resolve_and_check_host(parsed.hostname)
        return url, resolved
    return url, None


def validate_http_url(url: str, *, allow_private: bool = False) -> str:
    clean_url, _ = _validate_http_url_with_ips(url, allow_private=allow_private)
    return clean_url


def validate_gdrive_url(url: str) -> str:
    clean = validate_http_url(url)
    host = (urlparse(clean).hostname or "").lower()
    if host not in GDRIVE_ALLOWED_HOSTS:
        raise ValueError(f"Google Drive URL host must be one of {sorted(GDRIVE_ALLOWED_HOSTS)}, got {host!r}.")
    return clean


def validate_hf_repo_id(repo_id: str) -> str:
    rid = (repo_id or "").strip()
    if not rid or CONTROL_CHARS_RE.search(rid) or "\\" in rid or "://" in rid:
        raise ValueError(f"Invalid Hugging Face repo_id {repo_id!r}.")
    if rid.startswith("/") or rid.endswith("/"):
        raise ValueError(f"Invalid Hugging Face repo_id {repo_id!r}.")

    # Block all Hugging Face packaged local-file builders (text, csv, json, imagefolder, etc.)
    if rid.lower() in _get_packaged_hf_builders():
        raise ValueError(f"Packaged dataset builder {repo_id!r} is not allowed as a Hugging Face repo_id.")

    # Block any local filesystem path (absolute or existing relative path in CWD / backend / repo root)
    rid_path = Path(rid)
    if (
        rid_path.is_absolute()
        or rid_path.exists()
        or (BACKEND_DIR / rid).exists()
        or (PROJECT_ROOT / rid).exists()
    ):
        raise ValueError(f"Local path {repo_id!r} is not allowed as a Hugging Face repo_id.")

    parts = rid.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid Hugging Face repo_id {repo_id!r}: must be in 'owner/repo' format.")
    for part in parts:
        if part in (".", "..") or ".." in part or not HF_REPO_SEGMENT_RE.match(part):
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


def _canonical_host(hostname: str) -> str:
    host = hostname.strip("[]").lower()
    if not host:
        return ""
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        return host
    except ValueError:
        pass
    try:
        return host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return host


class _PinnedNetworkBackend(httpcore.SyncBackend):
    """TCP backend that connects directly to pre-validated IP addresses without a second DNS lookup."""

    def __init__(self, *, allow_private: bool = False) -> None:
        self._allow_private = allow_private
        self._pinned_ips: dict[str, list[str]] = {}
        self._strict_pinning = False

    def replace_pinned(self, hostname: str, ips: list[str] | None) -> None:
        self._pinned_ips.clear()
        key = _canonical_host(hostname)
        if ips is None:
            self._strict_pinning = False
        else:
            self._pinned_ips[key] = list(ips)
            self._strict_pinning = not self._allow_private

    def _connect_ip_literal(
        self,
        ip_str: str,
        port: int,
        timeout: float | None,
        local_address: str | None,
        socket_options: Any,
    ) -> httpcore.NetworkStream:
        ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
        if not self._allow_private:
            _check_ip_obj_global(ip_obj, ip_str)
        af = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
        sockaddr = (str(ip_obj), port, 0, 0) if ip_obj.version == 6 else (str(ip_obj), port)
        exc_map = {
            socket.timeout: httpcore.ConnectTimeout,
            OSError: httpcore.ConnectError,
        }
        with _httpcore_map_exceptions(exc_map):
            sock = socket.socket(af, socket.SOCK_STREAM)
            try:
                if timeout is not None:
                    sock.settimeout(timeout)
                if local_address is not None:
                    sock.bind((local_address, 0))
                sock.connect(sockaddr)
                for option in socket_options or ():
                    sock.setsockopt(*option)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except BaseException:
                sock.close()
                raise
        return _HttpcoreSyncStream(sock)

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.NetworkStream:
        key = _canonical_host(host)
        ips = self._pinned_ips.get(key)
        if ips is not None:
            if not ips:
                raise httpcore.ConnectError(f"No validated IP addresses available for {host!r}")
            last_exc: Exception | None = None
            for ip_str in ips:
                try:
                    return self._connect_ip_literal(ip_str, port, timeout, local_address, socket_options)
                except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                    last_exc = exc
            assert last_exc is not None
            raise last_exc
        if self._strict_pinning:
            raise httpcore.ConnectError(f"Refusing unpinned TCP connection to {host!r}")
        return super().connect_tcp(
            host,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


class _PinnedHTTPTransport(httpx.HTTPTransport):
    """HTTPTransport backed by a pinned-IP httpcore.ConnectionPool with trust_env=False."""

    def __init__(self, network_backend: _PinnedNetworkBackend) -> None:
        ssl_context = httpx.create_ssl_context(verify=True, trust_env=False)
        self._pool = httpcore.ConnectionPool(
            ssl_context=ssl_context,
            max_connections=4,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            network_backend=network_backend,
        )


def stream_download(
    url: str,
    dest_path: Path,
    auth: tuple[str, str] | None = None,
    headers: dict[str, str] | None = None,
    max_bytes: int | None = None,
    *,
    allow_private: bool = False,
    total_timeout: float | None = None,
    read_timeout: float | None = None,
    connect_timeout: float | None = None,
) -> Path:
    curr_url, curr_ips = _validate_http_url_with_ips(url, allow_private=allow_private)
    limit = max_bytes if max_bytes is not None else MAX_DOWNLOAD_BYTES
    eff_total = total_timeout if total_timeout is not None else DOWNLOAD_TOTAL_TIMEOUT_SEC
    eff_read = read_timeout if read_timeout is not None else DOWNLOAD_READ_TIMEOUT_SEC
    eff_connect = connect_timeout if connect_timeout is not None else DOWNLOAD_CONNECT_TIMEOUT_SEC

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    orig_origin = _origin_key(curr_url)
    prev_origin = orig_origin
    curr_auth = auth
    curr_headers = dict(headers or {})

    backend = _PinnedNetworkBackend(allow_private=allow_private)
    backend.replace_pinned(urlparse(curr_url).hostname or "", curr_ips)
    transport = _PinnedHTTPTransport(backend)

    client_timeout = httpx.Timeout(
        connect=min(eff_connect, eff_total),
        read=min(eff_read, eff_total),
        write=min(eff_read, eff_total),
        pool=min(eff_connect, eff_total),
    )
    deadline = time.monotonic() + eff_total

    with httpx.Client(
        follow_redirects=False,
        trust_env=False,
        timeout=client_timeout,
        transport=transport,
    ) as client:
        for hop in range(MAX_REDIRECTS + 1):
            if time.monotonic() >= deadline:
                raise ValueError(f"Download exceeded total timeout of {eff_total:g}s.")

            with client.stream("GET", curr_url, auth=curr_auth, headers=curr_headers) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    if hop >= MAX_REDIRECTS:
                        raise ValueError("Too many redirects while downloading dataset.")
                    loc = resp.headers.get("location")
                    if not loc:
                        raise ValueError("Redirect response missing Location header.")
                    next_url = urljoin(curr_url, loc)
                    curr_url, next_ips = _validate_http_url_with_ips(next_url, allow_private=allow_private)
                    next_origin = _origin_key(curr_url)
                    if (
                        next_origin != orig_origin
                        or next_origin != prev_origin
                        or (prev_origin[0] == "https" and next_origin[0] == "http")
                    ):
                        # Never forward credentials/cookies across origin changes or HTTPS->HTTP downgrades
                        curr_auth = None
                        curr_headers = _strip_sensitive_headers(curr_headers)
                    prev_origin = next_origin
                    backend.replace_pinned(urlparse(curr_url).hostname or "", next_ips)
                    continue

                resp.raise_for_status()
                cl = resp.headers.get("content-length")
                if cl and cl.isdigit() and int(cl) > limit:
                    raise ValueError(f"Download exceeds size limit of {limit} bytes.")
                downloaded = 0
                try:
                    with dest_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                            if time.monotonic() >= deadline:
                                raise ValueError(f"Download exceeded total timeout of {eff_total:g}s.")
                            downloaded += len(chunk)
                            if downloaded > limit:
                                raise ValueError(f"Download exceeded size limit of {limit} bytes.")
                            fh.write(chunk)
                except BaseException:
                    dest_path.unlink(missing_ok=True)
                    raise
                chmod_private_file(dest_path)
                return dest_path

    raise ValueError("Download failed after following redirects.")


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_files: int = 50_000,
    max_uncompressed_bytes: int = 512 * 1024 * 1024,
    max_ratio: float = 50.0,
) -> list[str]:
    ensure_private_dir(dest_dir)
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
                ensure_private_dir(target)
                continue
            ensure_private_dir(target.parent)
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
            chmod_private_file(target)
            extracted.append(info.filename)

    return extracted
