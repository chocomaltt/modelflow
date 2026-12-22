from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import signal
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mfcore.exports import is_valid_export_spec
from mfcore.graph import validate_graph
from mfcore.jobspec import write_job_dir
from mfcore.schemas import DatasetMeta, Graph, ValidationResult

from ..config import (
    BACKEND_DIR,
    DATASETS_DIR,
    DEBUG,
    EXPORT_TIMEOUT_SEC,
    JOBS_DIR,
    MAX_QUEUED_JOBS,
    TF_PYTHON,
    TORCH_PYTHON,
    TRAIN_TIMEOUT_SEC,
    chmod_private_file,
    ensure_data_subdir,
)
from ..datasets.registry import dataset_dir

MAX_STORED_EVENTS = 2000
MAX_WS_QUEUE = 256
SUBPROCESS_STREAM_LIMIT = 4 * 1024 * 1024

_WORKER_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "PYTHONPATH",
    "PYTHONUNBUFFERED",
    "LD_LIBRARY_PATH",
    "TMPDIR",
    "TEMP",
    "TMP",
    "TF_CPP_MIN_LOG_LEVEL",
    "VIRTUAL_ENV",
    "MODELFLOW_DATA_DIR",
)
_WORKER_ENV_PREFIXES = ("CUDA_", "NVIDIA_", "CUDNN_", "TF_", "XLA_", "OMP_", "MKL_")


def _discover_venv_nvidia_lib_dirs(python_bin: str | Path | None) -> list[str]:
    """Discover resolved nvidia/*/lib directories inside a Linux runtime venv's site-packages."""
    if not python_bin or not sys.platform.startswith("linux"):
        return []
    raw = os.fspath(python_bin)
    if not raw:
        return []
    if os.sep not in raw and (os.altsep is None or os.altsep not in raw):
        resolved_which = shutil.which(raw)
        if not resolved_which:
            return []
        raw = resolved_which
    py_path = Path(os.path.abspath(raw))
    bin_dir = py_path.parent
    if bin_dir.name != "bin":
        return []
    try:
        venv_root = bin_dir.parent.resolve()
    except (OSError, ValueError):
        return []
    if not venv_root.is_dir() or venv_root == venv_root.parent:
        return []

    found: list[str] = []
    seen: set[str] = set()
    for lib_name in ("lib", "lib64"):
        lib_base = venv_root / lib_name
        if not lib_base.is_dir():
            continue
        try:
            candidates = sorted(lib_base.glob("python*/site-packages/nvidia/*/lib"))
        except OSError:
            continue
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
            except (OSError, ValueError):
                continue
            if not resolved.is_dir():
                continue
            if resolved == venv_root or not resolved.is_relative_to(venv_root):
                continue
            resolved_str = str(resolved)
            if (
                os.pathsep in resolved_str
                or "\x00" in resolved_str
                or "\n" in resolved_str
                or "\r" in resolved_str
            ):
                continue
            if resolved_str not in seen:
                seen.add(resolved_str)
                found.append(resolved_str)
    found.sort()
    return found


def build_worker_env(
    extra: dict[str, str] | None = None,
    python_bin: str | Path | None = None,
) -> dict[str, str]:
    """Return a minimal allowlisted environment for runtime subprocesses (no API keys/secrets)."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in _WORKER_ENV_ALLOWLIST or k.startswith(_WORKER_ENV_PREFIXES):
            env[k] = v
    env["PYTHONPATH"] = str(BACKEND_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    nvidia_lib_dirs = _discover_venv_nvidia_lib_dirs(python_bin)
    if nvidia_lib_dirs:
        merged: list[str] = []
        seen: set[str] = set()
        for entry in nvidia_lib_dirs:
            if entry not in seen:
                seen.add(entry)
                merged.append(entry)
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        if existing_ld:
            for raw_entry in existing_ld.split(os.pathsep):
                if not raw_entry:
                    continue
                try:
                    canonical = str(Path(raw_entry).resolve())
                except (OSError, ValueError):
                    canonical = raw_entry
                if raw_entry in seen or canonical in seen:
                    continue
                seen.add(raw_entry)
                seen.add(canonical)
                merged.append(raw_entry)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(merged)
    if extra:
        env.update(extra)
    return env


@dataclass
class JobRecord:
    id: str
    status: str  # queued | running | done | stopped | error
    framework: str
    created_at: str
    job_dir: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue] = field(default_factory=set)
    stop_requested: bool = False
    export_stop_requested: bool = False
    process: asyncio.subprocess.Process | None = None
    error: str | None = None
    export_in_progress: bool = False
    pending_exports: set[tuple[str, str]] = field(default_factory=set)
    _escalate_task: asyncio.Task | None = None


class ValidationFailedError(ValueError):
    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        super().__init__("Graph validation failed")


class QueueFullError(RuntimeError):
    pass


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_sanitize_json_value(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    chmod_private_file(tmp)
    os.replace(tmp, path)


def _baseline_filename(framework: str) -> str:
    return "model.keras" if framework == "tensorflow" else "model_state.pt"


def load_dataset_meta(ds_id: str | None) -> tuple[DatasetMeta | None, Path | None]:
    if not ds_id:
        return None, None
    try:
        ds_dir = dataset_dir(ds_id)
    except ValueError:
        return None, None
    # Guard against monkeypatched DATASETS_DIR in tests while keeping strict containment
    if not ds_dir.resolve().is_relative_to(DATASETS_DIR.resolve()):
        return None, None
    meta_p = ds_dir / "meta.json"
    npz_p = ds_dir / "prepared.npz"
    if not meta_p.exists() or not npz_p.exists():
        return None, None
    meta = DatasetMeta.model_validate_json(meta_p.read_text(encoding="utf-8"))
    return meta, npz_p


class JobManager:
    def __init__(
        self,
        tf_python: str | None = None,
        torch_python: str | None = None,
        export_timeout_sec: float | None = None,
        train_timeout_sec: float | None = None,
        max_queued_jobs: int | None = None,
    ) -> None:
        self.tf_python = tf_python or TF_PYTHON
        self.torch_python = torch_python or TORCH_PYTHON
        self._export_timeout_sec = export_timeout_sec
        self._train_timeout_sec = train_timeout_sec
        eff_max = max_queued_jobs if max_queued_jobs is not None else MAX_QUEUED_JOBS
        self.max_queued_jobs = max(1, int(eff_max))
        self.capabilities: dict[str, dict[str, Any]] = {}
        self._cap_task: asyncio.Task | None = None
        self.jobs: dict[str, JobRecord] = {}
        self._queue: asyncio.Queue[tuple[str, dict[str, Any] | None]] = asyncio.Queue(
            maxsize=self.max_queued_jobs
        )
        self._worker_task: asyncio.Task | None = None

    @staticmethod
    def _signal_process(proc: asyncio.subprocess.Process, sig: int) -> None:
        if proc.returncode is not None:
            return
        try:
            if os.name == "posix" and proc.pid:
                os.killpg(proc.pid, sig)
                return
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            pass

    async def _terminate_and_reap(
        self,
        proc: asyncio.subprocess.Process,
        grace_sec: float = 5.0,
    ) -> int:
        if proc.returncode is None:
            self._signal_process(proc, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=grace_sec)
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    self._signal_process(proc, signal.SIGKILL)
                    try:
                        await proc.wait()
                    except Exception:
                        pass
            except Exception:
                pass
        return proc.returncode if proc.returncode is not None else -1

    def _effective_timeout(self, is_export: bool) -> float | None:
        raw = (
            self._export_timeout_sec if self._export_timeout_sec is not None else EXPORT_TIMEOUT_SEC
        ) if is_export else (
            self._train_timeout_sec if self._train_timeout_sec is not None else TRAIN_TIMEOUT_SEC
        )
        return raw if raw is not None and raw > 0 else None

    def _persist_status(self, rec: JobRecord) -> None:
        try:
            _atomic_write_json(
                rec.job_dir / "status.json",
                {
                    "id": rec.id,
                    "status": rec.status,
                    "framework": rec.framework,
                    "created_at": rec.created_at,
                    "error": rec.error,
                },
            )
        except Exception:
            pass

    def _rehydrate_jobs(self) -> None:
        if not JOBS_DIR.exists():
            return
        for p in sorted(JOBS_DIR.iterdir()):
            if not p.is_dir() or p.name in self.jobs:
                continue
            job_json = p / "job.json"
            if not job_json.exists():
                continue
            try:
                job_data = json.loads(job_json.read_text(encoding="utf-8"))
                framework = str(job_data.get("framework", "tensorflow"))
                stat = p.stat()
                created_at = datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat()
                error: str | None = None
                status_file = p / "status.json"
                if status_file.exists():
                    sdata = json.loads(status_file.read_text(encoding="utf-8"))
                    status = str(sdata.get("status", "stopped"))
                    if status in ("queued", "running"):
                        status = "stopped"
                    framework = str(sdata.get("framework", framework))
                    created_at = str(sdata.get("created_at", created_at))
                    error = sdata.get("error")
                else:
                    base_ok = (p / _baseline_filename(framework)).exists()
                    eval_ok = (p / "eval.json").exists()
                    status = "done" if (base_ok and eval_ok) else "stopped"
                self.jobs[p.name] = JobRecord(
                    id=p.name,
                    status=status,
                    framework=framework,
                    created_at=created_at,
                    job_dir=p,
                    error=error,
                )
            except Exception:
                continue

    async def start(self) -> None:
        ensure_data_subdir(JOBS_DIR)
        self._rehydrate_jobs()
        self._cap_task = asyncio.create_task(self.probe_capabilities())
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        if self._cap_task and not self._cap_task.done():
            self._cap_task.cancel()
            try:
                await self._cap_task
            except asyncio.CancelledError:
                pass
        # Terminate any active training/export subprocesses so GPU VRAM isn't orphaned
        for rec in list(self.jobs.values()):
            if rec._escalate_task is not None and not rec._escalate_task.done():
                rec._escalate_task.cancel()
                try:
                    await rec._escalate_task
                except asyncio.CancelledError:
                    pass
                rec._escalate_task = None
            proc = rec.process
            if proc is not None and proc.returncode is None:
                await self._terminate_and_reap(proc, grace_sec=5.0)
                if rec.status == "running":
                    rec.status = "stopped"
                    self._persist_status(rec)

    async def probe_capabilities(self) -> dict[str, dict[str, Any]]:
        async def _probe_one(fw: str, py_bin: str) -> tuple[str, dict[str, Any]]:
            if not Path(py_bin).exists():
                return fw, {
                    "available": False,
                    "version": None,
                    "gpus": [],
                    "formats": {},
                    "error": f"Interpreter not found at {py_bin}",
                }
            env = build_worker_env(python_bin=py_bin)
            try:
                proc = await asyncio.create_subprocess_exec(
                    py_bin,
                    "-m",
                    "runtime.capabilities",
                    "--framework",
                    fw,
                    cwd=str(BACKEND_DIR),
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
                text = stdout.decode("utf-8", errors="replace").strip()
                last_json = next((ln for ln in reversed(text.splitlines()) if ln.strip().startswith("{")), "")
                if proc.returncode == 0 and last_json:
                    return fw, json.loads(last_json)
                return fw, {
                    "available": False,
                    "version": None,
                    "gpus": [],
                    "formats": {},
                    "error": stderr.decode("utf-8", errors="replace")[-500:] or f"Exit {proc.returncode}",
                }
            except Exception as exc:
                return fw, {
                    "available": False,
                    "version": None,
                    "gpus": [],
                    "formats": {},
                    "error": str(exc),
                }

        results = await asyncio.gather(
            _probe_one("tensorflow", self.tf_python),
            _probe_one("pytorch", self.torch_python),
        )
        self.capabilities = dict(results)
        return self.capabilities

    async def ensure_capabilities(self) -> dict[str, dict[str, Any]]:
        if self.capabilities:
            return self.capabilities
        if self._cap_task is not None:
            await self._cap_task
            return self.capabilities
        return await self.probe_capabilities()

    def _emit(self, rec: JobRecord, event: dict[str, Any]) -> None:
        event = _sanitize_json_value(event)
        rec.events.append(event)
        if len(rec.events) > MAX_STORED_EVENTS:
            # Drop oldest 'batch' event first so status/epoch/export/done/error are preserved
            drop_idx = next((i for i, e in enumerate(rec.events) if e.get("type") == "batch"), None)
            if drop_idx is None:
                drop_idx = next((i for i, e in enumerate(rec.events) if e.get("type") == "log"), None)
            if drop_idx is not None:
                rec.events.pop(drop_idx)
            else:
                rec.events.pop(0)
        for q in list(rec.subscribers):
            if q.full():
                # Skip excess batch events rather than failing/blocking; otherwise drop oldest
                if event.get("type") == "batch":
                    continue
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    async def submit_job(self, graph: Graph) -> JobRecord:
        caps = await self.ensure_capabilities()
        ds_node = next((n for n in graph.nodes if n.type == "Dataset"), None)
        ds_id = str(ds_node.params.get("dataset_id", "")) if ds_node else ""
        meta, npz_path = load_dataset_meta(ds_id)
        val = validate_graph(graph, meta, caps)
        if not val.valid or meta is None or npz_path is None:
            raise ValidationFailedError(val)

        if self._queue.full():
            raise QueueFullError(f"Job queue is full (max {self.max_queued_jobs} queued jobs). Try again later.")

        ensure_data_subdir(JOBS_DIR)
        while True:
            job_id = f"job_{uuid.uuid4().hex[:8]}"
            job_dir = JOBS_DIR / job_id
            if not job_dir.exists() and job_id not in self.jobs:
                break
        write_job_dir(job_dir, graph, meta, npz_path, caps)

        trainer = next(n for n in graph.nodes if n.type == "Trainer")
        framework = str(trainer.params.get("framework", "tensorflow"))

        rec = JobRecord(
            id=job_id,
            status="queued",
            framework=framework,
            created_at=datetime.now(timezone.utc).isoformat(),
            job_dir=job_dir,
        )
        self.jobs[job_id] = rec
        self._persist_status(rec)
        self._emit(rec, {"type": "status", "status": "queued", "message": "Job queued."})
        try:
            self._queue.put_nowait((job_id, None))
        except asyncio.QueueFull as exc:
            self.jobs.pop(job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)
            raise QueueFullError(
                f"Job queue is full (max {self.max_queued_jobs} queued jobs). Try again later."
            ) from exc
        return rec

    async def submit_export(self, job_id: str, spec: dict[str, Any]) -> None:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")
        if rec.status not in ("done", "stopped"):
            raise ValueError(f"Job {job_id!r} must be finished before adding an export (status={rec.status}).")
        base_ok = (rec.job_dir / _baseline_filename(rec.framework)).exists()
        eval_ok = (rec.job_dir / "eval.json").exists()
        if not (base_ok and eval_ok):
            raise ValueError(
                f"Job {job_id!r} does not have saved baseline weights and eval.json required for export."
            )
        caps = await self.ensure_capabilities()
        fmt = str(spec.get("format", ""))
        quant = str(spec.get("quantization", "none"))
        ok, msg = is_valid_export_spec(
            rec.framework,
            fmt,
            quant,
            caps,
        )
        if not ok:
            raise ValueError(msg or "Invalid export specification")
        key = (fmt, quant)
        if key in rec.pending_exports:
            raise ValueError(f"Export {fmt} ({quant}) is already queued or running for job {job_id!r}.")
        if self._queue.full():
            raise QueueFullError(f"Job queue is full (max {self.max_queued_jobs} queued jobs). Try again later.")
        rec.pending_exports.add(key)
        try:
            self._queue.put_nowait((job_id, spec))
        except asyncio.QueueFull as exc:
            rec.pending_exports.discard(key)
            raise QueueFullError(
                f"Job queue is full (max {self.max_queued_jobs} queued jobs). Try again later."
            ) from exc

    async def stop_job(self, job_id: str) -> JobRecord:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")
        if rec.status == "queued":
            rec.stop_requested = True
            rec.status = "stopped"
            self._persist_status(rec)
            self._emit(rec, {"type": "status", "status": "stopped", "message": "Queued job cancelled."})
            return rec
        if rec.status == "running":
            rec.stop_requested = True
            try:
                stop_p = rec.job_dir / "STOP"
                stop_p.write_text("stop", encoding="utf-8")
                chmod_private_file(stop_p)
            except OSError:
                pass
            self._emit(rec, {"type": "log", "message": "Stop signal sent to training worker."})
            if rec._escalate_task is None or rec._escalate_task.done():
                rec._escalate_task = asyncio.create_task(self._escalate_stop(rec))
            return rec
        if rec.export_in_progress:
            rec.export_stop_requested = True
            self._emit(rec, {"type": "log", "message": "Stop signal sent to export worker."})
            proc = rec.process
            if proc is not None and proc.returncode is None:
                self._signal_process(proc, signal.SIGTERM)
            if rec._escalate_task is None or rec._escalate_task.done():
                timeout_sec = self._effective_timeout(is_export=True)
                grace = min(5.0, max(0.5, timeout_sec)) if timeout_sec is not None else 5.0
                rec._escalate_task = asyncio.create_task(self._escalate_export_stop(rec, grace_sec=grace))
            return rec
        # Idle finished job: do not mutate stop_requested
        return rec

    async def _escalate_stop(self, rec: JobRecord) -> None:
        proc = rec.process
        if proc is None:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=20.0)
            return
        except asyncio.TimeoutError:
            pass
        if proc.returncode is None:
            self._signal_process(proc, signal.SIGTERM)
            self._emit(rec, {"type": "log", "message": "Sent SIGTERM to training worker."})
            try:
                await asyncio.wait_for(proc.wait(), timeout=30.0)
                return
            except asyncio.TimeoutError:
                pass
        if proc.returncode is None:
            self._signal_process(proc, signal.SIGKILL)
            self._emit(rec, {"type": "log", "message": "Force killed training worker."})

    async def _escalate_export_stop(self, rec: JobRecord, grace_sec: float = 5.0) -> None:
        proc = rec.process
        if proc is None or proc.returncode is not None:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=grace_sec)
            return
        except asyncio.TimeoutError:
            pass
        if proc.returncode is None:
            self._signal_process(proc, signal.SIGKILL)
            self._emit(rec, {"type": "log", "message": "Force killed export worker."})

    def subscribe(self, job_id: str) -> tuple[list[dict[str, Any]], asyncio.Queue]:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")
        q: asyncio.Queue = asyncio.Queue(maxsize=MAX_WS_QUEUE)
        snapshot = list(rec.events)
        rec.subscribers.add(q)
        return snapshot, q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        rec = self.jobs.get(job_id)
        if rec is not None:
            rec.subscribers.discard(q)

    async def _worker_loop(self) -> None:
        while True:
            job_id, export_spec = await self._queue.get()
            try:
                rec = self.jobs.get(job_id)
                if rec is None:
                    continue
                if rec.stop_requested and export_spec is None:
                    continue
                await self._run_subprocess(rec, export_spec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                rec = self.jobs.get(job_id)
                if rec:
                    if export_spec is None:
                        rec.status = "error"
                        rec.error = str(exc)
                        self._persist_status(rec)
                        self._emit(rec, {"type": "error", "message": str(exc), "traceback": ""})
                    else:
                        rec.export_in_progress = False
                        key = (str(export_spec.get("format", "")), str(export_spec.get("quantization", "none")))
                        rec.pending_exports.discard(key)
                        self._emit(
                            rec,
                            {
                                "type": "export",
                                "result": {
                                    "format": str(export_spec.get("format", "")),
                                    "quantization": str(export_spec.get("quantization", "none")),
                                    "file": "",
                                    "size_bytes": 0,
                                    "baseline_size_bytes": 0,
                                    "metric_name": None,
                                    "metric_value": None,
                                    "baseline_metric_value": None,
                                    "warnings": [f"Export failed: {exc}"],
                                    "error": str(exc),
                                },
                            },
                        )
            finally:
                self._queue.task_done()

    async def _read_stream_lines(self, stream: asyncio.StreamReader, on_line) -> None:
        buf = bytearray()
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                if buf:
                    on_line(buf.decode("utf-8", errors="replace").strip("\r\n"))
                break
            buf.extend(chunk)
            # Split on both \n and \r so progress bars don't blow line limits
            while True:
                idx_n = buf.find(b"\n")
                idx_r = buf.find(b"\r")
                if idx_n == -1 and idx_r == -1:
                    break
                if idx_n != -1 and (idx_r == -1 or idx_n < idx_r):
                    line_bytes = bytes(buf[:idx_n])
                    del buf[: idx_n + 1]
                else:
                    line_bytes = bytes(buf[:idx_r])
                    skip = 2 if (idx_r + 1 < len(buf) and buf[idx_r + 1 : idx_r + 2] == b"\n") else 1
                    del buf[: idx_r + skip]
                text = line_bytes.decode("utf-8", errors="replace")
                if text:
                    on_line(text)
            if len(buf) > SUBPROCESS_STREAM_LIMIT:
                text = buf.decode("utf-8", errors="replace")
                buf.clear()
                on_line(text)

    async def _run_subprocess(self, rec: JobRecord, export_spec: dict[str, Any] | None) -> None:
        is_export = export_spec is not None
        export_key = (
            (str(export_spec.get("format", "")), str(export_spec.get("quantization", "none")))
            if export_spec is not None
            else None
        )
        timeout_sec = self._effective_timeout(is_export=is_export)
        py_bin = self.tf_python if rec.framework == "tensorflow" else self.torch_python
        cmd = [py_bin, "-m", "runtime.run_job", str(rec.job_dir)]
        if export_spec is not None:
            cmd.extend(["--export-only", json.dumps(export_spec)])
            rec.export_in_progress = True
            rec.export_stop_requested = False
        else:
            rec.status = "running"
            self._persist_status(rec)

        env = build_worker_env(python_bin=py_bin)
        timed_out = False
        export_cancelled = False
        rc = -1
        proc: asyncio.subprocess.Process | None = None
        stdout_task: asyncio.Task | None = None
        stderr_task: asyncio.Task | None = None

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(BACKEND_DIR),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=SUBPROCESS_STREAM_LIMIT,
                start_new_session=(os.name == "posix"),
            )
            rec.process = proc

            if is_export and rec.export_stop_requested:
                self._signal_process(proc, signal.SIGTERM)
                grace = min(5.0, max(0.5, timeout_sec)) if timeout_sec is not None else 5.0
                if rec._escalate_task is None or rec._escalate_task.done():
                    rec._escalate_task = asyncio.create_task(self._escalate_export_stop(rec, grace_sec=grace))

            def _handle_stdout_line(line: str) -> None:
                if not line:
                    return
                if line.startswith("{"):
                    try:
                        ev = _sanitize_json_value(json.loads(line))
                        if not isinstance(ev, dict):
                            self._emit(rec, {"type": "log", "message": line})
                            return
                        etype = ev.get("type")
                        if not is_export:
                            if etype == "status" and ev.get("status") in ("running", "done", "stopped", "error"):
                                rec.status = ev["status"]
                                self._persist_status(rec)
                            elif etype == "done":
                                if rec.stop_requested:
                                    rec.status = "stopped"
                                    self._persist_status(rec)
                                elif rec.status != "error":
                                    rec.status = "done"
                                    self._persist_status(rec)
                            elif etype == "error":
                                rec.status = "error"
                                rec.error = ev.get("message")
                                self._persist_status(rec)
                        elif etype == "error":
                            # Do not overwrite finished parent job status on failed export
                            safe_ev = dict(ev)
                            if not DEBUG:
                                safe_ev["traceback"] = ""
                            self._emit(rec, {**safe_ev, "scope": "export"})
                            return
                        if etype == "error" and not DEBUG:
                            ev = {**ev, "traceback": ""}
                        self._emit(rec, ev)
                        return
                    except json.JSONDecodeError:
                        pass
                self._emit(rec, {"type": "log", "message": line})

            def _handle_stderr_line(line: str) -> None:
                if line:
                    self._emit(rec, {"type": "log", "message": line})

            assert proc.stdout is not None and proc.stderr is not None
            stdout_task = asyncio.create_task(self._read_stream_lines(proc.stdout, _handle_stdout_line))
            stderr_task = asyncio.create_task(self._read_stream_lines(proc.stderr, _handle_stderr_line))

            async def _await_io_and_exit() -> int:
                assert stdout_task is not None and stderr_task is not None and proc is not None
                await asyncio.gather(stdout_task, stderr_task)
                return await proc.wait()

            try:
                if timeout_sec is not None:
                    rc = await asyncio.wait_for(_await_io_and_exit(), timeout=timeout_sec)
                else:
                    rc = await _await_io_and_exit()
            except asyncio.TimeoutError:
                timed_out = True
                grace = min(5.0, max(0.5, timeout_sec / 2.0)) if timeout_sec is not None else 5.0
                rc = await self._terminate_and_reap(proc, grace_sec=grace)
                for t in (stdout_task, stderr_task):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            except asyncio.CancelledError:
                await self._terminate_and_reap(proc, grace_sec=2.0)
                for t in (stdout_task, stderr_task):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
                raise
        finally:
            export_cancelled = rec.export_stop_requested
            rec.process = None
            if rec._escalate_task is not None and not rec._escalate_task.done():
                rec._escalate_task.cancel()
                try:
                    await rec._escalate_task
                except asyncio.CancelledError:
                    pass
            rec._escalate_task = None
            if is_export:
                rec.export_in_progress = False
                rec.export_stop_requested = False
                if export_key is not None:
                    rec.pending_exports.discard(export_key)

        if is_export:
            if export_spec is not None and (timed_out or rc != 0):
                if timed_out:
                    err_msg = f"Export timed out after {timeout_sec:g}s"
                elif export_cancelled:
                    err_msg = "Export cancelled by user."
                else:
                    err_msg = f"Export worker exited with code {rc}"
                if timed_out or export_cancelled:
                    self._emit(rec, {"type": "error", "scope": "export", "message": err_msg, "traceback": ""})
                self._emit(
                    rec,
                    {
                        "type": "export",
                        "result": {
                            "format": str(export_spec.get("format", "")),
                            "quantization": str(export_spec.get("quantization", "none")),
                            "file": "",
                            "size_bytes": 0,
                            "baseline_size_bytes": 0,
                            "metric_name": None,
                            "metric_value": None,
                            "baseline_metric_value": None,
                            "warnings": [err_msg],
                            "error": err_msg,
                        },
                    },
                )
            return

        if timed_out:
            rec.status = "error"
            rec.error = f"Training timed out after {timeout_sec:g}s"
            self._persist_status(rec)
            self._emit(rec, {"type": "error", "message": rec.error, "traceback": ""})
        elif rec.stop_requested:
            if rec.status != "stopped":
                rec.status = "stopped"
                self._persist_status(rec)
            self._emit(rec, {"type": "status", "status": "stopped", "message": "Job stopped."})
        elif rc == 0:
            if rec.status != "error":
                if rec.status != "done":
                    rec.status = "done"
                    self._persist_status(rec)
                self._emit(rec, {"type": "status", "status": "done", "message": "Job completed."})
        else:
            if rec.status != "error":
                rec.status = "error"
                rec.error = f"Worker exited with code {rc}"
                self._persist_status(rec)
                self._emit(rec, {"type": "error", "message": rec.error, "traceback": ""})

    def get_job_details(self, job_id: str) -> dict[str, Any]:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")

        def _read_json(name: str, default: Any = None) -> Any:
            p = rec.job_dir / name
            if not p.exists():
                return default
            try:
                return _sanitize_json_value(json.loads(p.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                return default

        def _read_text(name: str) -> str | None:
            p = rec.job_dir / name
            return p.read_text(encoding="utf-8") if p.exists() else None

        return {
            "id": rec.id,
            "status": rec.status,
            "framework": rec.framework,
            "created_at": rec.created_at,
            "error": rec.error,
            "eval": _read_json("eval.json"),
            "history": _read_json("history.json"),
            "exports": _read_json("exports.json", []),
            "graph": _read_json("graph.json"),
            "meta": _read_json("meta.json"),
            "code": {
                "train_py": _read_text("train.py"),
                "model_def_py": _read_text("model_def.py"),
            },
        }

    def allowed_file_path(self, job_id: str, filename: str) -> Path:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise PermissionError("Invalid filename")

        allowed = {
            "model_def.py",
            "train.py",
            "mf_torch_layers.py",
            "history.json",
            "eval.json",
            "exports.json",
            "graph.json",
            "meta.json",
            "bundle.zip",
            "model.keras",
            "model_state.pt",
            "vocab.json",
            "README_BUNDLE.txt",
        }
        exp_p = rec.job_dir / "exports.json"
        if exp_p.exists():
            try:
                items = json.loads(exp_p.read_text(encoding="utf-8"))
                for item in items:
                    if item.get("file") and not item.get("error"):
                        allowed.add(str(item["file"]))
            except json.JSONDecodeError:
                pass

        if filename not in allowed:
            raise PermissionError(f"File {filename!r} is not in allowed job outputs")
        target = (rec.job_dir / filename).resolve()
        if not target.is_relative_to(rec.job_dir.resolve()) or not target.exists():
            raise FileNotFoundError(f"File {filename!r} not found")
        return target
