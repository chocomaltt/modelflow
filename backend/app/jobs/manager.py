from __future__ import annotations

import asyncio
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mfcore.exports import is_valid_export_spec
from mfcore.graph import validate_graph
from mfcore.jobspec import write_job_dir
from mfcore.schemas import DatasetMeta, Graph, ValidationResult

from ..config import BACKEND_DIR, DATASETS_DIR, JOBS_DIR, TF_PYTHON, TORCH_PYTHON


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
    process: asyncio.subprocess.Process | None = None
    error: str | None = None


class ValidationFailedError(ValueError):
    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        super().__init__("Graph validation failed")


def load_dataset_meta(ds_id: str | None) -> tuple[DatasetMeta | None, Path | None]:
    if not ds_id:
        return None, None
    ds_dir = DATASETS_DIR / ds_id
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
    ) -> None:
        self.tf_python = tf_python or TF_PYTHON
        self.torch_python = torch_python or TORCH_PYTHON
        self.capabilities: dict[str, dict[str, Any]] = {}
        self._cap_task: asyncio.Task | None = None
        self.jobs: dict[str, JobRecord] = {}
        self._queue: asyncio.Queue[tuple[str, dict[str, Any] | None]] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None

    async def start(self) -> None:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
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
            env = {**os.environ, "PYTHONPATH": str(BACKEND_DIR)}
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
        rec.events.append(event)
        for q in list(rec.subscribers):
            q.put_nowait(event)

    async def submit_job(self, graph: Graph) -> JobRecord:
        caps = await self.ensure_capabilities()
        ds_node = next((n for n in graph.nodes if n.type == "Dataset"), None)
        ds_id = str(ds_node.params.get("dataset_id", "")) if ds_node else ""
        meta, npz_path = load_dataset_meta(ds_id)
        val = validate_graph(graph, meta, caps)
        if not val.valid or meta is None or npz_path is None:
            raise ValidationFailedError(val)

        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job_dir = JOBS_DIR / job_id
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
        self._emit(rec, {"type": "status", "status": "queued", "message": "Job queued."})
        await self._queue.put((job_id, None))
        return rec

    async def submit_export(self, job_id: str, spec: dict[str, Any]) -> None:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")
        if rec.status not in ("done", "stopped"):
            raise ValueError(f"Job {job_id!r} must be finished before adding an export (status={rec.status}).")
        caps = await self.ensure_capabilities()
        ok, msg = is_valid_export_spec(
            rec.framework,
            str(spec.get("format", "")),
            str(spec.get("quantization", "none")),
            caps,
        )
        if not ok:
            raise ValueError(msg or "Invalid export specification")
        await self._queue.put((job_id, spec))

    async def stop_job(self, job_id: str) -> JobRecord:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")
        rec.stop_requested = True
        if rec.status == "queued":
            rec.status = "stopped"
            self._emit(rec, {"type": "status", "status": "stopped", "message": "Queued job cancelled."})
            return rec
        if rec.status == "running":
            (rec.job_dir / "STOP").write_text("stop", encoding="utf-8")
            self._emit(rec, {"type": "log", "message": "Stop signal sent to training worker."})
            asyncio.create_task(self._escalate_stop(rec))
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
            proc.terminate()
            self._emit(rec, {"type": "log", "message": "Sent SIGTERM to training worker."})
            try:
                await asyncio.wait_for(proc.wait(), timeout=30.0)
                return
            except asyncio.TimeoutError:
                pass
        if proc.returncode is None:
            proc.kill()
            self._emit(rec, {"type": "log", "message": "Force killed training worker."})

    def subscribe(self, job_id: str) -> tuple[list[dict[str, Any]], asyncio.Queue]:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")
        q: asyncio.Queue = asyncio.Queue()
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
                    rec.status = "error"
                    rec.error = str(exc)
                    self._emit(rec, {"type": "error", "message": str(exc), "traceback": ""})
            finally:
                self._queue.task_done()

    async def _run_subprocess(self, rec: JobRecord, export_spec: dict[str, Any] | None) -> None:
        py_bin = self.tf_python if rec.framework == "tensorflow" else self.torch_python
        cmd = [py_bin, "-m", "runtime.run_job", str(rec.job_dir)]
        if export_spec is not None:
            cmd.extend(["--export-only", json.dumps(export_spec)])
        else:
            rec.status = "running"

        env = {**os.environ, "PYTHONPATH": str(BACKEND_DIR), "PYTHONUNBUFFERED": "1"}
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(BACKEND_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        rec.process = proc

        async def _read_stdout() -> None:
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        ev = json.loads(line)
                        etype = ev.get("type")
                        if etype == "status" and ev.get("status") in ("running", "done", "stopped", "error"):
                            rec.status = ev["status"]
                        elif etype == "error":
                            rec.status = "error"
                            rec.error = ev.get("message")
                        self._emit(rec, ev)
                        continue
                    except json.JSONDecodeError:
                        pass
                self._emit(rec, {"type": "log", "message": line})

        async def _read_stderr() -> None:
            assert proc.stderr is not None
            while True:
                raw = await proc.stderr.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._emit(rec, {"type": "log", "message": line})

        await asyncio.gather(_read_stdout(), _read_stderr())
        rc = await proc.wait()
        rec.process = None

        if rec.stop_requested and export_spec is None:
            rec.status = "stopped"
            self._emit(rec, {"type": "status", "status": "stopped", "message": "Job stopped."})
        elif rc == 0:
            if rec.status != "error":
                rec.status = "done"
                if export_spec is None:
                    self._emit(rec, {"type": "status", "status": "done", "message": "Job completed."})
        else:
            if rec.status != "error":
                rec.status = "error"
                rec.error = f"Worker exited with code {rc}"
                self._emit(rec, {"type": "error", "message": rec.error, "traceback": ""})

    def get_job_details(self, job_id: str) -> dict[str, Any]:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise FileNotFoundError(f"Job {job_id!r} not found")

        def _read_json(name: str, default: Any = None) -> Any:
            p = rec.job_dir / name
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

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
        }
        exp_p = rec.job_dir / "exports.json"
        if exp_p.exists():
            for item in json.loads(exp_p.read_text(encoding="utf-8")):
                if item.get("file"):
                    allowed.add(str(item["file"]))

        if filename not in allowed:
            raise PermissionError(f"File {filename!r} is not in allowed job outputs")
        target = (rec.job_dir / filename).resolve()
        if not target.is_relative_to(rec.job_dir.resolve()) or not target.exists():
            raise FileNotFoundError(f"File {filename!r} not found")
        return target
