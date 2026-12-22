from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from .codegen.keras_gen import generate_keras_model_def, generate_keras_train_py
from .codegen.torch_gen import (
    generate_torch_model_def,
    generate_torch_train_py,
    get_mf_torch_layers_source,
)
from .graph import validate_graph
from .schemas import DatasetMeta, Graph, ValidationResult

_DIR_MODE = 0o700
_FILE_MODE = 0o600


def _chmod_dir(path: Path) -> None:
    try:
        os.chmod(path, _DIR_MODE)
    except OSError:
        pass


def _chmod_file(path: Path) -> None:
    try:
        os.chmod(path, _FILE_MODE)
    except OSError:
        pass


def _write_private_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    _chmod_file(path)


def write_job_dir(
    job_dir: Path,
    graph: Graph,
    meta: DatasetMeta,
    dataset_npz: Path,
    capabilities: dict[str, Any] | None = None,
) -> ValidationResult:
    val = validate_graph(graph, meta, capabilities)
    if not val.valid:
        errs = list(val.global_errors)
        for nid, nv in val.nodes.items():
            for e in nv.errors:
                errs.append(f"{nid}: {e}")
        raise ValueError("Graph validation failed: " + "; ".join(errs))

    trainer = next(n for n in graph.nodes if n.type == "Trainer")
    tp = dict(trainer.params)
    framework = str(tp.get("framework", "tensorflow"))
    mixed = bool(tp.get("mixed_precision", False))

    created_dir = not job_dir.exists()
    job_dir.mkdir(parents=True, exist_ok=True)
    _chmod_dir(job_dir)
    try:
        meta_dict = meta.model_dump()
        _write_private_text(job_dir / "meta.json", json.dumps(meta_dict, indent=2))
        _write_private_text(job_dir / "graph.json", json.dumps(graph.model_dump(), indent=2))

        job_payload = {
            "framework": framework,
            "trainer_params": tp,
            "resolved": val.resolved,
            "dataset_npz": str(dataset_npz.resolve()),
            "meta": meta_dict,
        }
        _write_private_text(job_dir / "job.json", json.dumps(job_payload, indent=2))

        if framework == "tensorflow":
            model_def_src = generate_keras_model_def(graph, meta, val, mixed_precision=mixed)
            train_src = generate_keras_train_py(graph, meta, val)
        elif framework == "pytorch":
            model_def_src = generate_torch_model_def(graph, meta, val)
            train_src = generate_torch_train_py(graph, meta, val)
            _write_private_text(job_dir / "mf_torch_layers.py", get_mf_torch_layers_source())
        else:
            raise ValueError(f"Unsupported framework {framework!r}")

        _write_private_text(job_dir / "model_def.py", model_def_src)
        _write_private_text(job_dir / "train.py", train_src)

        vocab_src = dataset_npz.parent / "vocab.json"
        if vocab_src.exists():
            vocab_dst = job_dir / "vocab.json"
            shutil.copy2(vocab_src, vocab_dst)
            _chmod_file(vocab_dst)
    except Exception:
        if created_dir:
            shutil.rmtree(job_dir, ignore_errors=True)
        raise

    return val
