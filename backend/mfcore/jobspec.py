from __future__ import annotations

import json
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
    try:
        meta_dict = meta.model_dump()
        (job_dir / "meta.json").write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")
        (job_dir / "graph.json").write_text(json.dumps(graph.model_dump(), indent=2), encoding="utf-8")

        job_payload = {
            "framework": framework,
            "trainer_params": tp,
            "resolved": val.resolved,
            "dataset_npz": str(dataset_npz.resolve()),
            "meta": meta_dict,
        }
        (job_dir / "job.json").write_text(json.dumps(job_payload, indent=2), encoding="utf-8")

        if framework == "tensorflow":
            model_def_src = generate_keras_model_def(graph, meta, val, mixed_precision=mixed)
            train_src = generate_keras_train_py(graph, meta, val)
        elif framework == "pytorch":
            model_def_src = generate_torch_model_def(graph, meta, val)
            train_src = generate_torch_train_py(graph, meta, val)
            (job_dir / "mf_torch_layers.py").write_text(get_mf_torch_layers_source(), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported framework {framework!r}")

        (job_dir / "model_def.py").write_text(model_def_src, encoding="utf-8")
        (job_dir / "train.py").write_text(train_src, encoding="utf-8")

        vocab_src = dataset_npz.parent / "vocab.json"
        if vocab_src.exists():
            shutil.copy2(vocab_src, job_dir / "vocab.json")
    except Exception:
        if created_dir:
            shutil.rmtree(job_dir, ignore_errors=True)
        raise

    return val
