from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
import zipfile
from pathlib import Path
from typing import Any

from .common import _sanitize_json, chmod_private_file, emit, load_job_and_data, resolve_allowed_dataset_npz

DEBUG = os.environ.get("MODELFLOW_DEBUG", "").strip().lower() in ("1", "true", "yes")

_BUNDLE_EXCLUDED_PACKAGES = frozenset({"pytest", "pytest-cov", "pytest-asyncio"})
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")


def _req_package_name(line: str) -> str | None:
    stripped = line.split("#", 1)[0].strip()
    if not stripped or stripped.startswith("-"):
        return None
    m = _REQ_NAME_RE.match(stripped)
    if not m:
        return None
    return m.group(1).lower().replace("_", "-")


def _bundle_requirements_text(framework: str) -> str:
    req_name = "requirements-tf.txt" if framework == "tensorflow" else "requirements-torch.txt"
    req_src = Path(__file__).resolve().parent.parent / req_name

    lines: list[str] = []
    seen_pkgs: set[str] = set()
    if req_src.exists():
        for raw_line in req_src.read_text(encoding="utf-8").splitlines():
            clean = raw_line.strip()
            if not clean or clean.startswith("#"):
                continue
            pkg = _req_package_name(clean)
            if pkg is None or pkg in _BUNDLE_EXCLUDED_PACKAGES:
                continue
            if pkg not in seen_pkgs:
                lines.append(clean)
                seen_pkgs.add(pkg)

    if framework == "pytorch":
        if "torch" not in seen_pkgs:
            lines.insert(0, "torch>=2.4")
            seen_pkgs.add("torch")
        if "numpy" not in seen_pkgs:
            lines.append("numpy>=2.0")
            seen_pkgs.add("numpy")
    else:
        if not lines:
            lines = [
                "tensorflow[and-cuda]==2.21.0",
                "keras==3.15.1",
                "ai-edge-litert>=2.0",
                "numpy>=2.0",
                "onnx>=1.16",
                "onnxruntime>=1.19",
            ]
        elif "numpy" not in seen_pkgs:
            lines.append("numpy>=2.0")

    return "\n".join(lines) + "\n"


def _build_bundle(job_dir: Path, job: dict[str, Any], export_results: list[dict[str, Any]]) -> None:
    bundle_path = job_dir / "bundle.zip"
    framework = job["framework"]
    files_to_pack: list[Path] = []
    for name in ("train.py", "model_def.py", "graph.json", "meta.json", "eval.json", "history.json", "exports.json"):
        p = job_dir / name
        if p.exists():
            files_to_pack.append(p)
    baseline_name = "model.keras" if framework == "tensorflow" else "model_state.pt"
    baseline_p = job_dir / baseline_name
    if baseline_p.exists() and baseline_p not in files_to_pack:
        files_to_pack.append(baseline_p)
    if framework == "pytorch":
        layers_p = job_dir / "mf_torch_layers.py"
        if layers_p.exists():
            files_to_pack.append(layers_p)
    vocab_p = job_dir / "vocab.json"
    if vocab_p.exists():
        files_to_pack.append(vocab_p)
    for er in export_results:
        if er.get("error"):
            continue
        ep = job_dir / er["file"]
        if ep.exists() and ep not in files_to_pack:
            files_to_pack.append(ep)

    ds_npz = resolve_allowed_dataset_npz(job_dir, job["dataset_npz"])
    max_ds_bytes = 200 * 1024 * 1024
    include_ds = ds_npz.exists() and ds_npz.stat().st_size <= max_ds_bytes

    readme_text = (
        "ModelFlow Export Bundle\n"
        "=======================\n\n"
        "To retrain locally:\n"
        "  pip install -r requirements.txt\n"
        "  python train.py --dataset path/to/dataset.npz\n\n"
    )
    if not include_ds:
        readme_text += (
            "NOTE: dataset.npz was omitted from this bundle because it exceeded 200 MB (or was missing).\n"
            "Place your prepared dataset.npz beside train.py or pass --dataset <path> when running train.py.\n"
        )
    else:
        readme_text += "dataset.npz is included beside train.py, so `python train.py` runs directly.\n"
    readme_path = job_dir / "README_BUNDLE.txt"
    readme_path.write_text(readme_text, encoding="utf-8")
    chmod_private_file(readme_path)

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files_to_pack:
            zf.write(p, p.name)
        zf.write(readme_path, readme_path.name)
        zf.writestr("requirements.txt", _bundle_requirements_text(framework))
        if include_ds:
            zf.write(ds_npz, "dataset.npz")
    chmod_private_file(bundle_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--export-only", type=str, default=None, help="JSON export spec to run against trained baseline")
    args = parser.parse_args()

    job_dir = args.job_dir.resolve()
    try:
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        resolve_allowed_dataset_npz(job_dir, job.get("dataset_npz", ""))
        framework = job["framework"]

        if args.export_only:
            spec = json.loads(args.export_only)
            eval_path = job_dir / "eval.json"
            base_name = "model.keras" if framework == "tensorflow" else "model_state.pt"
            base_path = job_dir / base_name
            if not eval_path.exists() or not base_path.exists():
                raise FileNotFoundError(
                    f"Baseline weights ({base_name}) and eval.json are required before exporting."
                )
            _, meta, data = load_job_and_data(job_dir)
            eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
            eval_metrics = eval_data["metrics"]
            existing = json.loads((job_dir / "exports.json").read_text(encoding="utf-8")) if (job_dir / "exports.json").exists() else []
            if sys.path[0] != str(job_dir):
                sys.path.insert(0, str(job_dir))

            if framework == "tensorflow":
                import keras
                from .tf_runtime.export import run_tf_exports

                model = keras.models.load_model(base_path, safe_mode=True)
                new_res = run_tf_exports(model, base_path, eval_metrics, [spec], job_dir, meta, data)
            else:
                import torch
                from model_def import build_model  # type: ignore[import-not-found]
                from .torch_runtime.export import run_torch_exports

                model = build_model().eval()
                model.load_state_dict(torch.load(base_path, map_location="cpu", weights_only=True))
                new_res = run_torch_exports(model, base_path, eval_metrics, [spec], job_dir, meta, data)

            merged = [r for r in existing if not (r["format"] == spec["format"] and r.get("quantization", "none") == spec.get("quantization", "none"))]
            merged.extend(new_res)
            tmp_exp = job_dir / "exports.json.tmp"
            tmp_exp.write_text(
                json.dumps(_sanitize_json(merged), indent=2, allow_nan=False),
                encoding="utf-8",
            )
            chmod_private_file(tmp_exp)
            os.replace(tmp_exp, job_dir / "exports.json")
            _build_bundle(job_dir, job, merged)
            emit("done", scope="export", summary={"metrics": eval_metrics, "exports": merged})
            return

        exports = list(job["trainer_params"].get("exports") or [])
        if framework == "tensorflow":
            from .tf_runtime.train import run_tf_training
            from .tf_runtime.export import run_tf_exports

            model, eval_metrics, base_path, meta, data = run_tf_training(job_dir)
            export_results = run_tf_exports(model, base_path, eval_metrics, exports, job_dir, meta, data)
        else:
            from .torch_runtime.train import run_torch_training
            from .torch_runtime.export import run_torch_exports

            model, eval_metrics, base_path, meta, data = run_torch_training(job_dir)
            export_results = run_torch_exports(model, base_path, eval_metrics, exports, job_dir, meta, data)

        tmp_exp = job_dir / "exports.json.tmp"
        tmp_exp.write_text(
            json.dumps(_sanitize_json(export_results), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        chmod_private_file(tmp_exp)
        os.replace(tmp_exp, job_dir / "exports.json")
        _build_bundle(job_dir, job, export_results)
        emit("done", summary={"metrics": eval_metrics, "exports": export_results})
    except Exception as exc:
        tb = traceback.format_exc() if DEBUG else ""
        emit("error", message=str(exc), traceback=tb)
        sys.exit(1)


if __name__ == "__main__":
    main()
