from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import zipfile
from pathlib import Path
from typing import Any

from .common import emit, load_job_and_data

DEBUG = os.environ.get("MODELFLOW_DEBUG", "").strip().lower() in ("1", "true", "yes")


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

    ds_npz = Path(job["dataset_npz"])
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

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files_to_pack:
            zf.write(p, p.name)
        zf.write(readme_path, readme_path.name)
        req_name = "requirements-tf.txt" if framework == "tensorflow" else "requirements-torch.txt"
        req_src = Path(__file__).resolve().parent.parent / req_name
        if req_src.exists():
            zf.write(req_src, "requirements.txt")
        if include_ds:
            zf.write(ds_npz, "dataset.npz")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--export-only", type=str, default=None, help="JSON export spec to run against trained baseline")
    args = parser.parse_args()

    job_dir = args.job_dir.resolve()
    try:
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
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

                model = keras.models.load_model(base_path)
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
            tmp_exp.write_text(json.dumps(merged, indent=2), encoding="utf-8")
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
        tmp_exp.write_text(json.dumps(export_results, indent=2), encoding="utf-8")
        os.replace(tmp_exp, job_dir / "exports.json")
        _build_bundle(job_dir, job, export_results)
        emit("done", summary={"metrics": eval_metrics, "exports": export_results})
    except Exception as exc:
        tb = traceback.format_exc() if DEBUG else ""
        emit("error", message=str(exc), traceback=tb)
        sys.exit(1)


if __name__ == "__main__":
    main()
