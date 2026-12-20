from __future__ import annotations

import argparse
import json
import sys
import traceback
import zipfile
from pathlib import Path
from typing import Any

from .common import emit, load_job_and_data


def _build_bundle(job_dir: Path, job: dict[str, Any], export_results: list[dict[str, Any]]) -> None:
    bundle_path = job_dir / "bundle.zip"
    framework = job["framework"]
    files_to_pack: list[Path] = []
    for name in ("train.py", "model_def.py", "graph.json", "meta.json", "eval.json", "history.json", "exports.json"):
        p = job_dir / name
        if p.exists():
            files_to_pack.append(p)
    if framework == "pytorch":
        layers_p = job_dir / "mf_torch_layers.py"
        if layers_p.exists():
            files_to_pack.append(layers_p)
    vocab_p = job_dir / "vocab.json"
    if vocab_p.exists():
        files_to_pack.append(vocab_p)
    for er in export_results:
        ep = job_dir / er["file"]
        if ep.exists() and ep not in files_to_pack:
            files_to_pack.append(ep)

    ds_npz = Path(job["dataset_npz"])
    max_ds_bytes = 200 * 1024 * 1024

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files_to_pack:
            zf.write(p, p.name)
        req_name = "requirements-tf.txt" if framework == "tensorflow" else "requirements-torch.txt"
        req_src = Path(__file__).resolve().parent.parent / req_name
        if req_src.exists():
            zf.write(req_src, "requirements.txt")
        if ds_npz.exists() and ds_npz.stat().st_size <= max_ds_bytes:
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
            _, meta, data = load_job_and_data(job_dir)
            eval_data = json.loads((job_dir / "eval.json").read_text(encoding="utf-8"))
            eval_metrics = eval_data["metrics"]
            existing = json.loads((job_dir / "exports.json").read_text(encoding="utf-8")) if (job_dir / "exports.json").exists() else []
            if sys.path[0] != str(job_dir):
                sys.path.insert(0, str(job_dir))

            if framework == "tensorflow":
                import keras
                from .tf_runtime.export import run_tf_exports

                base_path = job_dir / "model.keras"
                model = keras.models.load_model(base_path)
                new_res = run_tf_exports(model, base_path, eval_metrics, [spec], job_dir, meta, data)
            else:
                import torch
                from model_def import build_model  # type: ignore[import-not-found]
                from .torch_runtime.export import run_torch_exports

                base_path = job_dir / "model_state.pt"
                model = build_model().eval()
                model.load_state_dict(torch.load(base_path, map_location="cpu", weights_only=True))
                new_res = run_torch_exports(model, base_path, eval_metrics, [spec], job_dir, meta, data)

            merged = [r for r in existing if not (r["format"] == spec["format"] and r.get("quantization", "none") == spec.get("quantization", "none"))]
            merged.extend(new_res)
            (job_dir / "exports.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
            _build_bundle(job_dir, job, merged)
            emit("done", summary={"metrics": eval_metrics, "exports": merged})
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

        (job_dir / "exports.json").write_text(json.dumps(export_results, indent=2), encoding="utf-8")
        _build_bundle(job_dir, job, export_results)
        emit("done", summary={"metrics": eval_metrics, "exports": export_results})
    except Exception as exc:
        emit("error", message=str(exc), traceback=traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
