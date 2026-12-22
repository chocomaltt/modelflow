from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_image_root(raw_dir: Path) -> tuple[Path, bool, dict[str, list[Path]]] | None:
    """
    Detect either:
      - split folders: (train | val | validation | test)/<class>/*
      - class folders: <class>/*
    Ignore __MACOSX and hidden dirs.
    """
    all_imgs = [
        p
        for p in raw_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and not any(part.startswith(".") or part == "__MACOSX" for part in p.relative_to(raw_dir).parts)
    ]
    if not all_imgs:
        return None

    # Find shallowest parent directory structure
    rel_parts = [p.relative_to(raw_dir).parts for p in all_imgs]
    min_depth = min(len(parts) for parts in rel_parts)
    # Handle case where zip wrapped everything inside a single top-level folder
    root = raw_dir
    while True:
        children = [
            c
            for c in root.iterdir()
            if c.is_dir() and not c.name.startswith(".") and c.name != "__MACOSX"
        ]
        files_here = [f for f in root.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        if len(children) == 1 and not files_here and children[0].name.lower() not in ("train", "val", "validation", "test"):
            # Check if grandchildren are class dirs or split dirs
            grand = [g for g in children[0].iterdir() if g.is_dir() and not g.name.startswith(".")]
            if grand:
                root = children[0]
                continue
        break

    # Check if split folders exist
    split_names = {"train", "val", "validation", "test"}
    top_dirs = [
        d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX"
    ]
    has_splits = any(d.name.lower() in split_names for d in top_dirs) and any(
        d.name.lower() == "train" for d in top_dirs
    )

    class_map: dict[str, list[Path]] = {}
    if has_splits:
        for split_dir in top_dirs:
            if split_dir.name.lower() not in split_names:
                continue
            for cls_dir in sorted(split_dir.iterdir()):
                if not cls_dir.is_dir() or cls_dir.name.startswith("."):
                    continue
                imgs = [f for f in cls_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
                if imgs:
                    class_map.setdefault(cls_dir.name, []).extend(imgs)
    else:
        for cls_dir in sorted(top_dirs):
            imgs = [f for f in cls_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
            if imgs:
                class_map.setdefault(cls_dir.name, []).extend(imgs)

    if not class_map:
        return None
    return root, has_splits, class_map


def _find_csv_files(raw_dir: Path) -> list[str]:
    files = [
        str(p.relative_to(raw_dir))
        for p in sorted(raw_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in (".csv", ".tsv")
        and not any(part.startswith(".") or part == "__MACOSX" for part in p.relative_to(raw_dir).parts)
    ]
    return files


def profile_dataset(raw_dir: Path, selected_csv: str | None = None) -> dict[str, Any]:
    # Check HF uniform array dataset
    hf_npz = raw_dir / "hf_dataset.npz"
    hf_meta = raw_dir / "hf_meta.json"
    if hf_npz.exists() and hf_meta.exists():
        if selected_csv is not None:
            raise ValueError(f"Selected CSV {selected_csv!r} is not valid for an image dataset.")
        hm = json.loads(hf_meta.read_text(encoding="utf-8"))
        return {
            "kind": "hf_image",
            "n_rows": hm["count"],
            "image_shape": hm["image_shape"],
            "classes": hm["class_names"],
            "num_classes": len(hm["class_names"]),
            "csv_files": [],
        }

    # Check CSV files first if selected_csv is given, otherwise check image folders vs CSV
    csv_files = _find_csv_files(raw_dir)
    img_info = _find_image_root(raw_dir)

    if selected_csv is not None and selected_csv not in csv_files:
        raise ValueError(
            f"Selected CSV {selected_csv!r} not found in dataset. Available CSV files: {csv_files}"
        )

    if img_info and (not csv_files or selected_csv is None):
        # If both exist, prefer image folder if > 10 images
        root, has_splits, class_map = img_info
        total_imgs = sum(len(v) for v in class_map.values())
        if not csv_files or total_imgs >= 5:
            classes = sorted(class_map.keys())
            return {
                "kind": "image_folder",
                "root_rel": str(root.relative_to(raw_dir)) if root != raw_dir else "",
                "has_splits": has_splits,
                "classes": classes,
                "num_classes": len(classes),
                "class_counts": {k: len(v) for k, v in sorted(class_map.items())},
                "n_rows": total_imgs,
                "csv_files": csv_files,
            }

    if not csv_files:
        raise ValueError("No supported CSV or image-folder data found in dataset.")

    chosen = selected_csv if selected_csv is not None else csv_files[0]
    csv_path = raw_dir / chosen
    sep = "\t" if csv_path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(csv_path, sep=sep, nrows=200_001)
    truncated = len(df) > 200_000
    warnings: list[str] = []
    if truncated:
        df = df.iloc[:200_000].copy()
        warnings.append("CSV exceeds 200,000 rows; profiled and prepared using the first 200,000 rows.")

    columns: list[dict[str, Any]] = []
    suggested_text_col: str | None = None
    n_rows = len(df)
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        unique = int(s.nunique(dropna=True))
        mean_len = 0.0
        if pd.api.types.is_string_dtype(s) or s.dtype == object:
            non_null = s.dropna().astype(str)
            mean_len = float(non_null.str.len().mean()) if len(non_null) else 0.0
            if mean_len > 30.0 and n_rows > 0 and (unique / max(1, n_rows)) > 0.5 and col != df.columns[-1]:
                if suggested_text_col is None:
                    suggested_text_col = str(col)
        columns.append(
            {
                "name": str(col),
                "dtype": str(s.dtype),
                "missing": missing,
                "unique": unique,
                "mean_len": round(mean_len, 2),
            }
        )

    # Also check last column if all columns are text
    suggested_target = str(df.columns[-1]) if len(df.columns) > 0 else None
    kind = "text" if suggested_text_col is not None else "tabular"

    return {
        "kind": kind,
        "csv_files": csv_files,
        "selected_csv": chosen,
        "n_rows": n_rows,
        "columns": columns,
        "suggested_target": suggested_target,
        "suggested_text_col": suggested_text_col,
        "truncated": truncated,
        "warnings": warnings,
    }
