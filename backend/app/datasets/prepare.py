from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from mfcore.schemas import DatasetMeta
from .profile import IMAGE_EXTS, _find_image_root, profile_dataset
from .registry import dataset_dir, get_dataset_info, save_info
from .text import encode_texts, fit_tokenizer


def _infer_tabular_task(series: pd.Series, requested_task: str) -> str:
    if requested_task in ("binary", "multiclass", "regression"):
        return requested_task
    uniq = int(series.nunique(dropna=True))
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_string_dtype(series) or series.dtype == object:
        return "binary" if uniq <= 2 else "multiclass"
    if pd.api.types.is_integer_dtype(series) and uniq <= 20:
        return "binary" if uniq <= 2 else "multiclass"
    # Float column with only <=20 distinct integer values
    non_na = series.dropna()
    if len(non_na) > 0 and uniq <= 20 and np.all(np.equal(np.mod(non_na.to_numpy(dtype=float), 1), 0)):
        return "binary" if uniq <= 2 else "multiclass"
    return "regression"


def _safe_split(*arrays: np.ndarray, stratify: np.ndarray | None, val_split: float, seed: int):
    if stratify is not None:
        _, counts = np.unique(stratify, return_counts=True)
        if np.min(counts) < 2 or len(stratify) * val_split < len(counts):
            stratify = None
    return train_test_split(*arrays, test_size=val_split, random_state=seed, stratify=stratify)


MAX_IMAGE_SIZE = 1024
MAX_SEQ_LEN = 10_000
MAX_VOCAB_SIZE = 200_000
MAX_CSV_ROWS = 200_000


def _validate_image_size(raw: Any, default: tuple[int, int] | None) -> tuple[int, int] | None:
    if raw is None:
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("image_size must be a 2-element list [height, width].")
    try:
        h, w = int(raw[0]), int(raw[1])
    except (TypeError, ValueError) as exc:
        raise ValueError("image_size elements must be integers.") from exc
    if h < 1 or w < 1 or h > MAX_IMAGE_SIZE or w > MAX_IMAGE_SIZE:
        raise ValueError(f"image_size dimensions must be between 1 and {MAX_IMAGE_SIZE}.")
    return (h, w)


def prepare_dataset(ds_id: str, config: dict[str, Any]) -> dict[str, Any]:
    d = dataset_dir(ds_id)
    raw_dir = d / "raw"
    info = get_dataset_info(ds_id)

    selected_csv = config.get("selected_csv")
    prof = profile_dataset(raw_dir, selected_csv=selected_csv)
    kind = prof["kind"]

    try:
        val_split = float(config.get("val_split", 0.2))
        seed = int(config.get("seed", 42))
    except (TypeError, ValueError) as exc:
        raise ValueError("val_split must be a number and seed must be an integer.") from exc
    if not np.isfinite(val_split):
        raise ValueError("val_split must be a finite number.")
    val_split = max(0.05, min(0.5, val_split))
    requested_task = str(config.get("task", "auto"))

    vocab_path = d / "vocab.json"
    if vocab_path.exists():
        vocab_path.unlink(missing_ok=True)

    if kind == "hf_image":
        hf_npz = np.load(raw_dir / "hf_dataset.npz")
        hf_meta = json.loads((raw_dir / "hf_meta.json").read_text(encoding="utf-8"))
        images = hf_npz["images"]  # uint8 (N, H, W, C)
        labels = hf_npz["labels"].astype(np.int64)
        class_names = list(hf_meta["class_names"])

        orig_h, orig_w, orig_c = images.shape[1:]
        img_size = _validate_image_size(config.get("image_size"), (orig_h, orig_w))
        assert img_size is not None
        grayscale_opt = config.get("grayscale")
        target_h, target_w = img_size

        want_gray = orig_c == 1 if grayscale_opt is None else bool(grayscale_opt)
        need_convert = (target_h != orig_h or target_w != orig_w) or (want_gray and orig_c != 1) or (not want_gray and orig_c == 1)
        if need_convert:
            mode = "L" if want_gray else "RGB"
            converted = []
            for i in range(len(images)):
                arr = images[i, :, :, 0] if orig_c == 1 else images[i]
                pil = Image.fromarray(arr).convert(mode).resize((target_w, target_h), Image.Resampling.BILINEAR)
                out_a = np.asarray(pil, dtype=np.uint8)
                if out_a.ndim == 2:
                    out_a = out_a[..., None]
                converted.append(out_a)
            images = np.stack(converted, axis=0)

        x_train, x_val, y_train, y_val = _safe_split(images, labels, stratify=labels, val_split=val_split, seed=seed)
        num_classes = len(class_names)
        task = "binary" if num_classes == 2 else "multiclass"
        meta = DatasetMeta(
            dataset_id=ds_id,
            name=info.get("name"),
            kind="image",
            task=task,
            input_shape=list(x_train.shape[1:]),
            input_dtype="uint8",
            num_classes=num_classes,
            class_names=class_names,
            n_targets=1,
            scale=1.0 / 255.0,
            n_train=int(len(x_train)),
            n_val=int(len(x_val)),
        )

    elif kind == "image_folder":
        img_info = _find_image_root(raw_dir)
        assert img_info is not None
        root, has_splits, _ = img_info
        img_size = _validate_image_size(config.get("image_size"), (64, 64))
        assert img_size is not None
        target_h, target_w = img_size
        grayscale = bool(config.get("grayscale", False))
        mode = "L" if grayscale else "RGB"

        def _load_folder_images(folder_map: dict[str, list[Path]], cls_to_idx: dict[str, int]):
            xs, ys = [], []
            for cname, paths in sorted(folder_map.items()):
                idx = cls_to_idx[cname]
                for p in paths:
                    with Image.open(p) as im:
                        pil = im.convert(mode).resize((target_w, target_h), Image.Resampling.BILINEAR)
                        arr = np.asarray(pil, dtype=np.uint8)
                        if arr.ndim == 2:
                            arr = arr[..., None]
                        xs.append(arr)
                        ys.append(idx)
            if not xs:
                raise ValueError("No readable images found in selected image folders.")
            return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)

        if has_splits:
            top_dirs = {d_.name.lower(): d_ for d_ in root.iterdir() if d_.is_dir()}
            train_dir = top_dirs["train"]
            val_dir = top_dirs.get("val") or top_dirs.get("validation") or top_dirs.get("test")
            train_map = {
                c.name: sorted([f for f in c.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
                for c in sorted(train_dir.iterdir())
                if c.is_dir() and not c.name.startswith(".")
            }
            train_map = {k: v for k, v in train_map.items() if v}
            class_names = sorted(train_map.keys())
            cls_to_idx = {c: i for i, c in enumerate(class_names)}
            x_train, y_train = _load_folder_images(train_map, cls_to_idx)

            if val_dir is not None:
                val_map = {
                    c.name: sorted([f for f in c.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
                    for c in sorted(val_dir.iterdir())
                    if c.is_dir() and c.name in cls_to_idx
                }
                val_map = {k: v for k, v in val_map.items() if v}
                if val_map:
                    x_val, y_val = _load_folder_images(val_map, cls_to_idx)
                else:
                    x_train, x_val, y_train, y_val = _safe_split(
                        x_train, y_train, stratify=y_train, val_split=val_split, seed=seed
                    )
            else:
                x_train, x_val, y_train, y_val = _safe_split(
                    x_train, y_train, stratify=y_train, val_split=val_split, seed=seed
                )
        else:
            all_map = {
                c.name: sorted([f for f in c.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
                for c in sorted(root.iterdir())
                if c.is_dir() and not c.name.startswith(".") and c.name != "__MACOSX"
            }
            all_map = {k: v for k, v in all_map.items() if v}
            class_names = sorted(all_map.keys())
            cls_to_idx = {c: i for i, c in enumerate(class_names)}
            xs, ys = _load_folder_images(all_map, cls_to_idx)
            x_train, x_val, y_train, y_val = _safe_split(
                xs, ys, stratify=ys, val_split=val_split, seed=seed
            )

        num_classes = len(class_names)
        task = "binary" if num_classes == 2 else "multiclass"
        meta = DatasetMeta(
            dataset_id=ds_id,
            name=info.get("name"),
            kind="image",
            task=task,
            input_shape=list(x_train.shape[1:]),
            input_dtype="uint8",
            num_classes=num_classes,
            class_names=class_names,
            n_targets=1,
            scale=1.0 / 255.0,
            n_train=int(len(x_train)),
            n_val=int(len(x_val)),
        )

    else:
        # CSV: tabular or text
        chosen_csv = prof["selected_csv"]
        csv_path = raw_dir / chosen_csv
        sep = "\t" if csv_path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(csv_path, sep=sep, nrows=MAX_CSV_ROWS + 1)
        csv_truncated = len(df) > MAX_CSV_ROWS
        csv_warnings: list[str] = []
        if csv_truncated:
            df = df.iloc[:MAX_CSV_ROWS].copy()
            csv_warnings.append(f"CSV exceeds {MAX_CSV_ROWS:,} rows; prepared using the first {MAX_CSV_ROWS:,} rows.")

        target_col = config.get("target") or prof["suggested_target"]
        if target_col not in df.columns:
            raise ValueError(f"Target column {target_col!r} not found in CSV columns {list(df.columns)}.")

        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        if len(df) < 2:
            raise ValueError("Dataset must contain at least 2 valid rows after dropping missing targets.")
        task = _infer_tabular_task(df[target_col], requested_task)

        if task in ("binary", "multiclass"):
            le = LabelEncoder()
            y_all = le.fit_transform(df[target_col].astype(str)).astype(np.int64)
            class_names = [str(c) for c in le.classes_]
            num_classes = len(class_names)
            if task == "binary" and num_classes != 2:
                raise ValueError(
                    f"Task 'binary' requires exactly 2 classes in target {target_col!r}, got {num_classes}."
                )
            if task == "multiclass" and num_classes < 2:
                raise ValueError(
                    f"Task 'multiclass' requires at least 2 classes in target {target_col!r}, got {num_classes}."
                )
            strat = y_all
        else:
            y_all = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float32)
            valid_mask = np.isfinite(y_all)
            df = df.loc[valid_mask].reset_index(drop=True)
            y_all = y_all[valid_mask]
            if len(y_all) < 2:
                raise ValueError("Regression target must contain at least 2 finite numeric rows.")
            class_names = []
            num_classes = 0
            strat = None

        text_col = config.get("text_column") or prof.get("suggested_text_col")
        use_text = kind == "text" and text_col and text_col in df.columns and text_col != target_col
        if config.get("mode") == "tabular":
            use_text = False

        if use_text:
            texts = df[text_col].fillna("").astype(str).tolist()
            idx_all = np.arange(len(texts))
            tr_idx, val_idx = _safe_split(idx_all, stratify=strat, val_split=val_split, seed=seed)
            try:
                vocab_size = int(config.get("vocab_size", 20000))
                max_len = int(config.get("max_len", 200))
            except (TypeError, ValueError) as exc:
                raise ValueError("vocab_size and max_len must be integers.") from exc
            if vocab_size < 2 or vocab_size > MAX_VOCAB_SIZE:
                raise ValueError(f"vocab_size must be between 2 and {MAX_VOCAB_SIZE}.")
            if max_len < 1 or max_len > MAX_SEQ_LEN:
                raise ValueError(f"max_len must be between 1 and {MAX_SEQ_LEN}.")
            train_texts = [texts[i] for i in tr_idx]
            val_texts = [texts[i] for i in val_idx]
            vocab = fit_tokenizer(train_texts, vocab_size=vocab_size)
            vocab_path.write_text(json.dumps(vocab), encoding="utf-8")

            x_train = encode_texts(train_texts, vocab, max_len=max_len)
            x_val = encode_texts(val_texts, vocab, max_len=max_len)
            y_train = y_all[tr_idx]
            y_val = y_all[val_idx]

            meta = DatasetMeta(
                dataset_id=ds_id,
                name=info.get("name"),
                kind="text",
                task=task,
                input_shape=[max_len],
                input_dtype="int32",
                num_classes=num_classes,
                class_names=class_names,
                n_targets=1,
                vocab_size=len(vocab),
                scale=1.0,
                n_train=int(len(x_train)),
                n_val=int(len(x_val)),
                feature_names=[text_col],
                truncated=csv_truncated,
                warnings=csv_warnings,
            )
        else:
            req_feats = config.get("features")
            if req_feats:
                feat_cols = [c for c in req_feats if c in df.columns and c != target_col]
            else:
                feat_cols = [c for c in df.columns if c != target_col]
            if not feat_cols:
                raise ValueError("No feature columns selected for tabular preparation.")

            X_df = df[feat_cols].copy()
            idx_all = np.arange(len(X_df))
            tr_idx, val_idx = _safe_split(idx_all, stratify=strat, val_split=val_split, seed=seed)
            X_tr_df = X_df.iloc[tr_idx]
            X_val_df = X_df.iloc[val_idx]
            y_train = y_all[tr_idx]
            y_val = y_all[val_idx]

            num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(X_df[c]) and not pd.api.types.is_bool_dtype(X_df[c])]
            cat_cols = [c for c in feat_cols if c not in num_cols]

            parts_tr: list[np.ndarray] = []
            parts_val: list[np.ndarray] = []
            out_feat_names: list[str] = []
            prep_stats: dict[str, Any] = {}

            if num_cols:
                tr_num_df = X_tr_df[num_cols].replace([np.inf, -np.inf], np.nan)
                val_num_df = X_val_df[num_cols].replace([np.inf, -np.inf], np.nan)
                imp = SimpleImputer(strategy="median", keep_empty_features=True)
                scaler = StandardScaler()
                x_tr_num = scaler.fit_transform(imp.fit_transform(tr_num_df)).astype(np.float32)
                x_val_num = scaler.transform(imp.transform(val_num_df)).astype(np.float32)
                parts_tr.append(x_tr_num)
                parts_val.append(x_val_num)
                out_feat_names.extend(num_cols)
                prep_stats["numeric_cols"] = num_cols
                prep_stats["mean"] = [float(m) for m in scaler.mean_]
                prep_stats["scale"] = [float(s) for s in scaler.scale_]

            if cat_cols:
                tr_cat = X_tr_df[cat_cols].fillna("<MISSING>").astype(str)
                val_cat = X_val_df[cat_cols].fillna("<MISSING>").astype(str)
                ohe = OneHotEncoder(max_categories=50, handle_unknown="infrequent_if_exist", sparse_output=False)
                x_tr_cat = ohe.fit_transform(tr_cat).astype(np.float32)
                x_val_cat = ohe.transform(val_cat).astype(np.float32)
                parts_tr.append(x_tr_cat)
                parts_val.append(x_val_cat)
                out_feat_names.extend([str(n) for n in ohe.get_feature_names_out(cat_cols)])
                prep_stats["categorical_cols"] = cat_cols

            x_train = np.hstack(parts_tr).astype(np.float32)
            x_val = np.hstack(parts_val).astype(np.float32)

            meta = DatasetMeta(
                dataset_id=ds_id,
                name=info.get("name"),
                kind="tabular",
                task=task,
                input_shape=[int(x_train.shape[1])],
                input_dtype="float32",
                num_classes=num_classes,
                class_names=class_names,
                n_targets=1,
                scale=1.0,
                n_train=int(len(x_train)),
                n_val=int(len(x_val)),
                feature_names=out_feat_names,
                preprocessing=prep_stats,
                truncated=csv_truncated,
                warnings=csv_warnings,
            )

    tmp_npz = d / "prepared.tmp.npz"
    with tmp_npz.open("wb") as fh:
        np.savez(fh, x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val)
    os.replace(tmp_npz, d / "prepared.npz")

    tmp_meta = d / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta.model_dump(), indent=2), encoding="utf-8")
    os.replace(tmp_meta, d / "meta.json")

    info["profile"] = prof
    info["prepared"] = True
    save_info(ds_id, info)
    return get_dataset_info(ds_id)


def get_dataset_preview(ds_id: str, selected_csv: str | None = None) -> dict[str, Any]:
    d = dataset_dir(ds_id)
    raw_dir = d / "raw"
    prof = profile_dataset(raw_dir, selected_csv=selected_csv)
    kind = prof["kind"]

    if kind == "hf_image":
        hf_npz = np.load(raw_dir / "hf_dataset.npz")
        hf_meta = json.loads((raw_dir / "hf_meta.json").read_text(encoding="utf-8"))
        imgs = hf_npz["images"][:12]
        lbls = hf_npz["labels"][:12]
        cnames = hf_meta["class_names"]
        samples = []
        for i in range(len(imgs)):
            arr = imgs[i, :, :, 0] if imgs.shape[-1] == 1 else imgs[i]
            pil = Image.fromarray(arr).resize((64, 64), Image.Resampling.NEAREST)
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            lbl = int(lbls[i])
            samples.append(
                {
                    "label": cnames[lbl] if lbl < len(cnames) else str(lbl),
                    "data_url": f"data:image/png;base64,{b64}",
                }
            )
        return {"kind": "image", "samples": samples}

    if kind == "image_folder":
        img_info = _find_image_root(raw_dir)
        assert img_info is not None
        _, _, class_map = img_info
        samples = []
        # Take balanced thumbnails up to 12
        classes = sorted(class_map.keys())
        idx = 0
        while len(samples) < 12:
            added = False
            for c in classes:
                if idx < len(class_map[c]) and len(samples) < 12:
                    p = class_map[c][idx]
                    with Image.open(p) as im:
                        pil = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                        buf = io.BytesIO()
                        pil.save(buf, format="PNG")
                        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    samples.append({"label": c, "data_url": f"data:image/png;base64,{b64}"})
                    added = True
            if not added:
                break
            idx += 1
        return {"kind": "image", "samples": samples}

    chosen = prof["selected_csv"]
    csv_path = raw_dir / chosen
    sep = "\t" if csv_path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(csv_path, sep=sep, nrows=20)
    rows = json.loads(df.to_json(orient="records"))
    return {"kind": kind, "columns": [str(c) for c in df.columns], "rows": rows}
