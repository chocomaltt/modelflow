from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..common import _sanitize_json, chmod_private_file, compute_eval_metrics, emit, load_job_and_data, should_stop


def _make_optimizer(model: Any, opt_id: str, lr: float, params: dict[str, Any]):
    import torch

    if opt_id == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(params.get("momentum", 0.0)),
            nesterov=bool(params.get("nesterov", False)),
        )
    if opt_id == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=float(params.get("weight_decay", 0.004)),
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(),
            lr=lr,
            alpha=float(params.get("rho", 0.9)),
            momentum=float(params.get("momentum", 0.0)),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "adagrad":
        return torch.optim.Adagrad(model.parameters(), lr=lr, eps=float(params.get("epsilon", 1e-7)))
    if opt_id == "adadelta":
        return torch.optim.Adadelta(
            model.parameters(),
            lr=lr,
            rho=float(params.get("rho", 0.95)),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "adamax":
        return torch.optim.Adamax(
            model.parameters(),
            lr=lr,
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "nadam":
        return torch.optim.NAdam(
            model.parameters(),
            lr=lr,
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    raise ValueError(f"Unsupported PyTorch optimizer {opt_id!r}")


def _compute_loss(model: Any, xb: Any, yb: Any, loss_name: str, task: str, num_classes: int):
    import torch
    import torch.nn.functional as F

    out_act = getattr(model, "output_activation", "linear")
    if loss_name == "binary_crossentropy":
        if out_act == "sigmoid":
            logits = model(xb, return_logits=True)
            return F.binary_cross_entropy_with_logits(logits, yb.float().view_as(logits)), torch.sigmoid(logits)
        probs = model(xb, return_logits=False).clamp(1e-7, 1.0 - 1e-7)
        return F.binary_cross_entropy(probs, yb.float().view_as(probs)), probs

    if loss_name in ("sparse_categorical_crossentropy", "categorical_crossentropy"):
        if out_act == "softmax":
            logits = model(xb, return_logits=True)
            return F.cross_entropy(logits, yb.long().view(-1)), torch.softmax(logits, dim=-1)
        probs = model(xb, return_logits=False).clamp(1e-7, 1.0 - 1e-7)
        return F.nll_loss(torch.log(probs), yb.long().view(-1)), probs

    if loss_name == "kl_divergence":
        probs = model(xb, return_logits=False).clamp(1e-7, 1.0 - 1e-7)
        if task == "multiclass":
            target = F.one_hot(yb.long().view(-1), num_classes=num_classes).float()
        else:
            target = yb.float().view_as(probs)
        return F.kl_div(torch.log(probs), target, reduction="batchmean"), probs

    preds = model(xb, return_logits=False)
    target = yb.float().view_as(preds)
    if loss_name == "mse":
        return F.mse_loss(preds, target), preds
    if loss_name == "mae":
        return F.l1_loss(preds, target), preds
    if loss_name == "huber":
        return F.huber_loss(preds, target), preds
    raise ValueError(f"Unsupported loss {loss_name!r}")


def _batch_metric(preds: Any, yb: Any, task: str) -> dict[str, float]:
    import torch

    if task in ("binary", "multiclass"):
        if preds.ndim == 2 and preds.shape[1] > 1:
            pred_cls = preds.argmax(dim=-1)
        else:
            pred_cls = (preds.view(-1) >= 0.5).long()
        acc = float((pred_cls == yb.long().view(-1)).float().mean().item())
        return {"accuracy": acc}
    target = yb.float().view_as(preds)
    mae = float(torch.abs(preds - target).mean().item())
    mse = float(((preds - target) ** 2).mean().item())
    return {"mae": mae, "mse": mse}


def run_torch_training(job_dir: Path) -> tuple[Any, dict[str, float], Path, dict[str, Any], dict[str, np.ndarray]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    job, meta, data = load_job_and_data(job_dir)
    tp = job["trainer_params"]
    resolved = job["resolved"]

    seed = int(tp.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if str(job_dir) not in sys.path:
        sys.path.insert(0, str(job_dir))
    from mf_torch_layers import compute_regularization_loss  # type: ignore[import-not-found]
    from model_def import build_model  # type: ignore[import-not-found]

    x_train = data["x_train"]
    y_train = data["y_train"]
    x_val = data["x_val"]
    y_val = data["y_val"]

    if meta.get("input_dtype") == "int32":
        xt = torch.from_numpy(x_train.astype(np.int64))
        xv = torch.from_numpy(x_val.astype(np.int64))
    else:
        xt = torch.from_numpy(x_train.astype(np.float32))
        xv = torch.from_numpy(x_val.astype(np.float32))

    yt = torch.from_numpy(y_train)
    yv = torch.from_numpy(y_val)

    batch_size = int(tp.get("batch_size", 32))
    drop_last = len(xt) > batch_size and (len(xt) % batch_size == 1)
    train_loader = DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(TensorDataset(xv, yv), batch_size=max(batch_size, 64), shuffle=False)

    model = build_model().to(device)
    optimizer = _make_optimizer(
        model,
        str(tp.get("optimizer", "adam")),
        float(tp.get("learning_rate", 0.001)),
        dict(tp.get("optimizer_params") or {}),
    )

    use_amp = bool(tp.get("mixed_precision", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    loss_name = str(resolved["loss"])
    task = meta.get("task", "multiclass")
    num_classes = int(meta.get("num_classes", 2))
    epochs = int(tp.get("epochs", 10))
    patience = int(tp.get("early_stopping_patience", 0))

    history_epochs: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, Any] | None = None
    wait = 0
    last_batch_emit = 0.0

    emit("status", status="running", message=f"Training with PyTorch on {device.type.upper()} ({epochs} epochs)...")

    for epoch in range(1, epochs + 1):
        if should_stop(job_dir):
            emit("log", message="Stop requested; halting training gracefully.")
            break

        if len(xt) < 2 and any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()):
            model.eval()
        else:
            model.train()
        train_loss_sum = 0.0
        train_samples = 0
        train_preds_list = []
        train_y_list = []

        for b_idx, (xb, yb) in enumerate(train_loader, start=1):
            if should_stop(job_dir):
                emit("log", message="Stop requested; halting current epoch.")
                break
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                lv, preds = _compute_loss(model, xb, yb, loss_name, task, num_classes)
                reg = compute_regularization_loss(model)
                total = lv + reg
            if scaler is not None:
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                optimizer.step()

            bs = xb.shape[0]
            train_loss_sum += float(total.detach().item()) * bs
            train_samples += bs
            train_preds_list.append(preds.detach().float().cpu())
            train_y_list.append(yb.detach().cpu())

            now = time.monotonic()
            if now - last_batch_emit >= 0.2:
                last_batch_emit = now
                bm = _batch_metric(preds.detach().float(), yb, task)
                bm["loss"] = float(total.detach().item())
                emit("batch", epoch=epoch, batch=b_idx, logs=bm)

        if train_samples == 0:
            break

        train_loss = train_loss_sum / train_samples
        train_m = _batch_metric(torch.cat(train_preds_list, dim=0), torch.cat(train_y_list, dim=0), task)

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        val_preds_list = []
        val_y_list = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                lv, preds = _compute_loss(model, xb, yb, loss_name, task, num_classes)
                reg = compute_regularization_loss(model)
                bs = xb.shape[0]
                val_loss_sum += float((lv + reg).item()) * bs
                val_samples += bs
                val_preds_list.append(preds.float().cpu())
                val_y_list.append(yb.cpu())

        val_loss = val_loss_sum / max(1, val_samples)
        val_m = _batch_metric(torch.cat(val_preds_list, dim=0), torch.cat(val_y_list, dim=0), task)

        logs: dict[str, float] = {"loss": train_loss, "val_loss": val_loss}
        for k, v in train_m.items():
            logs[k] = v
        for k, v in val_m.items():
            logs[f"val_{k}"] = v

        history_epochs.append({"epoch": epoch, "logs": logs})
        emit("epoch", epoch=epoch, logs=logs)

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            wait = 0
        else:
            wait += 1
            if patience > 0 and wait >= patience:
                emit("log", message=f"Early stopping triggered at epoch {epoch}.")
                break

        if should_stop(job_dir):
            break

    model_cpu = model.cpu()
    if patience > 0 and best_state is not None:
        model_cpu.load_state_dict(best_state)
    model_cpu.eval()

    with torch.no_grad():
        preds_all = []
        for xb, _ in val_loader:
            preds_all.append(model_cpu(xb).numpy())
        y_pred = np.concatenate(preds_all, axis=0)

    eval_metrics, cm = compute_eval_metrics(y_val, y_pred, meta)
    eval_metrics = _sanitize_json(eval_metrics)
    hist_p = job_dir / "history.json"
    hist_p.write_text(
        json.dumps(_sanitize_json({"epochs": history_epochs}), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    chmod_private_file(hist_p)
    eval_p = job_dir / "eval.json"
    eval_p.write_text(
        json.dumps(_sanitize_json({"metrics": eval_metrics, "confusion_matrix": cm}), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    chmod_private_file(eval_p)

    baseline_path = job_dir / "model_state.pt"
    torch.save(model_cpu.state_dict(), baseline_path)
    chmod_private_file(baseline_path)
    return model_cpu, eval_metrics, baseline_path, meta, data
