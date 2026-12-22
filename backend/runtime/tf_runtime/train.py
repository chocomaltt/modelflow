from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..common import _sanitize_json, chmod_private_file, compute_eval_metrics, emit, load_job_and_data, should_stop


def _make_optimizer(opt_id: str, lr: float, params: dict[str, Any]):
    import keras

    if opt_id == "sgd":
        return keras.optimizers.SGD(
            learning_rate=lr,
            momentum=float(params.get("momentum", 0.0)),
            nesterov=bool(params.get("nesterov", False)),
        )
    if opt_id == "adam":
        return keras.optimizers.Adam(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "adamw":
        return keras.optimizers.AdamW(
            learning_rate=lr,
            weight_decay=float(params.get("weight_decay", 0.004)),
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "rmsprop":
        return keras.optimizers.RMSprop(
            learning_rate=lr,
            rho=float(params.get("rho", 0.9)),
            momentum=float(params.get("momentum", 0.0)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "adagrad":
        return keras.optimizers.Adagrad(learning_rate=lr, epsilon=float(params.get("epsilon", 1e-7)))
    if opt_id == "adadelta":
        return keras.optimizers.Adadelta(
            learning_rate=lr,
            rho=float(params.get("rho", 0.95)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "adamax":
        return keras.optimizers.Adamax(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "nadam":
        return keras.optimizers.Nadam(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.999)),
            epsilon=float(params.get("epsilon", 1e-7)),
        )
    if opt_id == "lion":
        return keras.optimizers.Lion(
            learning_rate=lr,
            beta_1=float(params.get("beta_1", 0.9)),
            beta_2=float(params.get("beta_2", 0.99)),
        )
    raise ValueError(f"Unsupported TensorFlow optimizer {opt_id!r}")


def run_tf_training(job_dir: Path) -> tuple[Any, dict[str, float], Path, dict[str, Any], dict[str, np.ndarray]]:
    import tensorflow as tf
    import keras

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    job, meta, data = load_job_and_data(job_dir)
    tp = job["trainer_params"]
    resolved = job["resolved"]

    seed = int(tp.get("seed", 42))
    keras.utils.set_random_seed(seed)

    mixed = bool(tp.get("mixed_precision", False))
    if mixed:
        keras.mixed_precision.set_global_policy("mixed_float16")

    if str(job_dir) not in sys.path:
        sys.path.insert(0, str(job_dir))
    from model_def import build_model  # type: ignore[import-not-found]

    x_train = data["x_train"]
    y_train = data["y_train"]
    x_val = data["x_val"]
    y_val = data["y_val"]

    loss_name = str(resolved["loss"])
    task = meta.get("task", "multiclass")
    num_classes = int(meta.get("num_classes", 2))

    if loss_name in ("categorical_crossentropy", "kl_divergence") and task == "multiclass":
        y_train_fit = keras.utils.to_categorical(y_train, num_classes=num_classes)
        y_val_fit = keras.utils.to_categorical(y_val, num_classes=num_classes)
    elif loss_name == "binary_crossentropy" or task == "regression":
        y_train_fit = y_train.astype("float32")
        y_val_fit = y_val.astype("float32")
        if y_train_fit.ndim == 1:
            y_train_fit = y_train_fit[:, None]
            y_val_fit = y_val_fit[:, None]
    else:
        y_train_fit = y_train.astype("int32")
        y_val_fit = y_val.astype("int32")

    model = build_model()
    optimizer = _make_optimizer(
        str(tp.get("optimizer", "adam")),
        float(tp.get("learning_rate", 0.001)),
        dict(tp.get("optimizer_params") or {}),
    )
    metrics = list(resolved.get("metrics") or ["accuracy"])
    model.compile(optimizer=optimizer, loss=loss_name, metrics=metrics)

    history_epochs: list[dict[str, Any]] = []
    epochs = int(tp.get("epochs", 10))
    batch_size = int(tp.get("batch_size", 32))
    patience = int(tp.get("early_stopping_patience", 0))

    class _StreamCallback(keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self._epoch = 0
            self._last_batch_emit = 0.0

        def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
            self._epoch = epoch + 1
            if should_stop(job_dir):
                self.model.stop_training = True

        def on_train_batch_end(self, batch: int, logs: dict[str, Any] | None = None) -> None:
            if should_stop(job_dir):
                self.model.stop_training = True
                emit("log", message="Stop requested; halting training gracefully.")
                return
            now = time.monotonic()
            if now - self._last_batch_emit >= 0.2:
                self._last_batch_emit = now
                clean = {k: float(v) for k, v in (logs or {}).items()}
                emit("batch", epoch=self._epoch, batch=batch + 1, logs=clean)

        def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
            clean = {k: float(v) for k, v in (logs or {}).items()}
            rec = {"epoch": epoch + 1, "logs": clean}
            history_epochs.append(rec)
            emit("epoch", epoch=epoch + 1, logs=clean)
            if should_stop(job_dir):
                self.model.stop_training = True

    callbacks: list[keras.callbacks.Callback] = [_StreamCallback()]
    if patience > 0:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
            )
        )

    emit("status", status="running", message=f"Training with TensorFlow/Keras ({epochs} epochs)...")
    model.fit(
        x_train,
        y_train_fit,
        validation_data=(x_val, y_val_fit),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    y_pred = model.predict(x_val, batch_size=max(batch_size, 64), verbose=0)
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

    baseline_path = job_dir / "model.keras"
    model.save(baseline_path)
    chmod_private_file(baseline_path)
    return model, eval_metrics, baseline_path, meta, data
