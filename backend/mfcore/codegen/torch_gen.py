from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..graph import analyze_topology
from ..schemas import DatasetMeta, Graph, ValidationResult

TORCH_LAYERS_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "mf_torch_layers.py"


def get_mf_torch_layers_source() -> str:
    return TORCH_LAYERS_TEMPLATE_PATH.read_text(encoding="utf-8")


def _attr(nid: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", nid)
    if clean and clean[0].isdigit():
        clean = "n_" + clean
    return f"m_{clean}"


def _var(nid: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", nid)
    if clean and clean[0].isdigit():
        clean = "n_" + clean
    return f"x_{clean}"


def _pair(val: Any, default: tuple[int, int]) -> tuple[int, int]:
    if val is None:
        return default
    if isinstance(val, int) and not isinstance(val, bool):
        return (val, val)
    return (int(val[0]), int(val[1]))


def generate_torch_model_def(
    graph: Graph,
    meta: DatasetMeta,
    val_result: ValidationResult,
) -> str:
    topo, global_errors, incoming, _ = analyze_topology(graph)
    if global_errors:
        raise ValueError(f"Cannot generate PyTorch model for invalid graph: {global_errors}")

    node_map = {n.id: n for n in graph.nodes}
    resolved = val_result.resolved

    init_lines: list[str] = []
    fwd_lines: list[str] = []

    out_act = str(resolved["output_activation"])
    init_lines.append(f"        self.output_activation = {out_act!r}")
    init_lines.append(f"        self._out_act = make_activation({out_act!r})")

    for nid in topo:
        node = node_map[nid]
        ntype = node.type
        p = node.params
        attr = _attr(nid)
        v = _var(nid)
        inc_ids = incoming[nid]
        inc_vars = [_var(s) for s in inc_ids]

        if ntype == "Dataset":
            fwd_lines.append(f"        {v} = x")
            continue
        if ntype == "Trainer":
            continue

        # Determine upstream output shape for layers that require input_dim
        in_shape = val_result.nodes[inc_ids[0]].output_shape if inc_ids else None
        in_last = int(in_shape[-1]) if in_shape else 1

        if ntype == "Dense":
            units = int(p.get("units", 64))
            init_lines.append(
                f"        self.{attr} = ChannelsLastDense("
                f"in_features={in_last}, units={units}, "
                f"activation={str(p.get('activation', 'relu'))!r}, "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Conv1D":
            init_lines.append(
                f"        self.{attr} = ChannelsLastConv1d("
                f"in_channels={in_last}, filters={int(p.get('filters', 32))}, "
                f"kernel_size={int(p.get('kernel_size', 3))}, "
                f"strides={int(p.get('strides', 1))}, "
                f"padding={str(p.get('padding', 'same'))!r}, "
                f"dilation_rate={int(p.get('dilation_rate', 1))}, "
                f"activation={str(p.get('activation', 'relu'))!r}, "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Conv2D":
            ks = _pair(p.get("kernel_size"), (3, 3))
            st = _pair(p.get("strides"), (1, 1))
            dl = _pair(p.get("dilation_rate"), (1, 1))
            init_lines.append(
                f"        self.{attr} = ChannelsLastConv2d("
                f"in_channels={in_last}, filters={int(p.get('filters', 32))}, "
                f"kernel_size={ks!r}, strides={st!r}, "
                f"padding={str(p.get('padding', 'same'))!r}, "
                f"dilation_rate={dl!r}, "
                f"activation={str(p.get('activation', 'relu'))!r}, "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "MaxPooling1D":
            ps_1d = int(p.get("pool_size", 2))
            st_1d = int(p.get("strides", ps_1d)) if p.get("strides") is not None else ps_1d
            init_lines.append(
                f"        self.{attr} = ChannelsLastMaxPool1d("
                f"pool_size={ps_1d}, "
                f"strides={st_1d}, "
                f"padding={str(p.get('padding', 'valid'))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "MaxPooling2D":
            ps = _pair(p.get("pool_size"), (2, 2))
            st = _pair(p.get("strides"), (2, 2))
            init_lines.append(
                f"        self.{attr} = ChannelsLastMaxPool2d("
                f"pool_size={ps!r}, strides={st!r}, "
                f"padding={str(p.get('padding', 'valid'))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "AveragePooling2D":
            ps = _pair(p.get("pool_size"), (2, 2))
            st = _pair(p.get("strides"), (2, 2))
            init_lines.append(
                f"        self.{attr} = ChannelsLastAvgPool2d("
                f"pool_size={ps!r}, strides={st!r}, "
                f"padding={str(p.get('padding', 'valid'))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "GlobalAveragePooling1D":
            init_lines.append(f"        self.{attr} = GlobalAvgPool1d()")
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "GlobalAveragePooling2D":
            init_lines.append(f"        self.{attr} = GlobalAvgPool2d()")
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Flatten":
            init_lines.append(f"        self.{attr} = KerasFlatten()")
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Reshape":
            out_shape = val_result.nodes[nid].output_shape or p.get("target_shape", [])
            tshape = tuple(int(x) for x in out_shape)
            init_lines.append(f"        self.{attr} = KerasReshape(target_shape={tshape!r})")
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Dropout":
            init_lines.append(f"        self.{attr} = nn.Dropout(p={float(p.get('rate', 0.3))!r})")
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "BatchNormalization":
            init_lines.append(
                f"        self.{attr} = ChannelsLastBatchNorm("
                f"num_features={in_last}, "
                f"momentum={float(p.get('momentum', 0.99))!r}, "
                f"epsilon={float(p.get('epsilon', 0.001))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "LayerNormalization":
            init_lines.append(
                f"        self.{attr} = nn.LayerNorm({in_last}, eps={float(p.get('epsilon', 0.001))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Activation":
            init_lines.append(f"        self.{attr} = make_activation({str(p.get('activation', 'relu'))!r})")
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "LeakyReLU":
            init_lines.append(
                f"        self.{attr} = nn.LeakyReLU(negative_slope={float(p.get('negative_slope', 0.2))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Embedding":
            raw_dim = p.get("input_dim", "auto")
            in_dim = meta.vocab_size if raw_dim == "auto" or raw_dim is None else int(raw_dim)
            out_dim = int(p.get("output_dim", 64))
            init_lines.append(
                f"        self.{attr} = ChannelsLastEmbedding("
                f"input_dim={in_dim}, output_dim={out_dim}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "LSTM":
            init_lines.append(
                f"        self.{attr} = LSTMLayer("
                f"in_features={in_last}, units={int(p.get('units', 64))}, "
                f"return_sequences={bool(p.get('return_sequences', False))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "GRU":
            init_lines.append(
                f"        self.{attr} = GRULayer("
                f"in_features={in_last}, units={int(p.get('units', 64))}, "
                f"return_sequences={bool(p.get('return_sequences', False))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Bidirectional":
            init_lines.append(
                f"        self.{attr} = BiRNNLayer("
                f"cell={str(p.get('cell', 'lstm')).lower()!r}, "
                f"in_features={in_last}, units={int(p.get('units', 64))}, "
                f"return_sequences={bool(p.get('return_sequences', False))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        {v} = self.{attr}({inc_vars[0]})")
        elif ntype == "Add":
            expr = " + ".join(inc_vars)
            fwd_lines.append(f"        {v} = {expr}")
        elif ntype == "Concatenate":
            args = ", ".join(inc_vars)
            fwd_lines.append(f"        {v} = torch.cat([{args}], dim=-1)")
        elif ntype == "Output":
            units = int(resolved["output_units"])
            init_lines.append(
                f"        self.{attr} = ChannelsLastDense("
                f"in_features={in_last}, units={units}, activation='linear', "
                f"use_bias={bool(p.get('use_bias', True))!r}, "
                f"kernel_initializer={str(p.get('kernel_initializer', 'glorot_uniform'))!r}, "
                f"l1={float(p.get('l1', 0.0))!r}, l2={float(p.get('l2', 0.0))!r})"
            )
            fwd_lines.append(f"        logits = self.{attr}({inc_vars[0]})")
            fwd_lines.append("        if return_logits:")
            fwd_lines.append("            return logits")
            fwd_lines.append("        return self._out_act(logits)")

    lines = [
        "from __future__ import annotations",
        "",
        "import torch",
        "import torch.nn as nn",
        "from mf_torch_layers import (",
        "    BiRNNLayer,",
        "    ChannelsLastAvgPool2d,",
        "    ChannelsLastBatchNorm,",
        "    ChannelsLastConv1d,",
        "    ChannelsLastConv2d,",
        "    ChannelsLastDense,",
        "    ChannelsLastEmbedding,",
        "    ChannelsLastMaxPool1d,",
        "    ChannelsLastMaxPool2d,",
        "    GRULayer,",
        "    GlobalAvgPool1d,",
        "    GlobalAvgPool2d,",
        "    KerasFlatten,",
        "    KerasReshape,",
        "    LSTMLayer,",
        "    make_activation,",
        ")",
        "",
        "",
        "class Net(nn.Module):",
        "    def __init__(self) -> None:",
        "        super().__init__()",
        *init_lines,
        "",
        "    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:",
        *fwd_lines,
        "",
        "",
        "def build_model() -> nn.Module:",
        "    return Net()",
        "",
    ]
    return "\n".join(lines)


def generate_torch_train_py(
    graph: Graph,
    meta: DatasetMeta,
    val_result: ValidationResult,
) -> str:
    trainer = next(n for n in graph.nodes if n.type == "Trainer")
    tp = trainer.params
    resolved = val_result.resolved

    opt_id = str(tp.get("optimizer", "adam"))
    opt_params = dict(tp.get("optimizer_params") or {})
    lr = float(tp.get("learning_rate", 0.001))
    loss = str(resolved["loss"])
    epochs = int(tp.get("epochs", 10))
    batch_size = int(tp.get("batch_size", 32))
    patience = int(tp.get("early_stopping_patience", 0))
    mixed = bool(tp.get("mixed_precision", False))
    seed = int(tp.get("seed", 42))

    return f'''from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from mf_torch_layers import compute_regularization_loss
from model_def import build_model


def make_optimizer(model: nn.Module):
    lr = {lr!r}
    params = {opt_params!r}
    opt = {opt_id!r}
    if opt == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(params.get("momentum", 0.0)),
            nesterov=bool(params.get("nesterov", False)),
        )
    if opt == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=float(params.get("weight_decay", 0.004)),
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(),
            lr=lr,
            alpha=float(params.get("rho", 0.9)),
            momentum=float(params.get("momentum", 0.0)),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt == "adagrad":
        return torch.optim.Adagrad(model.parameters(), lr=lr, eps=float(params.get("epsilon", 1e-7)))
    if opt == "adadelta":
        return torch.optim.Adadelta(
            model.parameters(),
            lr=lr,
            rho=float(params.get("rho", 0.95)),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt == "adamax":
        return torch.optim.Adamax(
            model.parameters(),
            lr=lr,
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    if opt == "nadam":
        return torch.optim.NAdam(
            model.parameters(),
            lr=lr,
            betas=(float(params.get("beta_1", 0.9)), float(params.get("beta_2", 0.999))),
            eps=float(params.get("epsilon", 1e-7)),
        )
    raise ValueError(f"Unsupported optimizer: {{opt}}")


def compute_loss(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor, loss_name: str, task: str, num_classes: int):
    out_act = getattr(model, "output_activation", "linear")
    if loss_name == "binary_crossentropy":
        if out_act == "sigmoid":
            logits = model(xb, return_logits=True)
            return F.binary_cross_entropy_with_logits(logits, yb.float().view_as(logits))
        probs = model(xb, return_logits=False).clamp(1e-7, 1.0 - 1e-7)
        return F.binary_cross_entropy(probs, yb.float().view_as(probs))
    if loss_name in ("sparse_categorical_crossentropy", "categorical_crossentropy"):
        if out_act == "softmax":
            logits = model(xb, return_logits=True)
            return F.cross_entropy(logits, yb.long().view(-1))
        probs = model(xb, return_logits=False).clamp(1e-7, 1.0 - 1e-7)
        return F.nll_loss(torch.log(probs), yb.long().view(-1))
    if loss_name == "kl_divergence":
        probs = model(xb, return_logits=False).clamp(1e-7, 1.0 - 1e-7)
        if task == "multiclass":
            target = F.one_hot(yb.long().view(-1), num_classes=num_classes).float()
        else:
            target = yb.float().view_as(probs)
        return F.kl_div(torch.log(probs), target, reduction="batchmean")
    preds = model(xb, return_logits=False)
    target = yb.float().view_as(preds)
    if loss_name == "mse":
        return F.mse_loss(preds, target)
    if loss_name == "mae":
        return F.l1_loss(preds, target)
    if loss_name == "huber":
        return F.huber_loss(preds, target)
    raise ValueError(f"Unsupported loss: {{loss_name}}")


def main():
    seed = {seed!r}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=here / "dataset.npz", help="Path to prepared dataset.npz")
    args = parser.parse_args()
    if not args.dataset.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {{args.dataset}}. Place dataset.npz beside train.py or pass --dataset <path>."
        )
    meta = json.loads((here / "meta.json").read_text()) if (here / "meta.json").exists() else {meta.model_dump()!r}
    data = np.load(args.dataset)
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_val = data["x_val"]
    y_val = data["y_val"]

    if meta.get("input_dtype") == "int32":
        xt = torch.from_numpy(x_train.astype("int64"))
        xv = torch.from_numpy(x_val.astype("int64"))
    else:
        scale = float(meta.get("scale", 1.0))
        xt = torch.from_numpy(x_train.astype("float32") * scale)
        xv = torch.from_numpy(x_val.astype("float32") * scale)

    yt = torch.from_numpy(y_train)
    yv = torch.from_numpy(y_val)

    train_loader = DataLoader(TensorDataset(xt, yt), batch_size={batch_size!r}, shuffle=True)
    val_loader = DataLoader(TensorDataset(xv, yv), batch_size={batch_size!r}, shuffle=False)

    model = build_model().to(device)
    optimizer = make_optimizer(model)
    use_amp = bool({mixed!r}) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    loss_name = {loss!r}
    task = meta.get("task", "multiclass")
    num_classes = int(meta.get("num_classes", 2))
    patience = {patience!r}
    best_val = float("inf")
    best_state = None
    wait = 0

    for epoch in range(1, {epochs!r} + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_val = compute_loss(model, xb, yb, loss_name, task, num_classes)
                reg = compute_regularization_loss(model)
                total = loss_val + reg
            if scaler is not None:
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                optimizer.step()
            train_loss += float(total.detach().item()) * xb.shape[0]
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                lv = compute_loss(model, xb, yb, loss_name, task, num_classes)
                reg = compute_regularization_loss(model)
                val_loss += float((lv + reg).item()) * xb.shape[0]
        val_loss /= len(val_loader.dataset)
        print(f"Epoch {{epoch}}/{epochs!r} - loss: {{train_loss:.4f}} - val_loss: {{val_loss:.4f}}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if patience > 0 and wait >= patience:
                break

    if patience > 0 and best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), here / "model_state.pt")
    print("Saved model_state.pt")


if __name__ == "__main__":
    main()
'''
