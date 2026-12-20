from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_activation(name: str) -> nn.Module:
    mapping = {
        "linear": nn.Identity,
        "relu": nn.ReLU,
        "relu6": nn.ReLU6,
        "elu": nn.ELU,
        "selu": nn.SELU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "softplus": nn.Softplus,
        "softsign": nn.Softsign,
        "swish": nn.SiLU,
        "gelu": nn.GELU,
        "mish": nn.Mish,
    }
    if name == "softmax":
        return nn.Softmax(dim=-1)
    cls = mapping.get(name)
    if cls is None:
        raise ValueError(f"Unsupported activation {name!r}")
    return cls()


def apply_initializer(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim < 2:
        if name == "ones":
            nn.init.ones_(tensor)
        else:
            nn.init.zeros_(tensor)
        return
    if name == "glorot_uniform":
        nn.init.xavier_uniform_(tensor)
    elif name == "glorot_normal":
        nn.init.xavier_normal_(tensor)
    elif name == "he_uniform":
        nn.init.kaiming_uniform_(tensor, nonlinearity="relu")
    elif name == "he_normal":
        nn.init.kaiming_normal_(tensor, nonlinearity="relu")
    elif name == "lecun_normal":
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(tensor)
        std = math.sqrt(1.0 / max(1, fan_in))
        nn.init.normal_(tensor, mean=0.0, std=std)
    elif name == "zeros":
        nn.init.zeros_(tensor)
    elif name == "ones":
        nn.init.ones_(tensor)
    else:
        nn.init.xavier_uniform_(tensor)


def _attach_reg(module: nn.Module, l1: float = 0.0, l2: float = 0.0) -> None:
    module._mf_l1 = float(l1)  # type: ignore[attr-defined]
    module._mf_l2 = float(l2)  # type: ignore[attr-defined]


class ChannelsLastDense(nn.Module):
    def __init__(
        self,
        in_features: int,
        units: int,
        activation: str = "relu",
        use_bias: bool = True,
        kernel_initializer: str = "glorot_uniform",
        l1: float = 0.0,
        l2: float = 0.0,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, units, bias=use_bias)
        apply_initializer(self.linear.weight, kernel_initializer)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)
        _attach_reg(self.linear, l1, l2)
        self.act = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.linear(x))


class ChannelsLastConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        filters: int,
        kernel_size: int = 3,
        strides: int = 1,
        padding: str = "same",
        dilation_rate: int = 1,
        activation: str = "relu",
        use_bias: bool = True,
        kernel_initializer: str = "glorot_uniform",
        l1: float = 0.0,
        l2: float = 0.0,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.strides = int(strides)
        self.padding = str(padding)
        self.dilation_rate = int(dilation_rate)
        self.conv = nn.Conv1d(
            in_channels,
            filters,
            kernel_size=self.kernel_size,
            stride=self.strides,
            padding=0,
            dilation=self.dilation_rate,
            bias=use_bias,
        )
        apply_initializer(self.conv.weight, kernel_initializer)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
        _attach_reg(self.conv, l1, l2)
        self.act = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, C) -> (B, C, T)
        x = x.permute(0, 2, 1)
        if self.padding == "same":
            n = x.shape[-1]
            out_len = (n + self.strides - 1) // self.strides
            pad_total = max(
                (out_len - 1) * self.strides
                + (self.kernel_size - 1) * self.dilation_rate
                + 1
                - n,
                0,
            )
            if pad_total > 0:
                pad_l = pad_total // 2
                pad_r = pad_total - pad_l
                x = F.pad(x, (pad_l, pad_r))
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        return self.act(x)


class ChannelsLastConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        filters: int,
        kernel_size: tuple[int, int] = (3, 3),
        strides: tuple[int, int] = (1, 1),
        padding: str = "same",
        dilation_rate: tuple[int, int] = (1, 1),
        activation: str = "relu",
        use_bias: bool = True,
        kernel_initializer: str = "glorot_uniform",
        l1: float = 0.0,
        l2: float = 0.0,
    ) -> None:
        super().__init__()
        self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self.strides = (int(strides[0]), int(strides[1]))
        self.padding = str(padding)
        self.dilation_rate = (int(dilation_rate[0]), int(dilation_rate[1]))
        self.conv = nn.Conv2d(
            in_channels,
            filters,
            kernel_size=self.kernel_size,
            stride=self.strides,
            padding=0,
            dilation=self.dilation_rate,
            bias=use_bias,
        )
        apply_initializer(self.conv.weight, kernel_initializer)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
        _attach_reg(self.conv, l1, l2)
        self.act = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, H, W, C) -> (B, C, H, W)
        x = x.permute(0, 3, 1, 2)
        if self.padding == "same":
            h, w = x.shape[-2], x.shape[-1]
            sh, sw = self.strides
            kh, kw = self.kernel_size
            dh, dw = self.dilation_rate
            out_h = (h + sh - 1) // sh
            out_w = (w + sw - 1) // sw
            pad_h = max((out_h - 1) * sh + (kh - 1) * dh + 1 - h, 0)
            pad_w = max((out_w - 1) * sw + (kw - 1) * dw + 1 - w, 0)
            if pad_h > 0 or pad_w > 0:
                x = F.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
        x = self.conv(x)
        x = x.permute(0, 2, 3, 1)
        return self.act(x)


class ChannelsLastMaxPool1d(nn.Module):
    def __init__(self, pool_size: int = 2, strides: int = 2, padding: str = "valid") -> None:
        super().__init__()
        self.pool_size = int(pool_size)
        self.strides = int(strides)
        self.padding = str(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        if self.padding == "same":
            n = x.shape[-1]
            out_len = (n + self.strides - 1) // self.strides
            pad_total = max((out_len - 1) * self.strides + self.pool_size - n, 0)
            if pad_total > 0:
                pad_l = pad_total // 2
                pad_r = pad_total - pad_l
                x = F.pad(x, (pad_l, pad_r), value=float("-inf"))
        x = F.max_pool1d(x, kernel_size=self.pool_size, stride=self.strides)
        return x.permute(0, 2, 1)


class ChannelsLastMaxPool2d(nn.Module):
    def __init__(
        self,
        pool_size: tuple[int, int] = (2, 2),
        strides: tuple[int, int] = (2, 2),
        padding: str = "valid",
    ) -> None:
        super().__init__()
        self.pool_size = (int(pool_size[0]), int(pool_size[1]))
        self.strides = (int(strides[0]), int(strides[1]))
        self.padding = str(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2)
        if self.padding == "same":
            h, w = x.shape[-2], x.shape[-1]
            sh, sw = self.strides
            ph, pw = self.pool_size
            out_h = (h + sh - 1) // sh
            out_w = (w + sw - 1) // sw
            pad_h = max((out_h - 1) * sh + ph - h, 0)
            pad_w = max((out_w - 1) * sw + pw - w, 0)
            if pad_h > 0 or pad_w > 0:
                x = F.pad(
                    x,
                    (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
                    value=float("-inf"),
                )
        x = F.max_pool2d(x, kernel_size=self.pool_size, stride=self.strides)
        return x.permute(0, 2, 3, 1)


class ChannelsLastAvgPool2d(nn.Module):
    def __init__(
        self,
        pool_size: tuple[int, int] = (2, 2),
        strides: tuple[int, int] = (2, 2),
        padding: str = "valid",
    ) -> None:
        super().__init__()
        self.pool_size = (int(pool_size[0]), int(pool_size[1]))
        self.strides = (int(strides[0]), int(strides[1]))
        self.padding = str(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2)
        if self.padding == "same":
            pad = (self.pool_size[0] // 2, self.pool_size[1] // 2)
            x = F.avg_pool2d(
                x,
                kernel_size=self.pool_size,
                stride=self.strides,
                padding=pad,
                count_include_pad=False,
            )
        else:
            x = F.avg_pool2d(x, kernel_size=self.pool_size, stride=self.strides)
        return x.permute(0, 2, 3, 1)


class GlobalAvgPool1d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)


class GlobalAvgPool2d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(1, 2))


class KerasFlatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)


class KerasReshape(nn.Module):
    def __init__(self, target_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.target_shape = tuple(int(d) for d in target_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], *self.target_shape)


class ChannelsLastBatchNorm(nn.Module):
    def __init__(self, num_features: int, momentum: float = 0.99, epsilon: float = 0.001) -> None:
        super().__init__()
        # Keras momentum=0.99 corresponds to PyTorch momentum = 1 - 0.99 = 0.01
        self.bn = nn.BatchNorm1d(
            num_features,
            eps=float(epsilon),
            momentum=max(0.0, min(1.0, 1.0 - float(momentum))),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return self.bn(x)
        if x.ndim == 3:
            return self.bn(x.permute(0, 2, 1)).permute(0, 2, 1)
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        out = self.bn(flat)
        return out.reshape(shape)


class ChannelsLastEmbedding(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, l1: float = 0.0, l2: float = 0.0) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(input_dim), int(output_dim))
        _attach_reg(self.emb, l1, l2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x.long())


class LSTMLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        units: int,
        return_sequences: bool = False,
        kernel_initializer: str = "glorot_uniform",
        l1: float = 0.0,
        l2: float = 0.0,
    ) -> None:
        super().__init__()
        self.return_sequences = bool(return_sequences)
        self.lstm = nn.LSTM(int(in_features), int(units), batch_first=True)
        apply_initializer(self.lstm.weight_ih_l0, kernel_initializer)
        _attach_reg(self.lstm, l1, l2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return out if self.return_sequences else out[:, -1, :]


class GRULayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        units: int,
        return_sequences: bool = False,
        kernel_initializer: str = "glorot_uniform",
        l1: float = 0.0,
        l2: float = 0.0,
    ) -> None:
        super().__init__()
        self.return_sequences = bool(return_sequences)
        self.gru = nn.GRU(int(in_features), int(units), batch_first=True)
        apply_initializer(self.gru.weight_ih_l0, kernel_initializer)
        _attach_reg(self.gru, l1, l2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return out if self.return_sequences else out[:, -1, :]


class BiRNNLayer(nn.Module):
    def __init__(
        self,
        cell: str,
        in_features: int,
        units: int,
        return_sequences: bool = False,
        kernel_initializer: str = "glorot_uniform",
        l1: float = 0.0,
        l2: float = 0.0,
    ) -> None:
        super().__init__()
        self.units = int(units)
        self.return_sequences = bool(return_sequences)
        cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = cls(int(in_features), self.units, batch_first=True, bidirectional=True)
        apply_initializer(self.rnn.weight_ih_l0, kernel_initializer)
        apply_initializer(self.rnn.weight_ih_l0_reverse, kernel_initializer)
        _attach_reg(self.rnn, l1, l2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        if self.return_sequences:
            return out
        return torch.cat([out[:, -1, : self.units], out[:, 0, self.units :]], dim=-1)


def compute_regularization_loss(model: nn.Module) -> torch.Tensor | float:
    total = 0.0
    for m in model.modules():
        l1 = getattr(m, "_mf_l1", 0.0)
        l2 = getattr(m, "_mf_l2", 0.0)
        if l1 == 0.0 and l2 == 0.0:
            continue
        for name, param in m.named_parameters(recurse=False):
            if "weight" in name:
                if l1 > 0.0:
                    total = total + l1 * param.abs().sum()
                if l2 > 0.0:
                    total = total + l2 * (param ** 2).sum()
    return total
