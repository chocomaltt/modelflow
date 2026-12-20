from __future__ import annotations

from typing import Any
from .exports import EXPORT_MATRIX

BOTH = ["tensorflow", "pytorch"]
TF_ONLY = ["tensorflow"]

ACTIVATIONS: list[dict[str, Any]] = [
    {"id": "linear", "label": "Linear (None)", "frameworks": BOTH},
    {"id": "relu", "label": "ReLU", "frameworks": BOTH},
    {"id": "relu6", "label": "ReLU6", "frameworks": BOTH},
    {"id": "elu", "label": "ELU", "frameworks": BOTH},
    {"id": "selu", "label": "SELU", "frameworks": BOTH},
    {"id": "sigmoid", "label": "Sigmoid", "frameworks": BOTH},
    {"id": "tanh", "label": "Tanh", "frameworks": BOTH},
    {"id": "softmax", "label": "Softmax", "frameworks": BOTH},
    {"id": "softplus", "label": "Softplus", "frameworks": BOTH},
    {"id": "softsign", "label": "Softsign", "frameworks": BOTH},
    {"id": "swish", "label": "Swish / SiLU", "frameworks": BOTH},
    {"id": "gelu", "label": "GELU", "frameworks": BOTH},
    {"id": "mish", "label": "Mish", "frameworks": BOTH},
]

OUTPUT_ACTIVATIONS: list[dict[str, Any]] = [
    {"id": "auto", "label": "Auto (from dataset task)", "frameworks": BOTH},
    {"id": "linear", "label": "Linear", "frameworks": BOTH},
    {"id": "sigmoid", "label": "Sigmoid", "frameworks": BOTH},
    {"id": "softmax", "label": "Softmax", "frameworks": BOTH},
    {"id": "tanh", "label": "Tanh", "frameworks": BOTH},
]

INITIALIZERS: list[dict[str, Any]] = [
    {"id": "glorot_uniform", "label": "Glorot Uniform (Xavier)", "frameworks": BOTH},
    {"id": "glorot_normal", "label": "Glorot Normal (Xavier)", "frameworks": BOTH},
    {"id": "he_uniform", "label": "He Uniform (Kaiming)", "frameworks": BOTH},
    {"id": "he_normal", "label": "He Normal (Kaiming)", "frameworks": BOTH},
    {"id": "lecun_normal", "label": "LeCun Normal", "frameworks": BOTH},
    {"id": "zeros", "label": "Zeros", "frameworks": BOTH},
    {"id": "ones", "label": "Ones", "frameworks": BOTH},
]

OPTIMIZERS: list[dict[str, Any]] = [
    {
        "id": "adam",
        "label": "Adam",
        "frameworks": BOTH,
        "params": [
            {"name": "beta_1", "kind": "float", "default": 0.9, "min": 0.0, "max": 0.9999, "step": 0.01, "help": "Exponential decay rate for 1st moment."},
            {"name": "beta_2", "kind": "float", "default": 0.999, "min": 0.0, "max": 0.99999, "step": 0.001, "help": "Exponential decay rate for 2nd moment."},
            {"name": "epsilon", "kind": "float", "default": 1e-7, "min": 1e-10, "max": 1e-2, "step": 1e-7, "help": "Numerical stability constant."},
        ],
    },
    {
        "id": "adamw",
        "label": "AdamW",
        "frameworks": BOTH,
        "params": [
            {"name": "weight_decay", "kind": "float", "default": 0.004, "min": 0.0, "max": 1.0, "step": 0.001, "help": "Decoupled weight decay coefficient."},
            {"name": "beta_1", "kind": "float", "default": 0.9, "min": 0.0, "max": 0.9999, "step": 0.01, "help": "Exponential decay rate for 1st moment."},
            {"name": "beta_2", "kind": "float", "default": 0.999, "min": 0.0, "max": 0.99999, "step": 0.001, "help": "Exponential decay rate for 2nd moment."},
            {"name": "epsilon", "kind": "float", "default": 1e-7, "min": 1e-10, "max": 1e-2, "step": 1e-7, "help": "Numerical stability constant."},
        ],
    },
    {
        "id": "sgd",
        "label": "SGD",
        "frameworks": BOTH,
        "params": [
            {"name": "momentum", "kind": "float", "default": 0.0, "min": 0.0, "max": 0.999, "step": 0.05, "help": "Momentum factor."},
            {"name": "nesterov", "kind": "bool", "default": False, "help": "Whether to apply Nesterov momentum."},
        ],
    },
    {
        "id": "rmsprop",
        "label": "RMSprop",
        "frameworks": BOTH,
        "params": [
            {"name": "rho", "kind": "float", "default": 0.9, "min": 0.0, "max": 0.999, "step": 0.01, "help": "Discounting factor for gradient history."},
            {"name": "momentum", "kind": "float", "default": 0.0, "min": 0.0, "max": 0.999, "step": 0.05, "help": "Momentum factor."},
            {"name": "epsilon", "kind": "float", "default": 1e-7, "min": 1e-10, "max": 1e-2, "step": 1e-7, "help": "Numerical stability constant."},
        ],
    },
    {
        "id": "adagrad",
        "label": "Adagrad",
        "frameworks": BOTH,
        "params": [
            {"name": "epsilon", "kind": "float", "default": 1e-7, "min": 1e-10, "max": 1e-2, "step": 1e-7, "help": "Numerical stability constant."},
        ],
    },
    {
        "id": "adadelta",
        "label": "Adadelta",
        "frameworks": BOTH,
        "params": [
            {"name": "rho", "kind": "float", "default": 0.95, "min": 0.0, "max": 0.999, "step": 0.01, "help": "Decay rate."},
            {"name": "epsilon", "kind": "float", "default": 1e-7, "min": 1e-10, "max": 1e-2, "step": 1e-7, "help": "Numerical stability constant."},
        ],
    },
    {
        "id": "adamax",
        "label": "Adamax",
        "frameworks": BOTH,
        "params": [
            {"name": "beta_1", "kind": "float", "default": 0.9, "min": 0.0, "max": 0.9999, "step": 0.01, "help": "Beta 1."},
            {"name": "beta_2", "kind": "float", "default": 0.999, "min": 0.0, "max": 0.99999, "step": 0.001, "help": "Beta 2."},
            {"name": "epsilon", "kind": "float", "default": 1e-7, "min": 1e-10, "max": 1e-2, "step": 1e-7, "help": "Numerical stability constant."},
        ],
    },
    {
        "id": "nadam",
        "label": "Nadam",
        "frameworks": BOTH,
        "params": [
            {"name": "beta_1", "kind": "float", "default": 0.9, "min": 0.0, "max": 0.9999, "step": 0.01, "help": "Beta 1."},
            {"name": "beta_2", "kind": "float", "default": 0.999, "min": 0.0, "max": 0.99999, "step": 0.001, "help": "Beta 2."},
            {"name": "epsilon", "kind": "float", "default": 1e-7, "min": 1e-10, "max": 1e-2, "step": 1e-7, "help": "Numerical stability constant."},
        ],
    },
    {
        "id": "lion",
        "label": "Lion (TensorFlow only)",
        "frameworks": TF_ONLY,
        "params": [
            {"name": "beta_1", "kind": "float", "default": 0.9, "min": 0.0, "max": 0.9999, "step": 0.01, "help": "Beta 1."},
            {"name": "beta_2", "kind": "float", "default": 0.99, "min": 0.0, "max": 0.99999, "step": 0.01, "help": "Beta 2."},
        ],
    },
]

LOSSES: list[dict[str, Any]] = [
    {"id": "auto", "label": "Auto (from dataset task)", "frameworks": BOTH},
    {"id": "binary_crossentropy", "label": "Binary Crossentropy", "frameworks": BOTH},
    {"id": "categorical_crossentropy", "label": "Categorical Crossentropy (one-hot)", "frameworks": BOTH},
    {"id": "sparse_categorical_crossentropy", "label": "Sparse Categorical Crossentropy (int labels)", "frameworks": BOTH},
    {"id": "mse", "label": "Mean Squared Error (MSE)", "frameworks": BOTH},
    {"id": "mae", "label": "Mean Absolute Error (MAE)", "frameworks": BOTH},
    {"id": "huber", "label": "Huber Loss", "frameworks": BOTH},
    {"id": "kl_divergence", "label": "KL Divergence", "frameworks": BOTH},
]

METRICS: list[dict[str, Any]] = [
    {"id": "auto", "label": "Auto", "frameworks": BOTH},
    {"id": "accuracy", "label": "Accuracy", "frameworks": BOTH},
    {"id": "mae", "label": "MAE", "frameworks": BOTH},
    {"id": "mse", "label": "MSE", "frameworks": BOTH},
]


def _common_reg_params() -> list[dict[str, Any]]:
    return [
        {"name": "use_bias", "kind": "bool", "default": True, "help": "Include a learnable bias vector."},
        {"name": "kernel_initializer", "kind": "choice", "options_ref": "initializers", "default": "glorot_uniform", "help": "Weight matrix initializer."},
        {"name": "l1", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L1 regularization alpha."},
        {"name": "l2", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L2 regularization alpha (weight decay penalty)."},
    ]


LAYERS: list[dict[str, Any]] = [
    {
        "type": "Dataset",
        "category": "Input/Output",
        "label": "Dataset",
        "description": "Data input source providing training and validation splits.",
        "inputs": 0,
        "frameworks": BOTH,
        "params": [
            {"name": "dataset_id", "kind": "string", "default": "", "help": "Prepared dataset ID."},
        ],
    },
    {
        "type": "Dense",
        "category": "Core",
        "label": "Dense (Linear)",
        "description": "Fully connected layer applied along the last axis.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "units", "kind": "int", "default": 64, "min": 1, "max": 8192, "help": "Number of output neurons."},
            {"name": "activation", "kind": "choice", "options_ref": "activations", "default": "relu", "help": "Activation function."},
            *_common_reg_params(),
        ],
    },
    {
        "type": "Conv1D",
        "category": "Convolution",
        "label": "Conv1D",
        "description": "1D temporal convolution over sequence inputs (steps, channels).",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "filters", "kind": "int", "default": 32, "min": 1, "max": 4096, "help": "Number of output filters."},
            {"name": "kernel_size", "kind": "int", "default": 3, "min": 1, "max": 64, "help": "1D convolution window length."},
            {"name": "strides", "kind": "int", "default": 1, "min": 1, "max": 32, "help": "Stride length."},
            {"name": "padding", "kind": "choice", "options": ["same", "valid"], "default": "same", "help": "Padding mode."},
            {"name": "dilation_rate", "kind": "int", "default": 1, "min": 1, "max": 16, "help": "Dilation factor."},
            {"name": "activation", "kind": "choice", "options_ref": "activations", "default": "relu", "help": "Activation function."},
            *_common_reg_params(),
        ],
    },
    {
        "type": "Conv2D",
        "category": "Convolution",
        "label": "Conv2D",
        "description": "2D spatial convolution over image inputs (H, W, C).",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "filters", "kind": "int", "default": 32, "min": 1, "max": 4096, "help": "Number of output channels."},
            {"name": "kernel_size", "kind": "int_tuple", "len": 2, "default": [3, 3], "min": 1, "max": 32, "help": "Kernel height and width."},
            {"name": "strides", "kind": "int_tuple", "len": 2, "default": [1, 1], "min": 1, "max": 32, "help": "Vertical and horizontal stride."},
            {"name": "padding", "kind": "choice", "options": ["same", "valid"], "default": "same", "help": "Padding mode."},
            {"name": "dilation_rate", "kind": "int_tuple", "len": 2, "default": [1, 1], "min": 1, "max": 16, "help": "Dilation rates."},
            {"name": "activation", "kind": "choice", "options_ref": "activations", "default": "relu", "help": "Activation function."},
            *_common_reg_params(),
        ],
    },
    {
        "type": "MaxPooling1D",
        "category": "Pooling",
        "label": "MaxPooling1D",
        "description": "1D max pooling downsampling along sequence axis.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "pool_size", "kind": "int", "default": 2, "min": 1, "max": 32, "help": "Pooling window length."},
            {"name": "strides", "kind": "int", "default": 2, "min": 1, "max": 32, "help": "Pooling stride."},
            {"name": "padding", "kind": "choice", "options": ["valid", "same"], "default": "valid", "help": "Padding mode."},
        ],
    },
    {
        "type": "MaxPooling2D",
        "category": "Pooling",
        "label": "MaxPooling2D",
        "description": "2D max pooling downsampling over spatial dims.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "pool_size", "kind": "int_tuple", "len": 2, "default": [2, 2], "min": 1, "max": 32, "help": "Pooling window size."},
            {"name": "strides", "kind": "int_tuple", "len": 2, "default": [2, 2], "min": 1, "max": 32, "help": "Pooling strides."},
            {"name": "padding", "kind": "choice", "options": ["valid", "same"], "default": "valid", "help": "Padding mode."},
        ],
    },
    {
        "type": "AveragePooling2D",
        "category": "Pooling",
        "label": "AveragePooling2D",
        "description": "2D average pooling over spatial dims.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "pool_size", "kind": "int_tuple", "len": 2, "default": [2, 2], "min": 1, "max": 32, "help": "Pooling window size."},
            {"name": "strides", "kind": "int_tuple", "len": 2, "default": [2, 2], "min": 1, "max": 32, "help": "Pooling strides."},
            {"name": "padding", "kind": "choice", "options": ["valid", "same"], "default": "valid", "help": "Padding mode."},
        ],
    },
    {
        "type": "GlobalAveragePooling1D",
        "category": "Pooling",
        "label": "GlobalAvgPool1D",
        "description": "Averages across the time/sequence dimension.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [],
    },
    {
        "type": "GlobalAveragePooling2D",
        "category": "Pooling",
        "label": "GlobalAvgPool2D",
        "description": "Averages across height and width spatial dimensions.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [],
    },
    {
        "type": "Flatten",
        "category": "Reshape",
        "label": "Flatten",
        "description": "Flattens all non-batch dimensions into a 1D vector.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [],
    },
    {
        "type": "Reshape",
        "category": "Reshape",
        "label": "Reshape",
        "description": "Reshapes tensor to target_shape (excluding batch dim).",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "target_shape", "kind": "int_list", "default": [28, 28, 1], "help": "Target shape excluding batch dimension (one -1 allowed)."},
        ],
    },
    {
        "type": "Dropout",
        "category": "Regularization",
        "label": "Dropout",
        "description": "Randomly zeroes a fraction of input units during training.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "rate", "kind": "float", "default": 0.3, "min": 0.0, "max": 0.95, "step": 0.05, "help": "Fraction of input units to drop."},
        ],
    },
    {
        "type": "BatchNormalization",
        "category": "Normalization",
        "label": "BatchNorm",
        "description": "Normalizes activations across batch along the last (channel) axis.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "momentum", "kind": "float", "default": 0.99, "min": 0.0, "max": 0.9999, "step": 0.01, "help": "Moving average momentum (Keras convention)."},
            {"name": "epsilon", "kind": "float", "default": 0.001, "min": 1e-7, "max": 0.1, "step": 0.0001, "help": "Variance epsilon."},
        ],
    },
    {
        "type": "LayerNormalization",
        "category": "Normalization",
        "label": "LayerNorm",
        "description": "Normalizes activations across the last feature axis.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "epsilon", "kind": "float", "default": 0.001, "min": 1e-7, "max": 0.1, "step": 0.0001, "help": "Variance epsilon."},
        ],
    },
    {
        "type": "Activation",
        "category": "Core",
        "label": "Activation",
        "description": "Standalone activation function layer.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "activation", "kind": "choice", "options_ref": "activations", "default": "relu", "help": "Activation function."},
        ],
    },
    {
        "type": "LeakyReLU",
        "category": "Core",
        "label": "LeakyReLU",
        "description": "Leaky rectified linear unit with configurable negative slope (alpha).",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "negative_slope", "kind": "float", "default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "help": "Slope for negative inputs (alpha)."},
        ],
    },
    {
        "type": "Embedding",
        "category": "Sequence",
        "label": "Embedding",
        "description": "Maps integer token IDs to dense vectors.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "input_dim", "kind": "int_auto", "default": "auto", "min": 2, "max": 500000, "help": "Vocabulary size ('auto' uses prepared dataset vocab_size)."},
            {"name": "output_dim", "kind": "int", "default": 64, "min": 2, "max": 2048, "help": "Embedding vector dimension."},
            {"name": "l1", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L1 regularization alpha."},
            {"name": "l2", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L2 regularization alpha."},
        ],
    },
    {
        "type": "LSTM",
        "category": "Sequence",
        "label": "LSTM",
        "description": "Long Short-Term Memory recurrent layer.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "units", "kind": "int", "default": 64, "min": 1, "max": 2048, "help": "Hidden state size."},
            {"name": "return_sequences", "kind": "bool", "default": False, "help": "Return full sequence or only the last output step."},
            {"name": "kernel_initializer", "kind": "choice", "options_ref": "initializers", "default": "glorot_uniform", "help": "Input kernel initializer."},
            {"name": "l1", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L1 regularization alpha."},
            {"name": "l2", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L2 regularization alpha."},
        ],
    },
    {
        "type": "GRU",
        "category": "Sequence",
        "label": "GRU",
        "description": "Gated Recurrent Unit layer (reset_after=True).",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "units", "kind": "int", "default": 64, "min": 1, "max": 2048, "help": "Hidden state size."},
            {"name": "return_sequences", "kind": "bool", "default": False, "help": "Return full sequence or only the last output step."},
            {"name": "kernel_initializer", "kind": "choice", "options_ref": "initializers", "default": "glorot_uniform", "help": "Input kernel initializer."},
            {"name": "l1", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L1 regularization alpha."},
            {"name": "l2", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L2 regularization alpha."},
        ],
    },
    {
        "type": "Bidirectional",
        "category": "Sequence",
        "label": "Bidirectional RNN",
        "description": "Bidirectional LSTM or GRU wrapper (concatenated outputs).",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "cell", "kind": "choice", "options": ["lstm", "gru"], "default": "lstm", "help": "Wrapped RNN cell type."},
            {"name": "units", "kind": "int", "default": 64, "min": 1, "max": 2048, "help": "Hidden units per direction (output is 2*units)."},
            {"name": "return_sequences", "kind": "bool", "default": False, "help": "Return full sequence or only last step."},
            {"name": "kernel_initializer", "kind": "choice", "options_ref": "initializers", "default": "glorot_uniform", "help": "Input kernel initializer."},
            {"name": "l1", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L1 regularization alpha."},
            {"name": "l2", "kind": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001, "help": "L2 regularization alpha."},
        ],
    },
    {
        "type": "Add",
        "category": "Merge",
        "label": "Add",
        "description": "Element-wise sum of multiple incoming branches of identical shape.",
        "inputs": "many",
        "frameworks": BOTH,
        "params": [],
    },
    {
        "type": "Concatenate",
        "category": "Merge",
        "label": "Concatenate",
        "description": "Concatenates multiple incoming branches along the last axis.",
        "inputs": "many",
        "frameworks": BOTH,
        "params": [
            {"name": "axis", "kind": "int", "default": -1, "min": -1, "max": -1, "help": "Concatenation axis (-1 = last/channel axis)."},
        ],
    },
    {
        "type": "Output",
        "category": "Input/Output",
        "label": "Output",
        "description": "Final prediction head (auto-sized from dataset task unless overridden).",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "units", "kind": "int_auto", "default": "auto", "min": 1, "max": 8192, "help": "Number of output units ('auto' resolves from dataset)."},
            {"name": "activation", "kind": "choice", "options_ref": "output_activations", "default": "auto", "help": "Output activation ('auto' resolves from dataset)."},
            *_common_reg_params(),
        ],
    },
    {
        "type": "Trainer",
        "category": "Input/Output",
        "label": "Trainer",
        "description": "Configures framework, optimizer, loss, training loop, save formats, and quantization.",
        "inputs": 1,
        "frameworks": BOTH,
        "params": [
            {"name": "framework", "kind": "choice", "options": ["tensorflow", "pytorch"], "default": "tensorflow", "help": "Training runtime framework."},
            {"name": "optimizer", "kind": "choice", "options_ref": "optimizers", "default": "adam", "help": "Optimization algorithm."},
            {"name": "optimizer_params", "kind": "object", "default": {"beta_1": 0.9, "beta_2": 0.999, "epsilon": 1e-7}, "help": "Optimizer-specific hyperparameters."},
            {"name": "learning_rate", "kind": "float", "default": 0.001, "min": 1e-7, "max": 10.0, "step": 0.0001, "help": "Learning rate (alpha)."},
            {"name": "loss", "kind": "choice", "options_ref": "losses", "default": "auto", "help": "Training objective loss function."},
            {"name": "metrics", "kind": "multi_choice", "options_ref": "metrics", "default": ["auto"], "help": "Evaluation metrics."},
            {"name": "epochs", "kind": "int", "default": 10, "min": 1, "max": 500, "help": "Maximum training epochs."},
            {"name": "batch_size", "kind": "int", "default": 32, "min": 1, "max": 4096, "help": "Samples per gradient step."},
            {"name": "early_stopping_patience", "kind": "int", "default": 0, "min": 0, "max": 100, "help": "Stop early if val_loss does not improve (0 disables)."},
            {"name": "mixed_precision", "kind": "bool", "default": False, "help": "Enable FP16 mixed precision training on GPU."},
            {"name": "seed", "kind": "int", "default": 42, "min": 0, "max": 2147483647, "help": "Random seed."},
            {"name": "exports", "kind": "exports", "default": [{"format": "keras", "quantization": "none", "options": {}}], "help": "Model save formats and quantization settings."},
        ],
    },
]

LAYER_BY_TYPE: dict[str, dict[str, Any]] = {layer["type"]: layer for layer in LAYERS}
ACTIVATION_BY_ID: dict[str, dict[str, Any]] = {a["id"]: a for a in ACTIVATIONS}
OUTPUT_ACTIVATION_BY_ID: dict[str, dict[str, Any]] = {a["id"]: a for a in OUTPUT_ACTIVATIONS}
INITIALIZER_BY_ID: dict[str, dict[str, Any]] = {i["id"]: i for i in INITIALIZERS}
OPTIMIZER_BY_ID: dict[str, dict[str, Any]] = {o["id"]: o for o in OPTIMIZERS}
LOSS_BY_ID: dict[str, dict[str, Any]] = {l["id"]: l for l in LOSSES}
METRIC_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in METRICS}


def get_layer_spec(layer_type: str) -> dict[str, Any] | None:
    return LAYER_BY_TYPE.get(layer_type)


def default_params(layer_type: str) -> dict[str, Any]:
    spec = LAYER_BY_TYPE.get(layer_type)
    if not spec:
        return {}
    out: dict[str, Any] = {}
    for p in spec["params"]:
        val = p["default"]
        if isinstance(val, (list, dict)):
            import copy
            out[p["name"]] = copy.deepcopy(val)
        else:
            out[p["name"]] = val
    return out


def get_catalog(capabilities: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "layers": LAYERS,
        "activations": ACTIVATIONS,
        "output_activations": OUTPUT_ACTIVATIONS,
        "initializers": INITIALIZERS,
        "optimizers": OPTIMIZERS,
        "losses": LOSSES,
        "metrics": METRICS,
        "exports": EXPORT_MATRIX,
        "capabilities": capabilities or {},
    }
