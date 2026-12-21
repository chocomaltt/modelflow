# ModelFlow — Visual ML/DL Studio

An n8n-style drag-and-drop web studio for designing, validating, training (GPU), quantizing, and exporting machine learning and deep learning models using either **TensorFlow/Keras** or **PyTorch**.

## Features

- **Visual DAG Canvas (React Flow 13)**: Drag layers onto the canvas, wire branches (`Add`, `Concatenate`), pan/zoom, undo/redo (`Ctrl+Z` / `Ctrl+Shift+Z`), autosave to `localStorage`, and import/export projects as `.json`.
- **Dual GPU Frameworks**: Switch between **TensorFlow/Keras 3** and **PyTorch (CUDA)** per project. Each training job runs in an isolated subprocess in its own virtual environment so GPU memory is freed after every run and conflicting NVIDIA wheels stay separated.
- **Channels-Last Shared Core (`mfcore`)**: One shape-inference and validation engine covers both frameworks (`(H, W, C)` images and `(steps, features)` sequences). Generated `model_def.py` files are executed directly by the runtimes—so downloaded code matches the trained model byte-for-byte.
- **Save Formats & Quantization Matrix**:
  | Framework | Format | Quantization Options |
  |---|---|---|
  | TensorFlow/Keras | `keras` (`.keras`) | `none`, `int8` |
  | TensorFlow/Keras | `h5` (`.h5`) | `none` |
  | TensorFlow/Keras | `savedmodel` (`.zip`) | `none` |
  | TensorFlow/Keras | `tflite` (`.tflite`) | `none`, `dynamic`, `float16`, `int8` (with optional `int8_io`) |
  | TensorFlow/Keras | `onnx` (`.onnx`, via `tf2onnx`) | `none`, `dynamic_int8`, `static_int8`, `float16` |
  | PyTorch | `pt_state_dict` (`.pt`) | `none`, `float16`, `bfloat16` |
  | PyTorch | `torchscript` (`.pt`) | `none`, `float16`, `dynamic_int8` |
  | PyTorch | `torch_export` (`.pt2`) | `none` |
  | PyTorch | `onnx` (`.onnx`) | `none`, `dynamic_int8`, `static_int8`, `float16` |
- **Multi-Source Datasets**: Built-in samples (Iris, Wine, Breast Cancer, Diabetes, California Housing, Titanic, MNIST, Fashion-MNIST, CIFAR-10, IMDB), direct HTTP/HTTPS URL, file upload (CSV/TSV/ZIP), Hugging Face Datasets, Kaggle (per-request credentials, never persisted server-side), and public Google Drive links.
- **Live Training & Suggestions**: Real-time WebSocket loss/metric charts, confusion matrix heatmap, export size/accuracy deltas, rule-based architecture diagnostics with 1-click fixes, starter templates, next-layer hints, and optional Gemini AI advice.

## Quick Start

```bash
make setup    # Create 3 Python 3.13 venvs + install frontend packages
make build    # Build React frontend into frontend/dist
make run      # Serve API + frontend on http://127.0.0.1:8000
```

For development with hot reload:
```bash
make dev-api  # FastAPI on :8000
make dev-web  # Vite on :5173 (proxies /api and /ws to :8000)
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MODELFLOW_DATA_DIR` | `./data` | Storage directory for datasets and training jobs |
| `MODELFLOW_MAX_DOWNLOAD_MB` | `1024` | Max download/upload size limit |
| `MODELFLOW_TF_PYTHON` | `backend/runtimes/tf/.venv/bin/python` | TensorFlow runtime Python executable |
| `MODELFLOW_TORCH_PYTHON` | `backend/runtimes/torch/.venv/bin/python` | PyTorch runtime Python executable |
| `GEMINI_API_KEY` | unset | Optional server-side Gemini key for AI suggestions |
| `GEMINI_MODEL` | `gemini-flash-latest` | Gemini model name |

## Adding a New Layer

1. Add the layer schema in `backend/mfcore/catalog.py`.
2. Add shape & parameter-count logic in `backend/mfcore/shapes.py`.
3. Add code emission in `backend/mfcore/codegen/keras_gen.py` and `backend/mfcore/codegen/torch_gen.py` (+ wrapper in `backend/mfcore/codegen/templates/mf_torch_layers.py` if needed).
4. Add a parity graph in `backend/tests/helpers.py` and run `make test`.

## Testing

```bash
make test     # Runs API pytest, TF parity/export pytest, PyTorch parity/export pytest, tsc, and vitest
```
