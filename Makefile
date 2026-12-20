.PHONY: setup dev-api dev-web build run test test-api test-tf test-torch test-web e2e

ROOT := $(shell pwd)
API_PY := $(ROOT)/backend/.venv/bin/python
TF_PY := $(ROOT)/backend/runtimes/tf/.venv/bin/python
TORCH_PY := $(ROOT)/backend/runtimes/torch/.venv/bin/python

setup:
	cd backend && uv venv .venv --python 3.13
	cd backend && uv pip install --python .venv/bin/python -r requirements-api.txt
	cd backend && uv venv runtimes/tf/.venv --python 3.13
	cd backend && uv pip install --python runtimes/tf/.venv/bin/python -r requirements-tf.txt
	-cd backend && uv pip install --python runtimes/tf/.venv/bin/python tf2onnx
	cd backend && uv venv runtimes/torch/.venv --python 3.13
	cd backend && uv pip install --python runtimes/torch/.venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
	cd backend && uv pip install --python runtimes/torch/.venv/bin/python -r requirements-torch.txt
	-cd backend && uv pip install --python runtimes/torch/.venv/bin/python onnxconverter-common
	-cd backend && uv pip install --python runtimes/torch/.venv/bin/python torchao
	cd frontend && npm ci

dev-api:
	cd backend && PYTHONPATH=$(ROOT)/backend .venv/bin/uvicorn app.main:app --reload --port 8000

dev-web:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

run:
	cd backend && PYTHONPATH=$(ROOT)/backend .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

test-api:
	cd backend && PYTHONPATH=$(ROOT)/backend $(API_PY) -m pytest tests/api -q

test-tf:
	cd backend && PYTHONPATH=$(ROOT)/backend $(TF_PY) -m pytest tests/tf -q

test-torch:
	cd backend && PYTHONPATH=$(ROOT)/backend $(TORCH_PY) -m pytest tests/torch -q

test-web:
	cd frontend && npx tsc --noEmit && npx vitest run

test: test-api test-tf test-torch test-web

e2e:
	cd backend && PYTHONPATH=$(ROOT)/backend $(API_PY) -m pytest tests/e2e -q
