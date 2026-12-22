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
	@nvidia_libs=""; \
	tf_bin=$$(dirname "$(TF_PY)"); \
	if [ "$$(basename "$$tf_bin")" = "bin" ]; then \
		tf_venv=$$(cd "$$(dirname "$$tf_bin")" 2>/dev/null && pwd -P) || tf_venv=""; \
		if [ -n "$$tf_venv" ] && [ "$$tf_venv" != "/" ]; then \
			for d in "$$tf_venv"/lib/python*/site-packages/nvidia/*/lib "$$tf_venv"/lib64/python*/site-packages/nvidia/*/lib; do \
				if [ -d "$$d" ]; then \
					rd=$$(cd "$$d" 2>/dev/null && pwd -P) || continue; \
					case "$$rd" in "$$tf_venv"/*) ;; *) continue ;; esac; \
					case ":$$nvidia_libs:" in *":$$rd:"*) ;; *) nvidia_libs="$${nvidia_libs:+$$nvidia_libs:}$$rd" ;; esac; \
				fi; \
			done; \
		fi; \
	fi; \
	if [ -n "$$nvidia_libs" ]; then \
		export LD_LIBRARY_PATH="$$nvidia_libs$${LD_LIBRARY_PATH:+:$$LD_LIBRARY_PATH}"; \
	fi; \
	cd backend && PYTHONPATH="$(ROOT)/backend" "$(TF_PY)" -m pytest tests/tf -q

test-torch:
	cd backend && PYTHONPATH=$(ROOT)/backend $(TORCH_PY) -m pytest tests/torch -q

test-web:
	cd frontend && npx tsc -b --noEmit && npm run lint && npx vitest run

test: test-api test-tf test-torch test-web

e2e:
	cd frontend && node e2e/modelflow.spec.mjs
