.PHONY: help install install-conda prepare-models prepare-models-conda setup setup-conda serve serve-conda

.DEFAULT_GOAL := help

HOST ?= 0.0.0.0
PORT ?= 8000


# ===================
# Help
# ===================
help:
	@echo "OmniServe Realtime - Development Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install                               - Install pip dependencies"
	@echo "  make install-conda                         - Install all dependencies"
	@echo "  make prepare-models                        - Download models + build PT cache (uv)"
	@echo "  make prepare-models-conda                  - Download models + build PT cache (conda)"
	@echo ""
	@echo "Run:"
	@echo "  make serve HOST=0.0.0.0 PORT=8000          - Run server (uv)"
	@echo "  make serve-conda HOST=0.0.0.0 PORT=8000    - Run server (conda)"
	@echo ""


# ===================
# Setup & Development
# ===================
install:
	uv sync

install-conda: 
	uv pip install --system -e . --no-cache

prepare-models:
	uv run scripts/prepare_models.py

prepare-models-conda:
	python scripts/prepare_models.py

setup: prepare-models

setup-conda: prepare-models-conda

serve:
	uv run run_server.py --host $(HOST) --port $(PORT)

serve-conda:
	python run_server.py --host $(HOST) --port $(PORT)
