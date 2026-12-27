.PHONY: help install test journeys benchmark protocol-b chain-audit crash-test compact-dsl model-check build-web serve dev

help:
	@echo "Grounding Desk — Developer Workflows"
	@echo "  make install      Sync Python 3.12 uv virtualenv & web npm dependencies"
	@echo "  make test         Run full pytest suite (unit, EDD, chain audit, WAL crash, security fuzz)"
	@echo "  make journeys     Run & verify all 16 multi-turn transaction journeys"
	@echo "  make benchmark    Run 105 x 8 Protocol A strict EDD replay benchmark"
	@echo "  make protocol-b   Run outward-only symmetric Protocol B consent benchmark"
	@echo "  make chain-audit  Run 6-stage end-to-end chain attribution (105 EDD + 16 TX)"
	@echo "  make crash-test   Run 100-trial 4-cut-point durable WAL crash recovery benchmark"
	@echo "  make compact-dsl  Run 1,320-pair lossless Compact Command DSL compression benchmark"
	@echo "  make model-check  Run exhaustive BFS state-space model checker (2,604 states / 5 invariants)"
	@echo "  make build-web    Build production Vue 3 + TypeScript workbench into web/dist"
	@echo "  make serve        Serve FastAPI + static Vue 3 workbench on http://127.0.0.1:8765"
	@echo "  make dev          Launch dual-process dev environment (FastAPI + Vite HMR)"

install:
	uv sync --python 3.12 --extra dev
	cd web && npm ci

test:
	uv run --frozen pytest -q

journeys:
	uv run --frozen gdesk journeys

benchmark:
	uv run --frozen gdesk benchmark

protocol-b:
	uv run --frozen gdesk protocol-b

chain-audit:
	uv run --frozen gdesk chain-audit

crash-test:
	uv run --frozen gdesk crash-test --trials 100

compact-dsl:
	uv run --frozen gdesk compact-dsl

model-check:
	uv run --frozen gdesk model-check --horizon 4

build-web:
	cd web && npm run build

serve:
	uv run --frozen gdesk serve --port 8765

dev:
	./dev.sh
