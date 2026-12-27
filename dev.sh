#!/bin/sh
# Local workbench. The same lockfiles are used for the checkout and release archive.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
uv sync --frozen --no-install-project --no-build
[ -d web/node_modules ] || (cd web && npm ci)
"${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python" -m grounding_desk.cli serve &
api=$!
trap 'kill "$api" 2>/dev/null || :' EXIT
trap 'exit 0' INT TERM
until curl -fs -o /dev/null http://127.0.0.1:8765/api/benchmark; do
    kill -0 "$api" 2>/dev/null || wait "$api"
    sleep 0.1
done
(cd web && npm run dev -- --host 127.0.0.1 "$@")
