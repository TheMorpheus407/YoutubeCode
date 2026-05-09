#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Source project-local .env if present (overrides anything in the parent shell).
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

# If MINIMAX_API_KEY isn't in .env, fall back to opencode's stored credential.
if [[ -z "${MINIMAX_API_KEY:-}" ]] && [[ -f /home/morpheus/.local/share/opencode/auth.json ]]; then
  export MINIMAX_API_KEY=$(python3 -c 'import json; print(json.load(open("/home/morpheus/.local/share/opencode/auth.json"))["minimax"]["key"])' 2>/dev/null || true)
fi

# Verify env vars
: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY (see .env.example)}"
: "${MINIMAX_API_KEY:?Set MINIMAX_API_KEY (see .env.example)}"

# Verify CLIs
command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
command -v codex  >/dev/null || { echo "codex CLI not found"; exit 1; }

# Create venv if missing, install deps. NixOS has python3.13 by default.
if [[ ! -d .venv ]]; then
  PY_BIN="$(command -v python3.13 || command -v python3.12 || command -v python3)"
  if [[ -z "${PY_BIN:-}" ]]; then echo "no python3 found"; exit 1; fi
  "$PY_BIN" -m venv .venv
  .venv/bin/pip install -e .
fi

exec .venv/bin/python -m src.runner "$@"
