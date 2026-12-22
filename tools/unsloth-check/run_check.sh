#!/usr/bin/env bash
# Run check-training inside the separate Unsloth environment without downloading
# weights or tokenizers. Adjust PYTHON/export paths as needed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-$ROOT/tools/unsloth-check/.venv/bin/python}"
RUN_ID="${1:-pilot}"
PROFILE="${2:-$ROOT/configs/training.yaml}"
EXPORT_DIR="${3:-$ROOT/runs/$RUN_ID/export}"
PYTHONPATH="$ROOT/src" "$PY" -m qwen_sg.cli check-training \
  --run-id "$RUN_ID" --profile "$PROFILE" --export-dir "$EXPORT_DIR"
