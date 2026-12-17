#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    score) shift; exec python -m rgraph_eval "$@" ;;
    da3) shift; exec python /pipeline/da3/container_scene.py "$@" ;;
    download-qwen) exec python /app/model_download.py ;;
    *) exec python /pipeline/cli.py "$@" ;;
esac
