#!/usr/bin/env bash
# Host launcher for the shared extraction and scoring image.
set -Eeuo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="${RGRAPH_IMAGE:-rgraph-eval:local}"
gpu="${RGRAPH_GPU:-0}"
command="${1:-help}"
shift || true
case "$command" in
    build) exec docker build -t "$image" "$@" "$root" ;;
    generate|evaluate|score|download-qwen) ;;
    *) echo "Usage: $0 {build|download-qwen|generate|evaluate|score} [arguments]" >&2
       exit 2 ;;
esac
work="${RGRAPH_WORK:?Set RGRAPH_WORK to an external directory for inputs, models and runs}"
mkdir -p "$work"/{inputs,models,runs,cache}
work="$(cd "$work" && pwd)"
common=(--rm --user "$(id -u):$(id -g)" -e HOME=/tmp
    -v "$work/inputs:/inputs:ro" -v "$work/runs:/runs" -v "$work/cache:/cache")
case "$command" in
    download-qwen)
        exec docker run "${common[@]}" -e HF_TOKEN -v "$work/models:/models" "$image" download-qwen ;;
    score)
        exec docker run "${common[@]}" "$image" score "$@" ;;
esac

if [[ "$command" == evaluate ]]; then
    if (( $# < 4 )); then
        echo "Usage: $0 evaluate REF.mp4 PRED.mp4 GOAL RUN_NAME [score options]" >&2
        exit 2
    fi
    videos=("$1" "$2")
    goal=$3
    name=$4
    scenes=("/runs/$name/reference" "/runs/$name/prediction")
    shift 4
else
    if (( $# != 3 )); then
        echo "Usage: $0 generate VIDEO.mp4 GOAL RUN_NAME" >&2
        exit 2
    fi
    videos=("$1")
    goal=$2
    name=$3
    scenes=("/runs/$name")
    shift 3
fi

if [[ ! "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ || -e "$work/runs/$name" ]]; then
    echo "Choose an unused run name without directory separators." >&2
    exit 2
fi
for video in "${videos[@]}"; do
    if [[ ! -f "$work/inputs/$video" || "$video" == /* || "/$video/" == */../* ]]; then
        echo "Expected a video inside $work/inputs: $video" >&2
        exit 2
    fi
done

run_stage() {
    docker run "${common[@]}" "${options[@]}" -v "$work/models:/models:ro" "$image" "$@"
}

stop_server() {
    if [[ -n "${server:-}" ]]; then
        docker stop "$server" >/dev/null || true
        server=""
    fi
}

start_server() {
    # Only the client containers sharing this network namespace can reach Qwen.
    server="$(docker run --rm -d --gpus "device=$gpu" --ipc=host \
        -v "$work/models:/models:ro" -e HF_HUB_OFFLINE=1 \
        vllm/vllm-openai:v0.24.0 --model /models/qwen3.8-27b \
        --served-model-name Qwen/Qwen3.8-27B --host 127.0.0.1 --port 8000 \
        --dtype bfloat16 --max-model-len 32768 --max-num-seqs 1 \
        --gpu-memory-utilization 0.92 --limit-mm-per-prompt '{"image":30}')"
    for ((attempt=0; attempt<120; attempt++)); do
        if docker exec "$server" python3 -c \
            'from urllib.request import urlopen; urlopen("http://127.0.0.1:8000/v1/models", timeout=3)' \
            >/dev/null 2>&1; then
            return
        fi
        if ! docker inspect "$server" >/dev/null 2>&1; then break; fi
        sleep 5
    done
    docker logs --tail 50 "$server" || true
    echo "Qwen failed to start." >&2
    return 1
}

extract() {
    local scene stage index
    local -a options=()
    for index in "${!scenes[@]}"; do
        run_stage prepare --video "/inputs/${videos[index]}" --planning-goal "$goal" --output "${scenes[index]}"
    done
    for stage in entities sam graph da3 trajectory render validate; do
        options=()
        case "$stage" in
            entities|graph)
                start_server
                options=(--network "container:$server" -e INFERENCE_API_KEY=local)
                ;;
            sam|da3) options=(--gpus "device=$gpu" --ipc=host) ;;
        esac
        for scene in "${scenes[@]}"; do
            if [[ "$stage" == da3 ]]; then
                run_stage da3 --scene "$scene"
            else
                run_stage "$stage" --output "$scene"
            fi
        done
        stop_server
    done
}

trap stop_server EXIT
extract >&2
if [[ "$command" == evaluate ]]; then
    docker run "${common[@]}" "$image" score "${scenes[@]}" "$@"
else
    echo "$work/runs/$name"
fi
