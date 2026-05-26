#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
    echo "Usage: $0 <map_path>"
    exit 1
fi

SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
EVAL_SCRIPT="${SCRIPT_DIR}/run_evaluation_stable_fair.sh"
MAP_PATH="$1"

if [[ ! -f "$EVAL_SCRIPT" ]]; then
    echo "Error: evaluation script not found: $EVAL_SCRIPT" >&2
    exit 1
fi

# Space-separated PROVIDER:model pairs.
# Example:
#   MODEL_PROVIDER_PAIRS="QWEN:qwen-plus API_YI:gemini-2.5-flash-lite" \
#     bash run_all_model_stable_fair.sh custom_map/15x15_comm_v2.json
MODEL_PROVIDER_PAIRS="${MODEL_PROVIDER_PAIRS:-QWEN:qwen-plus}"
RUN_IN_TMUX="${RUN_IN_TMUX:-1}"
MODEL_DELAY_SECONDS="${MODEL_DELAY_SECONDS:-0}"

run_one_model() {
    local provider="$1"
    local model="$2"
    local map_name
    local session_raw
    local session_name
    local run_cmd

    map_name=$(basename "$MAP_PATH" .json)
    session_raw="eval_stable_fair_${map_name}_${model}"
    session_name=$(echo "$session_raw" | sed 's/[^A-Za-z0-9_-]/_/g')
    run_cmd="bash '$EVAL_SCRIPT' '$MAP_PATH' '$provider' '$model'"

    if [[ "$RUN_IN_TMUX" == "1" ]] && command -v tmux >/dev/null 2>&1; then
        if tmux has-session -t "$session_name" 2>/dev/null; then
            session_name="${session_name}_$(date +%s)"
        fi
        echo "Starting tmux session: $session_name"
        echo "Command: $run_cmd"
        tmux new-session -d -s "$session_name" "$run_cmd"
    else
        echo "Running in foreground: $provider/$model on $MAP_PATH"
        bash "$EVAL_SCRIPT" "$MAP_PATH" "$provider" "$model"
    fi
}

for pair in $MODEL_PROVIDER_PAIRS; do
    if [[ "$pair" != *:* ]]; then
        echo "Error: invalid MODEL_PROVIDER_PAIRS entry '$pair'. Expected PROVIDER:model." >&2
        exit 1
    fi
    provider="${pair%%:*}"
    model="${pair#*:}"
    run_one_model "$provider" "$model"
    sleep "$MODEL_DELAY_SECONDS"
done

echo "Dispatched all configured models for $MAP_PATH"
