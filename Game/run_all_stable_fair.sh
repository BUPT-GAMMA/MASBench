#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
MODEL_SCRIPT="${SCRIPT_DIR}/run_all_model_stable_fair.sh"
MAP_LIST_FILE="${MAP_LIST_FILE:-}"
USE_AT="${USE_AT:-0}"
INITIAL_OFFSET_MINUTES="${INITIAL_OFFSET_MINUTES:-0}"
STAGGER_MINUTES="${STAGGER_MINUTES:-0}"
LOG_DIR="${SCRIPT_DIR}/.scheduler_logs"

if [[ ! -f "$MODEL_SCRIPT" ]]; then
    echo "Error: model runner not found: $MODEL_SCRIPT" >&2
    exit 1
fi

read_maps_from_file() {
    local file="$1"
    if [[ ! -f "$file" ]]; then
        echo "Error: map list not found: $file" >&2
        exit 1
    fi
    sed -e 's/#.*$//' -e '/^[[:space:]]*$/d' "$file"
}

declare -a maps_to_run
if [[ "$#" -gt 0 ]]; then
    maps_to_run=("$@")
elif [[ -n "$MAP_LIST_FILE" ]]; then
    if [[ "$MAP_LIST_FILE" != /* ]]; then
        MAP_LIST_FILE="${SCRIPT_DIR}/${MAP_LIST_FILE}"
    fi
    mapfile -t maps_to_run < <(read_maps_from_file "$MAP_LIST_FILE")
else
    echo "Usage: $0 <map_path> [map_path ...]" >&2
    echo "Or set MAP_LIST_FILE to a newline-delimited map list." >&2
    exit 1
fi

if [[ "${#maps_to_run[@]}" -eq 0 ]]; then
    echo "Error: no maps to run." >&2
    exit 1
fi

mkdir -p "$LOG_DIR"

current_offset="$INITIAL_OFFSET_MINUTES"
for map_path in "${maps_to_run[@]}"; do
    if [[ "$map_path" != /* ]]; then
        map_path="${SCRIPT_DIR}/${map_path}"
    fi
    if [[ ! -f "$map_path" ]]; then
        echo "Warning: missing map, skipped: $map_path" >&2
        continue
    fi

    if [[ "$USE_AT" == "1" ]]; then
        if ! command -v at >/dev/null 2>&1; then
            echo "Error: USE_AT=1 but 'at' is not installed." >&2
            exit 1
        fi
        map_base=$(basename "$map_path" .json)
        job_log="${LOG_DIR}/run_all_model_${map_base}_$(date +%s).log"
        schedule_time="now + ${current_offset} minutes"
        command_to_run="cd '$SCRIPT_DIR'; bash '$MODEL_SCRIPT' '$map_path' >> '$job_log' 2>&1"
        echo "$command_to_run" | at "$schedule_time"
        echo "Scheduled $map_path at $schedule_time"
        current_offset=$((current_offset + STAGGER_MINUTES))
    else
        bash "$MODEL_SCRIPT" "$map_path"
    fi
done

echo "Submitted all requested maps."
