#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
cd "$SCRIPT_DIR"

for _extra_path in "$HOME/miniconda3/condabin" "$HOME/miniconda3/bin" "/opt/conda/condabin" "/opt/conda/bin"; do
    if [[ -d "$_extra_path" && ":$PATH:" != *":${_extra_path}:"* ]]; then
        PATH="${_extra_path}:$PATH"
    fi
done
export PATH

resolve_default_conda_env() {
    if [[ -n "${CONDA_ENV_NAME:-}" ]]; then
        echo "${CONDA_ENV_NAME}"
        return 0
    fi
    if [[ -f "${SCRIPT_DIR}/environment.yml" ]]; then
        sed -n 's/^name:[[:space:]]*//p' "${SCRIPT_DIR}/environment.yml" | head -n 1
        return 0
    fi
    return 0
}

try_activate_conda_env() {
    local env_name="$1"
    local conda_sh=""
    local candidates=()

    if [[ -z "$env_name" ]]; then
        return 1
    fi

    if [[ -n "${CONDA_SH:-}" ]]; then
        candidates+=("${CONDA_SH}")
    fi
    candidates+=(
        "$HOME/miniconda3/etc/profile.d/conda.sh"
        "/opt/conda/etc/profile.d/conda.sh"
    )

    for conda_sh in "${candidates[@]}"; do
        if [[ -f "$conda_sh" ]]; then
            # shellcheck disable=SC1090
            if source "$conda_sh" >/dev/null 2>&1; then
                if conda activate "$env_name" >/dev/null 2>&1; then
                    return 0
                fi
            fi
        fi
    done
    return 1
}

resolve_python_bin() {
    local requested_bin="${PYTHON_BIN:-}"
    local default_env_name="$1"
    local candidate=""
    local env_candidates=()

    if [[ -n "$requested_bin" ]]; then
        if [[ -x "$requested_bin" ]]; then
            echo "$requested_bin"
            return 0
        fi
        if command -v "$requested_bin" >/dev/null 2>&1; then
            command -v "$requested_bin"
            return 0
        fi
        echo "❌ Error: PYTHON_BIN='$requested_bin' does not exist or is not executable." >&2
        return 1
    fi

    if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
        echo "${CONDA_PREFIX}/bin/python"
        return 0
    fi

    if [[ -n "$default_env_name" ]]; then
        env_candidates+=(
            "$HOME/miniconda3/envs/${default_env_name}/bin/python"
            "/opt/conda/envs/${default_env_name}/bin/python"
        )
    fi
    env_candidates+=(
        "$HOME/miniconda3/bin/python"
        "/opt/conda/bin/python"
        "/usr/bin/python3"
    )

    for candidate in "${env_candidates[@]}"; do
        if [[ -x "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done

    for candidate in python python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            command -v "$candidate"
            return 0
        fi
    done

    return 1
}

CONDA_ENV_TO_USE="$(resolve_default_conda_env)"
if [[ -n "$CONDA_ENV_TO_USE" ]]; then
    try_activate_conda_env "$CONDA_ENV_TO_USE" || true
fi

if ! PY_BIN="$(resolve_python_bin "$CONDA_ENV_TO_USE")"; then
    echo "❌ Error: No usable Python interpreter found." >&2
    exit 127
fi

if [ "$#" -ne 3 ]; then
    echo "❌ Error: Not enough arguments"
    echo "Usage: $0 <map_path> <provider> <model>"
    exit 1
fi

MAP_PATH=$1
PROVIDER=$2
MODEL=$3
MAP_NAME=$(basename "$MAP_PATH" .json)

export EVAL_LAUNCH_SCRIPT="${EVAL_LAUNCH_SCRIPT:-$0}"
export EVAL_LAUNCH_TS="${EVAL_LAUNCH_TS:-$(date +%s)}"
export CUSTOM_MAP_PATH="$MAP_PATH"
# Match the unified command. The run seed controls the environment and routing.
# Explicit model seeds are sent separately. Forward overrides to every phase equally.
generation_flags=(
    --temperature "${LLM_TEMPERATURE:-auto}"
    --top-p "${LLM_TOP_P:-auto}"
    --max-tokens "${LLM_MAX_TOKENS:-4096}"
)
if [[ -n "${LLM_MODEL_SEED:-}" ]]; then
    generation_flags+=(--model-seed "$LLM_MODEL_SEED")
fi

unset STRUCTURED_VIEW_MEMORY ENABLE_MESSAGE_MEMORY
unset SINGLE_MESSAGE_PER_ROUND SINGLE_MESSAGE_PROMPT_MODE RING_MODE
unset PROTOCOL_V2_ENABLED PROTOCOL_V2_AUTO PROTO_V2_FREE_ENABLE

echo "================================================="
echo "🚀 Starting stable_fair evaluation: map_${MAP_NAME}_${MODEL}"
echo "🗺️  Map: $CUSTOM_MAP_PATH"
echo "🤖 Provider: $PROVIDER"
echo "🧠 Model: $MODEL"
echo "🧩 Mode   : stable_fair preset family"
echo "================================================="
echo "📦 Python: $("$PY_BIN" -V 2>/dev/null || echo N/A)"
echo "🐍 Python Bin: $PY_BIN"
echo "🧪 Conda Env: ${CONDA_DEFAULT_ENV:-${CONDA_ENV_TO_USE:-none}}"
echo "📍 CWD: $(pwd)"
echo "👤 User: $(whoami)"
echo "Generation options ${generation_flags[*]}"

run_setting() {
    local setting_name="$1"
    local preset_name="$2"

    echo
    echo "-------------------------------------------------"
    echo "▶ Running stable_fair setting: ${setting_name}"
    echo "   preset=$preset_name"
    echo "-------------------------------------------------"

    export EVAL_LAUNCH_TAG="map_${MAP_NAME}_${MODEL}_${setting_name}"
    export MECHANISM_PRESET="$preset_name"
    # Leave VIEW_SIZE to eval.py's normal precedence: env override > JSON map > default.
    # Set VIEW_SIZE before invoking this script if a fixed cross-map view is desired.
    export VIEW_MEMORY_K="${VIEW_MEMORY_K:-8}"
    export VIEW_MEMORY_MAX_LINES="${VIEW_MEMORY_MAX_LINES:-8}"
    export KB_TTL_ROUNDS="${KB_TTL_ROUNDS:-8}"
    export KB_MEMORY_MAX_ENTRIES="${KB_MEMORY_MAX_ENTRIES:-8}"
    export KB_NEAREST_TABLES_K="${KB_NEAREST_TABLES_K:-1}"
    export KB_NEAREST_ITEMS_K="${KB_NEAREST_ITEMS_K:-2}"
    export RESPONSE_MEMORY_K="${RESPONSE_MEMORY_K:-3}"
    echo "   memory: view_k=${VIEW_MEMORY_K}, view_lines=${VIEW_MEMORY_MAX_LINES}, kb_ttl=${KB_TTL_ROUNDS}, kb_max=${KB_MEMORY_MAX_ENTRIES}, kb_hints=${KB_NEAREST_TABLES_K}/${KB_NEAREST_ITEMS_K}, response_k=${RESPONSE_MEMORY_K}"

    "$PY_BIN" eval.py --provider "$PROVIDER" --model "$MODEL" --seed "${RUN_SEED:-42}" "${generation_flags[@]}"
}

should_run_setting() {
    local setting_name="$1"
    local requested="${SETTINGS:-all}"
    local item=""

    if [[ "$requested" == "all" ]]; then
        return 0
    fi

    IFS=',' read -ra requested_items <<< "$requested"
    for item in "${requested_items[@]}"; do
        item="${item//[[:space:]]/}"
        if [[ "$item" == "$setting_name" ]]; then
            return 0
        fi
    done
    return 1
}

declare -a SETTING_NAMES=(
    "base"
    "memory_only"
    "all_random"
    "gate_llm"
    "protocol_all_random"
    "protocol_gate_llm"
)

declare -a SETTING_PRESETS=(
    "base"
    "stable_fair_memory_only"
    "stable_fair_all_random"
    "stable_fair_gate_llm"
    "stable_fair_protocol_all_random"
    "stable_fair_protocol_gate_llm"
)

for idx in "${!SETTING_NAMES[@]}"; do
    if should_run_setting "${SETTING_NAMES[$idx]}"; then
        run_setting "${SETTING_NAMES[$idx]}" "${SETTING_PRESETS[$idx]}"
    fi
done
