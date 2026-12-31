#!/usr/bin/env bash
set -euo pipefail

PYTHON="$(command -v python3)"
TMUX_BIN="$(command -v tmux || true)"
if [[ -z "${TMUX_BIN}" ]]; then
  echo "tmux not found in PATH" >&2
  exit 1
fi

TASK_TYPE="meeting"
DURATION=20
MAX_ROUNDS=5
CONVERSION=1

declare -A MODEL_PROVIDER_MAP
MODEL_PROVIDER_MAP=(
  ["qwen-plus-2025-09-11"]="QWEN"
  ["deepseek-v3.2-exp"]="QWEN"
  ["gemini-2.5-flash-lite-thinking"]="API_YI"
  ["gpt-5-nano"]="SUNAPI"
)

declare -A MODEL_SCRIPT_MAP
MODEL_SCRIPT_MAP=(
  ["qwen-plus-2025-09-11"]="simulate_meeting_qwen.py"
  ["deepseek-v3.2-exp"]="simulate_meeting_deepseek.py"
  ["gemini-2.5-flash-lite-thinking"]="simulate_meeting_gemini.py"
  ["gpt-5-nano"]="simulate_meeting_gpt.py"
)

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

#   ./run_meeting.sh <SCENARIO_DIR> [SESSION_PREFIX] [ATTACH_MODE] [SETTING_MODE]
#   ATTACH_MODE: auto | yes | no
#   SETTING_MODE: single | all
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <SCENARIO_DIR> [SESSION_PREFIX] [ATTACH_MODE:auto|yes|no] [SETTING_MODE:single|all]" >&2
  exit 1
fi

SCENARIO_INPUT="$1"
SCENARIO="$(cd "$SCENARIO_INPUT" && pwd)"
if [[ ! -d "$SCENARIO" ]]; then
  echo "Scenario dir not found: $SCENARIO_INPUT" >&2
  exit 1
fi

SESSION_PREFIX="${2:-meeting}"
ATTACH_MODE="${3:-auto}"
SETTING_MODE="${4:-single}"

case "$SETTING_MODE" in
  single)
    SETTINGS=("mem1_pro0:true:false")
    ;;
  all)
    SETTINGS=("mem0_pro0:false:false" "mem1_pro0:true:false" "mem1_pro1:true:true")
    ;;
  *)
    echo "Unknown SETTING_MODE: $SETTING_MODE (use single|all)" >&2
    exit 1
    ;;
esac

sanitize_name() {
  local s="$1"
  s="$(echo "$s" | tr '.-/: ' '_____' | tr -cd '[:alnum:]_')"
  echo "${s:0:40}"
}

escape_squotes() {
  sed "s/'/'\"'\"'/g"
}

attach_or_switch() {
  local session="$1"
  if [[ -n "${TMUX-}" ]]; then
    tmux switch-client -t "$session"
  else
    tmux attach -t "$session"
  fi
}

should_attach() {
  case "$ATTACH_MODE" in
    yes) return 0 ;;
    no)  return 1 ;;
    auto)
      [[ -t 1 ]]
      ;;
    *) echo "Unknown ATTACH_MODE: $ATTACH_MODE (use auto|yes|no)" >&2; exit 1 ;;
  esac
}

tmux_send_login_shell() {
  local target="$1"
  local raw_cmd="$2"
  local escaped
  escaped="$(printf "%s" "$raw_cmd" | escape_squotes)"

  tmux send-keys -t "$target" "bash -lc '$escaped'; exit" C-m
}

get_script_for_model() {
  local model="$1"
  local script="${MODEL_SCRIPT_MAP[$model]-}"
  if [[ -n "$script" ]]; then
    echo "$script"
    return 0
  fi

  case "$model" in
    *deepseek*) echo "simulate_meeting_deepseek.py" ;;
    *gemini*) echo "simulate_meeting_gemini.py" ;;
    *gpt*) echo "simulate_meeting_gpt.py" ;;
    *qwen*) echo "simulate_meeting_qwen.py" ;;
    *)
      return 1
      ;;
  esac
}

RUN_ID="$(date +%Y%m%d_%H%M%S_%N)"
SAFE_SCENARIO="$(sanitize_name "$(basename "$SCENARIO")")"
LOG_ROOT="$BASE_DIR/logs/$TASK_TYPE/$SAFE_SCENARIO/$RUN_ID"
mkdir -p "$LOG_ROOT"

echo ">>> BASE_DIR   : $BASE_DIR"
echo ">>> SCENARIO   : $SCENARIO"
echo ">>> LOG_ROOT   : $LOG_ROOT"
echo ">>> RUN_ID     : $RUN_ID"
echo ">>> ATTACH_MODE: $ATTACH_MODE"
echo ">>> SETTING_MODE: $SETTING_MODE"

FIRST_SESSION=""
for MODEL in "${!MODEL_PROVIDER_MAP[@]}"; do
  SAFE_MODEL="$(sanitize_name "$MODEL")"
  PROVIDER="${MODEL_PROVIDER_MAP[$MODEL]}"
  if ! SCRIPT_NAME="$(get_script_for_model "$MODEL")"; then
    echo "No simulate_meeting script mapped for model: $MODEL" >&2
    echo "Please add it to MODEL_SCRIPT_MAP in run_meeting.sh" >&2
    exit 1
  fi
  if [[ ! -f "$BASE_DIR/$SCRIPT_NAME" ]]; then
    echo "Script not found: $BASE_DIR/$SCRIPT_NAME (model: $MODEL)" >&2
    exit 1
  fi

  SESSION_NAME="${SESSION_PREFIX}_${SAFE_SCENARIO}_${SAFE_MODEL}_${RUN_ID}"
  WIN_NAME="${SAFE_MODEL}"

  echo ">>> Creating session for model: $MODEL"
  echo "    Session: $SESSION_NAME"

  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "Session already exists: $SESSION_NAME" >&2
    exit 1
  fi

  tmux new-session -d -s "$SESSION_NAME" -c "$BASE_DIR"
  tmux rename-window -t "${SESSION_NAME}:0" "$WIN_NAME"
  tmux set-option -t "$SESSION_NAME" remain-on-exit off >/dev/null 2>&1 || true
  if [[ -z "$FIRST_SESSION" ]]; then
    FIRST_SESSION="$SESSION_NAME"
  fi

  if [[ "${#SETTINGS[@]}" -gt 1 ]]; then
    for pane_idx in $(seq 1 $((${#SETTINGS[@]} - 1))); do
      tmux split-window -h -t "${SESSION_NAME}:${WIN_NAME}" -c "$BASE_DIR" >/dev/null
    done
    tmux select-layout -t "${SESSION_NAME}:${WIN_NAME}" tiled >/dev/null 2>&1 || true
  fi

  CMD_BASE="cd \"$BASE_DIR\" && exec \"$PYTHON\" \"$SCRIPT_NAME\" \
    --task-type \"$TASK_TYPE\" \
    --run-id \"$RUN_ID\" \
    --scenario-dir \"$SCENARIO\" \
    --t \"$DURATION\" \
    --max-rounds \"$MAX_ROUNDS\" \
    --conversion \"$CONVERSION\" \
    --model \"$MODEL\" \
    --provider \"$PROVIDER\""

  for idx in "${!SETTINGS[@]}"; do
    IFS=":" read -r SETTING_NAME MEMORY_FLAG PROTOCOL_FLAG <<< "${SETTINGS[$idx]}"
    LOG_FILE="$LOG_ROOT/${SAFE_MODEL}.${SETTING_NAME}.log"
    tmux_send_login_shell "${SESSION_NAME}:${WIN_NAME}.${idx}" \
      "$CMD_BASE --memory \"$MEMORY_FLAG\" --protocol \"$PROTOCOL_FLAG\" 2>&1 | tee -a \"$LOG_FILE\""
    echo ">>> Started $SETTING_NAME for $MODEL in session $SESSION_NAME (pane .$idx)"
    if [[ "$idx" -lt $((${#SETTINGS[@]} - 1)) ]]; then
      sleep 3
    fi
  done
done

echo ">>> All model sessions started."
echo ">>> Existing sessions:"
tmux ls || true

if should_attach; then
  if [[ -n "$FIRST_SESSION" ]]; then
    echo ">>> Switching/Attaching to: $FIRST_SESSION"
    attach_or_switch "$FIRST_SESSION" || true
  else
    echo ">>> No session created; skip tmux attach." >&2
  fi
else
  echo ">>> No TTY or ATTACH_MODE=no; skip tmux attach."
  echo ">>> You can manually attach later, e.g.: tmux attach -t <session_name>"
fi
