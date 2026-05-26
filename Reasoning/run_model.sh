#!/bin/bash

# Run base and protocol experiments side by side in tmux.
set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 <model-key> [optional args...]"
    exit 1
fi

MODEL_KEY="$1"
shift 

SAFE_MODEL_KEY="${MODEL_KEY//./_}"
SESSION_NAME="run_${SAFE_MODEL_KEY}"

MODE="context"
NUM_SAMPLES="-1"
MAX_ROUNDS="10"
MAX_TOKENS="4096"
SEED="42"
DATASET_PATH=""

EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --mode) MODE="$2"; shift 2 ;;
        --num-samples) NUM_SAMPLES="$2"; shift 2 ;;
        --max-rounds) MAX_ROUNDS="$2"; shift 2 ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --dataset-path) DATASET_PATH="$2"; shift 2 ;;
        *) 
            echo "Warning: unknown argument '$1'; passing it through to Python."
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift 
            ;;
    esac
done

BASE_CMD="python3 -m src.run_asymmetric_agents --model-key $MODEL_KEY --mode $MODE --num-samples $NUM_SAMPLES --max-rounds $MAX_ROUNDS --max-tokens $MAX_TOKENS --seed $SEED $EXTRA_ARGS"
if [ -n "$DATASET_PATH" ]; then
    BASE_CMD="$BASE_CMD --dataset-path $DATASET_PATH"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "Found existing tmux session '$SESSION_NAME'; deleting it."
    tmux kill-session -t "$SESSION_NAME"
    echo "Old session removed; creating a new one."
fi

tmux new-session -d -s "$SESSION_NAME" -n "exp_${SAFE_MODEL_KEY}" -c "$PROJECT_ROOT"

tmux send-keys -t "$SESSION_NAME:0.0" "$BASE_CMD --chat-style base" C-m

tmux split-window -h -t "$SESSION_NAME:0.0" -c "$PROJECT_ROOT"

tmux send-keys -t "$SESSION_NAME:0.1" "$BASE_CMD --chat-style protocol" C-m

tmux select-pane -t "$SESSION_NAME:0.0"

echo "Started tmux session: $SESSION_NAME"
echo "  Base (left): $MODE, Seed $SEED"
echo "  Protocol (right): $MODE, Seed $SEED"

if [ -z "$TMUX" ]; then
    tmux attach-session -t "$SESSION_NAME"
else
    tmux switch-client -t "$SESSION_NAME"
fi
