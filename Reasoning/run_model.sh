#!/bin/bash

# Run base and protocol experiments side by side in tmux.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <model-key> [optional runner arguments...]" >&2
    exit 1
fi
model=$1
shift
session="run_${model//[^A-Za-z0-9_-]/_}"
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Session $session already exists. Attach to it or choose a new name." >&2
    exit 1
fi
command=(python3 -m src.run_asymmetric_agents --model-key "$model" "$@")
printf -v base '%q ' "${command[@]}" --chat-style base
printf -v protocol '%q ' "${command[@]}" --chat-style protocol
tmux new-session -d -s "$session" -n compare -c "$directory"
tmux split-window -h -t "$session:compare" -c "$directory"
tmux select-pane -t "$session:compare" -L
left=$(tmux display-message -p -t "$session:compare" '#{pane_id}')
tmux select-pane -t "$session:compare" -R
right=$(tmux display-message -p -t "$session:compare" '#{pane_id}')
tmux send-keys -t "$left" -l "$base"
tmux send-keys -t "$left" Enter
tmux send-keys -t "$right" -l "$protocol"
tmux send-keys -t "$right" Enter
if [[ -z "${TMUX:-}" ]]; then
    tmux attach-session -t "$session"
else
    tmux switch-client -t "$session"
fi
