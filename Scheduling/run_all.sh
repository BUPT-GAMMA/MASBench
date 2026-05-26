#!/bin/bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SCENARIOS=(
  "meeting/minutes_10/5days/4/1"
  "meeting/minutes_10/5days/4/2"
  "meeting/minutes_10/5days/4/3"
  "meeting/minutes_10/5days/4/4"
  "meeting/minutes_10/5days/4/5"
  "meeting/minutes_10/5days/4/6"
  "meeting/minutes_10/5days/4/7"
  "meeting/minutes_10/5days/4/8"
  "meeting/minutes_10/5days/4/9"
  "meeting/minutes_10/5days/4/10"
)

INTERVAL_MIN=10

for i in "${!SCENARIOS[@]}"; do
  SCENARIO="${SCENARIOS[$i]}"
  OFFSET=$(( i * INTERVAL_MIN ))

  if [[ "$SCENARIO" != meeting/* ]]; then
    echo "Unknown scenario root (expected meeting/*): $SCENARIO" >&2
    continue
  fi
  RUN_SCRIPT="./run_meeting.sh"

  if [[ "$OFFSET" -eq 0 ]]; then
    echo "cd \"$BASE_DIR\" && $RUN_SCRIPT \"$SCENARIO\" meeting no single >> run_all_at.log 2>&1" | at now
  else
    echo "cd \"$BASE_DIR\" && $RUN_SCRIPT \"$SCENARIO\" meeting no single >> run_all_at.log 2>&1" | at now + "$OFFSET" minutes
  fi

done

echo "Scheduled ${#SCENARIOS[@]} scenarios via at, spaced by ${INTERVAL_MIN} minutes."
