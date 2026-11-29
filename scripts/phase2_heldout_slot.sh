#!/bin/sh
# Run one pre-registered time slot of round 3: linear-k, adaptive-k and (k <= 3) single-k concurrently.
#   sh scripts/phase2_heldout_slot.sh 1
set -u
k="$1"; root="${RL_HELDOUT_ROOT:-$HOME/rl-phase2-heldout}"; mkdir -p "$root/logs"
cd "$(dirname "$0")/.."
uv run python scripts/phase2_real_heldout.py run linear "$k" > "$root/logs/linear-$k.log" 2>&1 &
sleep 5
uv run python scripts/phase2_real_heldout.py run adaptive "$k" > "$root/logs/adaptive-$k.log" 2>&1 &
[ "$k" -le 3 ] && uv run python scripts/phase2_real_heldout.py single "$k" > "$root/logs/single-$k.log" 2>&1 &
wait
echo "slot $k done"; tail -n 2 "$root"/logs/*-"$k".log
