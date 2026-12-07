#!/usr/bin/env bash
# The label curve: how much each extra Claude label buys. Runs on the GPU box.
# Zero-shot first, then one fine-tune per training size, each scored on the same held-out leads.
#
#   bash scripts/curve.sh data/split "100 200 400 800 full"
#
# Writes results/zero_shot.* and results/ft-<size>.* (preds + metrics), and keeps runs/ft-<size>/.
set -euo pipefail
SPLIT="${1:-data/split}"
SIZES="${2:-100 200 400 800 full}"
HOLD="$SPLIT/holdout.jsonl"
mkdir -p results runs
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a results/curve.log; }

if [ ! -f results/zero_shot.metrics.json ]; then
  log "zero-shot"
  python scripts/evaluate.py --model english --holdout "$HOLD" --out results/zero_shot | tee -a results/curve.log
fi
for n in $SIZES; do
  data="$SPLIT/train_$n.jsonl"; [ "$n" = full ] && data="$SPLIT/train.jsonl"
  [ -f "results/ft-$n.metrics.json" ] && { log "ft-$n already done"; continue; }
  log "train ft-$n on $(grep -c . "$data") rows"
  start=$(date +%s)
  bash scripts/train.sh "$data" "runs/ft-$n" > /dev/null
  log "trained ft-$n in $(( $(date +%s) - start ))s"
  python scripts/evaluate.py --model "runs/ft-$n" --holdout "$HOLD" --out "results/ft-$n" | tee -a results/curve.log
done
log "curve done"
