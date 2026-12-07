#!/usr/bin/env bash
# Fine-tune Laya on Claude's labels. Runs on the GPU box.
#
#   bash scripts/train.sh data/split/train.jsonl runs/ft-full
#   bash scripts/train.sh data/split/train_400.jsonl runs/ft-400 --seed 1
#
# What it sets, and why:
#   --base english          convaiinnovations/laya (ModernBERT-large, 421M parameters)
#   --loss rlcd             trains on Claude's probabilities, not just its answers
#   --micro-batch 8 x --grad-accum 2
#                           an effective batch of 16, so a small label set still gets
#                           enough optimizer updates (the upstream default of 64 starves
#                           runs under ~2,000 rows)
#   --epochs                picked so every run gets about 300 optimizer updates,
#                           between 4 and 20 epochs
#   --max-len 384           a lead is ~100 to 250 tokens; shorter is faster
# Anything after the second argument goes straight to laya-train and wins.
set -euo pipefail
DATA="${1:?usage: train.sh <train.jsonl> <out_dir> [laya-train flags]}"
OUT="${2:?usage: train.sh <train.jsonl> <out_dir> [laya-train flags]}"
shift 2
ROWS=$(grep -c . "$DATA")
EPOCHS=$(python3 -c "import math; per=math.ceil(math.ceil($ROWS*0.9/8)/2); print(min(20, max(4, math.ceil(300/per))))")
mkdir -p "$(dirname "$OUT")"
echo "training on $ROWS rows for $EPOCHS epochs -> $OUT"
laya-train --data "$DATA" --base english --out "$OUT" --loss rlcd \
  --epochs "$EPOCHS" --micro-batch 8 --grad-accum 2 --max-len 384 "$@" 2>&1 | tee "$OUT.log"
