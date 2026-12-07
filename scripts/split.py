#!/usr/bin/env python3
"""Join leads with Claude's labels and split them into a training pool and a held-out set.

Writes, in --outdir:
  train.jsonl          every training row, in the JSONL shape laya-train reads (state, questions, gold)
  train_<N>.jsonl      the first N training rows, for a "how many labels do I need" curve
  holdout.jsonl        leads Laya never trains on. evaluate.py and calibrate.py score on these.

The held-out set is stratified, so it keeps Claude's keep/reject mix.

usage:
  python scripts/split.py --leads data/leads.jsonl --labels data/labels.jsonl --outdir data/split \
                          --holdout 700 --sizes 100,200,400,800
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lj  # noqa: E402


def train_row(lead, lab, q):
    pos, neg = q["positive"], q["negative"]
    p = lab[f"p_{pos}"]
    return {
        "id": lead["id"],
        "state": lj.lead_text(lead),
        "questions": lj.laya_questions(q),
        "gold": {q["id"]: {"probabilities": {pos: p, neg: round(1 - p, 4)}}},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leads", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--question", default=lj.DEFAULT_QUESTION)
    ap.add_argument("--holdout", type=int, default=600)
    ap.add_argument("--sizes", default="100,200,400,800")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    q = lj.load_question(a.question)
    labels = {r["id"]: r for r in lj.read_rows(a.labels)}
    leads = [l for l in lj.read_rows(a.leads) if l["id"] in labels]
    if len(leads) <= a.holdout:
        raise SystemExit(f"only {len(leads)} labelled leads; need more than --holdout {a.holdout}")

    rng = random.Random(a.seed)
    by_label = {}
    for l in leads:
        by_label.setdefault(labels[l["id"]]["label"], []).append(l)
    holdout = []
    for lab, group in sorted(by_label.items()):
        rng.shuffle(group)
        holdout += group[: round(a.holdout * len(group) / len(leads))]
    hold_ids = {l["id"] for l in holdout}
    pool = [l for l in leads if l["id"] not in hold_ids]
    rng.shuffle(pool)

    os.makedirs(a.outdir, exist_ok=True)
    rows = [train_row(l, labels[l["id"]], q) for l in pool]
    lj.write_jsonl(os.path.join(a.outdir, "train.jsonl"), rows)
    for n in [int(s) for s in a.sizes.split(",") if s.strip()]:
        if n < len(rows):
            lj.write_jsonl(os.path.join(a.outdir, f"train_{n}.jsonl"), rows[:n])
    pos = q["positive"]
    lj.write_jsonl(
        os.path.join(a.outdir, "holdout.jsonl"),
        [{**l, "claude": labels[l["id"]]["label"], "claude_p": labels[l["id"]][f"p_{pos}"]} for l in holdout],
    )
    keep_rate = sum(labels[l["id"]]["label"] == pos for l in leads) / len(leads)
    print(f"{len(rows)} training rows, {len(holdout)} held out, Claude says '{pos}' for {keep_rate:.1%}")


if __name__ == "__main__":
    main()
