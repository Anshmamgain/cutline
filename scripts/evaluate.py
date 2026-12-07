#!/usr/bin/env python3
"""Ask Laya the question for every held-out lead and score it against Claude.

Run it on the GPU box. Use the base model for the zero-shot number, then your checkpoint.

usage:
  python scripts/evaluate.py --model english        --holdout data/split/holdout.jsonl --out results/zero_shot
  python scripts/evaluate.py --model runs/ft-full   --holdout data/split/holdout.jsonl --out results/ft-full

Writes <out>.preds.jsonl (one row per lead: id, p, claude) and <out>.metrics.json.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lj  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="'english' (the base Laya) or a checkpoint folder")
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out", required=True, help="path prefix for the outputs")
    ap.add_argument("--question", default=lj.DEFAULT_QUESTION)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import laya

    q = lj.load_question(a.question)
    pos = q["positive"]
    questions = lj.laya_questions(q)
    rows = lj.read_rows(a.holdout)
    agent = laya.load(a.model, device=a.device)

    t0 = time.time()
    outs = agent.predict_batch([lj.lead_text(r) for r in rows], questions, batch_size=a.batch_size, sort_by_length=True)
    secs = time.time() - t0
    preds = []
    for r, o in zip(rows, outs):
        ans = o["answers"][q["id"]]
        preds.append({"id": r["id"], "p": round(float(ans["probabilities"][pos]), 6), "claude": r["claude"]})

    m = lj.metrics(preds, pos, q["negative"])
    m["coverage_curve"] = lj.coverage_curve(preds, pos)
    m["model"] = a.model
    m["ms_per_lead"] = round(1000 * secs / max(1, len(rows)), 2)
    lj.write_jsonl(a.out + ".preds.jsonl", preds)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".metrics.json", "w") as fh:
        json.dump(m, fh, indent=2)
    print(
        f"{a.model}: agreement {m['agreement']:.1%} on {m['n']} leads, "
        f"keep precision {m['keep_precision']:.1%}, reject recall {m['reject_recall']:.1%}, "
        f"ECE {m['ece']:.3f}, {m['ms_per_lead']} ms per lead"
    )


if __name__ == "__main__":
    main()
