#!/usr/bin/env python3
"""Match Laya's confidence to Claude, then set the lines that decide what Laya may judge alone.

Two steps, both fitted on held-out leads that Laya never trained on:

1. Match the scores. A small logistic fit (Platt scaling) maps Laya's raw P(keep) to a
   probability that means what it says: of the leads Laya scores 0.9, about 90% get
   the same answer from Claude.
2. Set the gate. One confidence line c: Laya keeps a lead alone when the matched score is
   at or above c, drops it alone at or below 1 - c, and sends everything between to Claude.
   c is the lowest line at which the leads Laya judges alone still agree with Claude at the
   target rate, so Laya takes as many leads as it can at that bar.

The honest number is the cross-fitted one: fit on a random half of the held-out leads,
score the other half, repeat. The gate in gates.json is then fitted on all of them.

Pure numpy, so it runs on the laptop.

usage:
  python scripts/calibrate.py --preds results/ft-full.preds.jsonl --out results/gates.json --target 0.95
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lj  # noqa: E402

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(p, y, iters=50, l2=1e-3):
    """Logistic regression of Claude's label on logit(Laya's p). Returns (a, b)."""
    x = logit(p)
    a, b = 1.0, 0.0
    for _ in range(iters):
        z = a * x + b
        q = 1 / (1 + np.exp(-z))
        w = q * (1 - q)
        g = np.array([np.sum((q - y) * x) + l2 * a, np.sum(q - y) + l2 * b])
        h = np.array([[np.sum(w * x * x) + l2, np.sum(w * x)], [np.sum(w * x), np.sum(w) + l2]])
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(a), float(b)


def apply_platt(p, ab):
    a, b = ab
    return 1 / (1 + np.exp(-(a * logit(p) + b)))


def best_conf(q, y, target):
    """Lowest confidence line c (>= 0.5) whose rows with max(q, 1-q) >= c agree with Claude at >= target.

    Returns c, or None when even the most confident rows miss the target.
    """
    conf = np.maximum(q, 1 - q)
    right = (q >= 0.5) == (y == 1)
    order = np.argsort(-conf)
    cs, hits = conf[order], np.cumsum(right[order])
    n = np.arange(1, len(q) + 1)
    best = None
    for k in range(len(q)):
        # a line can only sit between two different confidences, so skip ties
        if hits[k] / n[k] >= target and (k + 1 == len(q) or cs[k + 1] != cs[k]):
            best = float(cs[k])
    return best


def fit_gate(p, y, target):
    ab = fit_platt(p, y)
    c = best_conf(apply_platt(p, ab), y, target)
    if c is None:
        return {"platt": ab, "t_keep": None, "t_reject": None}
    return {"platt": ab, "t_keep": c, "t_reject": 1.0 - c}


def route(p, gate):
    q = apply_platt(p, gate["platt"])
    auto_keep = q >= gate["t_keep"] if gate["t_keep"] is not None else np.zeros_like(q, bool)
    auto_rej = (q <= gate["t_reject"]) & ~auto_keep if gate["t_reject"] is not None else np.zeros_like(q, bool)
    return q, auto_keep, auto_rej


def score_gate(p, y, gate):
    _, ak, ar = route(p, gate)
    auto = ak | ar
    n_auto = int(auto.sum())
    agree = int((ak & (y == 1)).sum() + (ar & (y == 0)).sum())
    n_neg = int((y == 0).sum())
    return {
        "coverage": n_auto / len(y),
        "agreement_on_auto": agree / n_auto if n_auto else None,
        "keep_precision_on_auto": float((y[ak] == 1).mean()) if ak.any() else None,
        "rejects_caught_alone": float((ar & (y == 0)).sum() / n_neg) if n_neg else None,
        "rejects_let_through": int((ak & (y == 0)).sum()),
    }


def reliability(p, y, bins=5):
    """Mean confidence vs how often Claude agreed, per confidence bucket."""
    conf = np.maximum(p, 1 - p)
    right = (p >= 0.5) == (y == 1)
    edges = np.linspace(0.5, 1.0, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if m.any():
            out.append({"bucket": f"{lo:.1f}-{hi:.1f}", "rows": int(m.sum()),
                        "says": round(float(conf[m].mean()), 3), "claude_agrees": round(float(right[m].mean()), 3)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="the .preds.jsonl that evaluate.py wrote")
    ap.add_argument("--out", required=True)
    ap.add_argument("--question", default=lj.DEFAULT_QUESTION)
    ap.add_argument("--target", type=float, default=0.95, help="agreement with Claude to hold on the leads Laya judges alone")
    ap.add_argument("--also", default="0.97,0.98,0.99", help="more targets to report (cross-fitted), comma-separated")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    q = lj.load_question(a.question)
    rows = lj.read_rows(a.preds)
    p = np.array([r["p"] for r in rows], dtype=float)
    y = np.array([1 if r["claude"] == q["positive"] else 0 for r in rows])

    def crossfit(fit_target):
        rng = random.Random(a.seed)
        idx = list(range(len(rows)))
        out = []
        for _ in range(a.splits):
            rng.shuffle(idx)
            half = len(idx) // 2
            fa, sb = np.array(idx[:half]), np.array(idx[half:])
            out.append(score_gate(p[sb], y[sb], fit_gate(p[fa], y[fa], fit_target)))
        return out

    def mean(cross, key):
        vals = [c[key] for c in cross if c[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    # A line fitted on some rows looks a little better on them than on new rows. So fit the
    # line a little stricter than the target, by the smallest margin that holds the target
    # on the half it was not fitted on.
    def solve(target):
        for margin in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04):
            fit_target = min(0.999, target + margin)
            cross = crossfit(fit_target)
            if (mean(cross, "agreement_on_auto") or 0) >= target:
                break
        return fit_target, cross

    def summary(target, cross):
        return {k: mean(cross, k) for k in cross[0]} | {
            "splits": a.splits,
            "target_held_share": round(float(np.mean([(c["agreement_on_auto"] or 0) >= target for c in cross])), 3)}

    fit_target, cross = solve(a.target)
    gate = fit_gate(p, y, fit_target)
    q_all = apply_platt(p, gate["platt"])
    by_target = []
    for t in sorted({a.target, *[float(x) for x in a.also.split(",") if x.strip()]}):
        ft, cr = solve(t)
        by_target.append({"target": t, "fit_target": round(ft, 4)} | summary(t, cr))
    result = {
        "question": q["id"],
        "positive": q["positive"],
        "target": a.target,
        "fit_target": round(fit_target, 4),
        "fit_rows": len(rows),
        "platt": {"a": round(gate["platt"][0], 6), "b": round(gate["platt"][1], 6)},
        "t_keep": gate["t_keep"],
        "t_reject": gate["t_reject"],
        "on_fit_rows": score_gate(p, y, gate),
        "cross_fitted": summary(a.target, cross),
        "by_target": by_target,
        "raw_agreement": round(float(((p >= 0.5) == (y == 1)).mean()), 4),
        "ece_raw": round(lj.ece([{"p": float(x), "claude": q["positive"] if t else q["negative"]} for x, t in zip(p, y)], q["positive"]), 4),
        "ece_matched": round(lj.ece([{"p": float(x), "claude": q["positive"] if t else q["negative"]} for x, t in zip(q_all, y)], q["positive"]), 4),
        "reliability_raw": reliability(p, y),
        "reliability_matched": reliability(q_all, y),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(result, fh, indent=2)
    cf = result["cross_fitted"]
    for b in by_target:
        print(f"  at {b['target']:.0%}: Laya judges {b['coverage']:.1%} alone at {b['agreement_on_auto']:.1%} agreement")
    print(
        f"gate at {a.target:.0%}: Laya judges {cf['coverage']:.1%} of leads alone at "
        f"{cf['agreement_on_auto']:.1%} agreement with Claude (cross-fitted, {a.splits} splits). "
        f"ECE {result['ece_raw']:.3f} -> {result['ece_matched']:.3f}. Wrote {a.out}"
    )


if __name__ == "__main__":
    main()
