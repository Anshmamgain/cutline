#!/usr/bin/env python3
"""Judge new leads with your trained Laya and the gate from calibrate.py.

Every lead gets a matched score and a route:
  keep     Laya is sure enough to keep it alone
  reject   Laya is sure enough to drop it alone
  review   send it to Claude (label.py) or a person

usage:
  python scripts/judge.py --model runs/ft-full --gates results/gates.json --leads new_leads.csv --out judged.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate  # noqa: E402
import lj  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gates", required=True)
    ap.add_argument("--leads", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--question", default=lj.DEFAULT_QUESTION)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import laya

    q = lj.load_question(a.question)
    with open(a.gates) as fh:
        g = json.load(fh)
    if g["question"] != q["id"]:
        raise SystemExit(f"{a.gates} was fitted for '{g['question']}', not '{q['id']}'")
    gate = {"platt": (g["platt"]["a"], g["platt"]["b"]), "t_keep": g["t_keep"], "t_reject": g["t_reject"]}

    rows = lj.read_rows(a.leads)
    agent = laya.load(a.model, device=a.device)
    t0 = time.time()
    outs = agent.predict_batch([lj.lead_text(r) for r in rows], lj.laya_questions(q),
                               batch_size=a.batch_size, sort_by_length=True)
    secs = time.time() - t0
    p = np.array([o["answers"][q["id"]]["probabilities"][q["positive"]] for o in outs], dtype=float)
    matched, ak, ar = calibrate.route(p, gate)

    out = []
    for r, raw, m, k, j in zip(rows, p, matched, ak, ar):
        decision = q["positive"] if k else q["negative"] if j else "review"
        out.append({"id": r["id"], "p_raw": round(float(raw), 4), "score": round(float(m), 4), "route": decision})
    lj.write_jsonl(a.out, out)
    n = len(out)
    counts = {d: sum(o["route"] == d for o in out) for d in (q["positive"], q["negative"], "review")}
    print(f"{n} leads in {secs:.1f}s: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f". Wrote {a.out}")


if __name__ == "__main__":
    main()
