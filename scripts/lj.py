"""Shared helpers: the lead text Laya reads, the question, file IO and the metrics.

Pure Python + numpy, so the laptop and the GPU box both import it.
"""
import csv
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_QUESTION = os.path.join(ROOT, "config", "question.json")

LEAD_FIELDS = ("name", "title", "company", "location", "summary")


def lead_text(lead):
    """The text Laya and Claude both read for one lead.

    Email is left out on purpose. In a real lead list, emails are often found only
    for people who already passed a filter, so showing them teaches "has email = keep".
    """
    return "\n".join(
        f"{f.capitalize()}: {(lead.get(f) or '').strip()}" for f in LEAD_FIELDS
    )


def load_question(path=DEFAULT_QUESTION):
    with open(path) as fh:
        q = json.load(fh)
    for key in ("id", "instructions", "criteria", "positive", "negative"):
        if key not in q:
            raise SystemExit(f"{path} is missing '{key}'")
    if set(q["criteria"]) != {q["positive"], q["negative"]}:
        raise SystemExit(f"{path}: criteria keys must be exactly positive and negative")
    return q


def laya_questions(q):
    """The question in the shape Laya's predict() and laya-train read."""
    return {
        q["id"]: {
            "type": "choice",
            "instructions": q["instructions"],
            "criteria": dict(q["criteria"]),
        }
    }


def read_rows(path):
    """Read leads from .jsonl, .json (a list) or .csv. Every row needs an 'id'."""
    if path.endswith(".jsonl"):
        with open(path) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    elif path.endswith(".json"):
        with open(path) as fh:
            rows = json.load(fh)
    elif path.endswith(".csv"):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    else:
        raise SystemExit(f"unknown file type: {path} (use .jsonl, .json or .csv)")
    for i, r in enumerate(rows):
        r.setdefault("id", str(i))
        r["id"] = str(r["id"])
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def wilson_low(k, n, z=1.96):
    """Lower 95% bound on a rate of k out of n."""
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d


def metrics(rows, pos="keep", neg="reject"):
    """Agreement of the model with Claude. rows: dicts with 'p' (model P(pos)) and 'claude' (label)."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    pred = [pos if r["p"] >= 0.5 else neg for r in rows]
    gold = [r["claude"] for r in rows]
    agree = sum(a == b for a, b in zip(pred, gold))
    tp = sum(a == pos and b == pos for a, b in zip(pred, gold))
    fp = sum(a == pos and b == neg for a, b in zip(pred, gold))
    tn = sum(a == neg and b == neg for a, b in zip(pred, gold))
    n_pos = sum(b == pos for b in gold)
    n_neg = n - n_pos
    return {
        "n": n,
        "agreement": agree / n,
        "keep_precision": tp / (tp + fp) if tp + fp else None,
        "keep_recall": tp / n_pos if n_pos else None,
        "reject_recall": tn / n_neg if n_neg else None,
        "rejects_let_through": fp,
        "claude_keep_rate": n_pos / n,
        "ece": ece(rows, pos),
    }


def ece(rows, pos="keep", bins=10):
    """Expected calibration error of the model's answer confidence against Claude's label."""
    total = 0.0
    n = len(rows)
    buckets = [[] for _ in range(bins)]
    for r in rows:
        conf = max(r["p"], 1 - r["p"])
        right = (r["p"] >= 0.5) == (r["claude"] == pos)
        idx = min(int((conf - 0.5) / 0.5 * bins), bins - 1)
        buckets[idx].append((conf, right))
    for b in buckets:
        if b:
            total += len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(x for _, x in b) / len(b))
    return total


def coverage_curve(rows, pos="keep", steps=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Agreement on the most confident share of rows."""
    ranked = sorted(rows, key=lambda r: -max(r["p"], 1 - r["p"]))
    out = []
    for share in steps:
        k = max(1, round(len(ranked) * share))
        top = ranked[:k]
        agree = sum((r["p"] >= 0.5) == (r["claude"] == pos) for r in top)
        out.append({"share": share, "rows": k, "agreement": agree / k})
    return out
