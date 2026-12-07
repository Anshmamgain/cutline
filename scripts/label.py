#!/usr/bin/env python3
"""Claude as the teacher: label every lead, with a probability, for Laya to learn from.

For each lead Claude returns a decision (keep or reject), p_keep (how sure it is that the
lead is a keep) and a one-line reason. Laya trains on p_keep as a soft target, so it
learns Claude's doubt as well as its answer.

Runs on your laptop. Needs ANTHROPIC_API_KEY (or `ant auth login`).
Safe to stop and rerun: leads already in --out are skipped.

usage:
  python scripts/label.py --leads data/leads.jsonl --out data/labels.jsonl
  python scripts/label.py --leads data/holdout.jsonl --out data/labels_2nd.jsonl   # a 2nd blind pass, for the ceiling
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading

import anthropic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lj  # noqa: E402


def system_prompt(q):
    pos, neg = q["positive"], q["negative"]
    return (
        "You label sales leads for a lead list. You read one LinkedIn-style profile at a time "
        "and answer one question about it.\n\n"
        f"Question: {q['instructions']}\n\n"
        f"Answer '{pos}' when: {q['criteria'][pos]}.\n"
        f"Answer '{neg}' when: {q['criteria'][neg]}.\n\n"
        "Judge only from the profile text. Titles can mislead: 'Product Owner' at a big company is "
        "an employee, 'Partner' at a global firm does not own it, and 'Founder' with a full-time job "
        "elsewhere may be a side project. When the profile is too thin to tell, lean on what is "
        "written and lower your confidence.\n\n"
        f"p_{pos} is your probability, from 0 to 1, that the right answer is '{pos}'. Make it honest: "
        "about 0.95 to 1.0 or 0 to 0.05 for clear cases, nearer 0.5 for thin or mixed profiles. "
        "The reason is one short sentence."
    )


def schema(q):
    pos, neg = q["positive"], q["negative"]
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": [pos, neg]},
            f"p_{pos}": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["decision", f"p_{pos}", "reason"],
        "additionalProperties": False,
    }


def label_one(client, model, effort, system, fmt, q, lead):
    resp = client.beta.messages.create(
        model=model,
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a model declines, the API retries on a fallback model
        cache_control={"type": "ephemeral"},  # the system prompt repeats on every call
        system=system,
        output_config={"effort": effort, "format": fmt},
        messages=[{"role": "user", "content": lj.lead_text(lead)}],
    )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"stop_reason={resp.stop_reason}")
    out = json.loads(next(b.text for b in resp.content if b.type == "text"))
    pos, neg = q["positive"], q["negative"]
    p = min(1.0, max(0.0, float(out[f"p_{pos}"])))
    # Keep the probability on the same side as the decision.
    if out["decision"] == pos and p < 0.5:
        p = 0.5
    if out["decision"] == neg and p > 0.5:
        p = 0.5
    return {"id": lead["id"], "label": out["decision"], f"p_{pos}": round(p, 4), "reason": out["reason"], "model": resp.model}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leads", required=True, help=".jsonl, .json or .csv with id, name, title, company, location, summary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--question", default=lj.DEFAULT_QUESTION)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="label only the first N leads")
    a = ap.parse_args()

    q = lj.load_question(a.question)
    leads = lj.read_rows(a.leads)
    if a.limit:
        leads = leads[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    todo = [l for l in leads if l["id"] not in done]
    print(f"{len(leads)} leads, {len(done)} already labelled, {len(todo)} to go", file=sys.stderr)

    client = anthropic.Anthropic()
    system, fmt = system_prompt(q), {"type": "json_schema", "schema": schema(q)}
    lock, failed = threading.Lock(), 0
    with open(a.out, "a") as fh, cf.ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(label_one, client, a.model, a.effort, system, fmt, q, l): l["id"] for l in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                row = fut.result()
            except (anthropic.APIError, RuntimeError, ValueError, KeyError) as e:
                failed += 1
                print(f"{futs[fut]}: {e}", file=sys.stderr)
                continue
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", file=sys.stderr)
    print(f"done. {len(todo) - failed} labelled, {failed} failed (rerun to retry them)", file=sys.stderr)


if __name__ == "__main__":
    main()
