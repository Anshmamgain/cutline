#!/usr/bin/env python3
"""Write fictional LinkedIn-style leads for the public demo. No real people.

Claude invents every person. The archetypes below mix clear owners, clear employees and
the hard middle (a "Product Owner" at a bank, a "Partner" at a Big Four firm, a founder
of a weekend side project), so the judge has something real to learn.

The archetype is a writing brief only. It is never shown to the labeller, and the
labels come from label.py, blind.

usage:
  python scripts/make_demo_leads.py --out data/demo/leads.jsonl --per-call 20 --calls 100
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys

import anthropic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lj  # noqa: E402

ARCHETYPES = [
    # clear owners
    "solo executive or leadership coach who sells under their own name",
    "founder and CEO of a 5 to 40 person agency (design, marketing, dev or video)",
    "owner of a local trades business (HVAC, plumbing, roofing, electrical) with a small crew",
    "fractional CFO, CMO or COO who runs their own one-person firm",
    "managing partner of a small independent law, accounting or architecture firm",
    "independent management or strategy consultant with their own LLC",
    "co-founder of an early-stage software startup with under 20 people",
    "owner of a clinic, dental practice, physiotherapy studio or vet practice",
    "founder of a small e-commerce brand that sells physical products",
    "owner of a recruiting or staffing firm they started",
    # hard owners
    "owner whose profile is sparse: a one-word title such as 'Founder' or 'Owner' and almost no summary",
    "self-employed consultant whose headline only says 'Consultant' or 'Advisor', with the practice clear only from the summary",
    "business owner who writes in non-native English, with typos, from India, Brazil, Nigeria, Germany or the Philippines",
    "owner who lists several roles in the headline, e.g. 'CEO at X | Advisor | Speaker | Investor'",
    "founder of a firm named after themselves, e.g. 'Jane Doe Consulting'",
    "partner in a small 2 to 6 person boutique firm they co-own",
    # clear employees
    "mid-level employee at a large company (engineer, analyst, product manager, nurse, teacher)",
    "university student or recent graduate",
    "sales development rep or account executive at a software company",
    "HR, operations or admin coordinator at a mid-size company",
    "in-house recruiter or talent partner at a large employer",
    # hard non-owners
    "'Product Owner' or 'Process Owner' at a large enterprise (the word owner, but an employee)",
    "partner or director at a Big Four or large global consulting firm (senior, but does not own the firm)",
    "managing director or vice president at a big bank or private equity fund, employed",
    "former founder whose startup shut down, now 'open to work'",
    "'aspiring entrepreneur' or someone 'building something new' with no business yet",
    "coach or consultant employed by a large coaching platform or consultancy, not their own practice",
    "full-time employee with a weekend side hustle they call their company, e.g. 'CEO of my Etsy shop | Full-time nurse'",
    "head of sales, marketing or growth at a 500+ person company",
    "co-founder in stealth who is still a full-time engineer at a big tech company",
    "franchise employee or store manager whose title says 'Business Owner' but the summary shows they work for the franchisor",
    "chief-something title at a big company that sounds like an owner (Chief Evangelist, Chief of Staff)",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "leads": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {f: {"type": "string"} for f in lj.LEAD_FIELDS},
                "required": list(lj.LEAD_FIELDS),
                "additionalProperties": False,
            },
        }
    },
    "required": ["leads"],
    "additionalProperties": False,
}

SYSTEM = (
    "You write realistic but fully fictional LinkedIn profile snippets for a public machine "
    "learning dataset. Invent every person: no real people, no celebrities, no one you know of. "
    "Invent most company names too. Well-known large employers (a big bank, a Big Four firm, a "
    "big tech company) may appear only as an employer. Write the way real profiles look: some "
    "headlines are long and stuffed with keywords, some are one word, some summaries are empty "
    "or cut off mid-sentence, some have typos. Fields: name, title (the LinkedIn headline), "
    "company, location (city, country), summary (0 to 3 sentences of the About section)."
)


def one_call(client, model, archetype, n, seed):
    prompt = (
        f"Write {n} different fictional profiles of this kind of person: {archetype}.\n"
        f"Vary the country, industry, seniority, gender and writing style. Variation seed: {seed}."
    )
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a model declines, the API retries on a fallback model
        system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"stop_reason={resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)["leads"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--per-call", type=int, default=20)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    jobs = [(ARCHETYPES[i % len(ARCHETYPES)], rng.randrange(10**6)) for i in range(a.calls)]
    client = anthropic.Anthropic()
    leads, seen = [], set()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(one_call, client, a.model, arch, a.per_call, s): arch for arch, s in jobs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                batch = fut.result()
            except anthropic.APIError as e:
                print(f"call failed ({futs[fut][:40]}...): {e}", file=sys.stderr)
                continue
            for lead in batch:
                key = (lead["name"].lower(), lead["title"].lower())
                if key not in seen:
                    seen.add(key)
                    leads.append({f: lead[f] for f in lj.LEAD_FIELDS})
            print(f"{i}/{len(jobs)} calls, {len(leads)} leads", file=sys.stderr)
    rng.shuffle(leads)
    for i, lead in enumerate(leads):
        lead["id"] = f"demo-{i:05d}"
    lj.write_jsonl(a.out, [{"id": l["id"], **{f: l[f] for f in lj.LEAD_FIELDS}} for l in leads])
    print(f"wrote {len(leads)} fictional leads to {a.out}")


if __name__ == "__main__":
    main()
