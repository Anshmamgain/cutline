# Demo data: fictional leads

Every lead here is fictional. Claude wrote them with `scripts/make_demo_leads.py`, from 32 kinds of
people: clear owners, clear employees, and the hard middle (a "Product Owner" at a bank, a "Partner"
at a global firm, a founder of a weekend side project). Any match to a real person is a coincidence.

| File | What it is |
|---|---|
| `leads.jsonl` | 2,543 leads: `id, name, title, company, location, summary` |
| `labels.jsonl` | Claude's label for each: `keep` or `reject`, `p_keep`, a one-line reason |
| `labels_2nd.jsonl` | a second blind Claude pass on the 700 held-out leads, for the ceiling |
| `split/` | `train.jsonl` (1,843 rows, the shape `laya-train` reads), `train_100` to `train_800`, and `holdout.jsonl` (700) |

One generated first name was changed after labelling (a coincidental match with a name we keep
out of public repos). The lead is in the full training set only, and the change does not touch its label.
