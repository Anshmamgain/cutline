# Results

Every number in the main README comes from a file here. All runs used one NVIDIA A10G and the same
700 held-out fictional leads.

| File | What it is |
|---|---|
| `curve.log` | the run log: zero-shot, then 100, 200, 400, 800 and all 1,843 labels (the first full run was cut off by a stop and rerun) |
| `zero_shot.*`, `ft-<size>.*` | per run: `metrics.json` (agreement, precision, recall, ECE, ms per lead) and `preds.jsonl` (lead id, Laya's P(keep), Claude's label) |
| `gates.json` | the released 99% gate for the full model: Platt fit, `t_keep` / `t_reject`, cross-fitted numbers for 95 to 99%, reliability before and after matching |
| `claude_latency.json` | 30 sequential Claude Opus 5.5 label calls (low effort): median, mean and p90 seconds |
| `claude_ceiling.json` | a second blind Claude pass on the 700 held-out leads vs the first |
