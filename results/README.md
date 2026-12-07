# Results

Every number in the main README comes from a file here.

| File | What it is |
|---|---|
| `curve.log` | the label-curve run on one NVIDIA A10G: zero-shot, then 100, 200, 400 and 800 labels, each scored on the same 700 held-out leads |
| `claude_latency.json` | 30 sequential Claude Opus 5.5 label calls (low effort): median, mean and p90 seconds |
| `claude_ceiling.json` | a second blind Claude pass on the 700 held-out leads vs the first |
