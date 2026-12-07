---
name: cutline
description: Train a small, fast Laya model that judges whether a sales lead is a real decision-maker, with Claude as the teacher, then match Laya's confidence to Claude's so Laya can judge most leads alone and send only the unsure ones to Claude. Use when someone wants to score or qualify a lead list faster and cheaper than calling Claude on every lead, set up an AWS GPU box for Laya, fine-tune Laya on lead labels, or calibrate confidence scores and gates for lead scoring. Lead confidence scoring only.
---

# Cutline

Claude is accurate on leads but slow and costly at 10,000 rows. Laya
([convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya), Apache 2.0) answers a
fixed question in one forward pass, in milliseconds, with a probability. Hosted decision models
like Jev do the same, but you cannot fine-tune them. Laya you can.

This skill does one job: **confidence matching of leads via Laya**. Claude labels a few hundred
leads. Laya learns them. Then Laya's scores are matched to Claude's, and a gate decides which
leads Laya may judge alone. Nothing else: no scraping, no emailing, no CRM.

Walk the user through the steps in order. Do each step for them, show what it costs, and get a
yes before anything that spends money (Claude labels, the AWS box).

## Ground rules

- **Leads are personal data.** Keep real leads in `data/` (git ignores it, except `data/demo/`).
  Never commit them, never paste them into a public place.
- **Keys stay in the environment.** `ANTHROPIC_API_KEY` (or `ant auth login`) and the AWS CLI
  profile. Never write a key into a file in this repo.
- **Train on the GPU box, not the laptop.** Labelling, splitting and calibrating run on the laptop.
- **Every session ends with the box stopped or deleted.** Run `scripts/aws.sh down` (after
  `pull --weights`) or `scripts/aws.sh stop`. It also stops itself after 30 idle minutes.

## Step 1. The question

Ask the user what they sell and who can say yes to buying it. Write it into
`config/question.json`: one `instructions` sentence and two options (`keep`, `reject`), each with
a one-line description. Keep it to two options: one clear yes/no question per model.

Good: "Does this person own or run their own business, so they can decide to buy for it?"
Bad: "Is this a good lead?" (too vague for Claude to label the same way twice).

## Step 2. The leads

A `.csv` or `.jsonl` with `id, name, title, company, location, summary` (summary is the
LinkedIn About text, may be empty). Put it in `data/leads.csv`.

Leave emails out of the text Laya reads (`scripts/lj.py` already does). In real lists, emails
are often found only for leads that already passed a filter, so Laya learns "has email = keep".

No leads yet? `data/demo/leads.jsonl` holds 2,000+ fictional ones to try the whole loop.

## Step 3. Claude labels them (laptop)

```bash
pip install -r requirements.txt
python scripts/label.py --leads data/leads.csv --out data/labels.jsonl --limit 1500
```

Claude (Opus 5.5, low effort) returns `keep` or `reject`, a probability `p_keep` and a reason.
Laya trains on the probability, so it learns Claude's doubt, not only its answer. It is safe to
stop and rerun; done rows are skipped.

How many: **1,200 to 1,500.** About 700 train Laya and about 600 are held out to check it and
to fit the gate. Fewer held-out rows cannot prove a 95% gate. See the label curve in the
README for what each extra label buys. Show the user the cost first: run `--limit 20`, read the
spend in the Claude Console, and scale it.

Optional, for the ceiling: label the held-out rows a second time (after Step 4) and compare. Two
blind Claude passes do not agree 100% of the time; Laya cannot beat that.

```bash
python scripts/label.py --leads data/split/holdout.jsonl --out data/labels_2nd.jsonl
```

## Step 4. Split (laptop)

```bash
python scripts/split.py --leads data/leads.csv --labels data/labels.jsonl --outdir data/split --holdout 600
```

Laya never trains on `holdout.jsonl`.

## Step 5. The AWS box

```bash
scripts/aws.sh check     # CLI, login, GPU quota
scripts/aws.sh cost      # show this to the user before going on
scripts/aws.sh up        # asks y/N, then starts the box and installs Laya
```

- No AWS CLI: send them to the AWS install page, then `aws configure` (or `aws sso login`).
  Use a named profile with `LAYA_AWS_PROFILE=...`.
- GPU quota of 0 is normal on new accounts. `check` prints the exact request command. Approval
  can take a day. Meanwhile they can label (Step 3).
- Default box: `g5.xlarge` (one 24 GB A10G), about $1 an hour, hard stop after 3 hours, idle
  stop after 30 minutes. SSH is open to their IP only. Change with `LAYA_INSTANCE`,
  `LAYA_MAX_HOURS`, `LAYA_IDLE_MINUTES`.

## Step 6. Train Laya the best way (GPU box)

```bash
scripts/aws.sh push
scripts/aws.sh run "python scripts/evaluate.py --model english --holdout data/split/holdout.jsonl --out results/zero_shot"
scripts/aws.sh run "bash scripts/train.sh data/split/train.jsonl runs/ft"
scripts/aws.sh run "python scripts/evaluate.py --model runs/ft --holdout data/split/holdout.jsonl --out results/ft"
scripts/aws.sh pull
```

What "the best way" means here, and why (`scripts/train.sh` sets all of it):

- **Full fine-tune, not a frozen head.** On real leads, the full fine-tune reached 86.9%
  agreement with Claude; heads fitted on a frozen reader (with fewer labels) reached 82.8%.
- **Train on Claude's probabilities** (`gold`, `--loss rlcd`), not hard labels.
- **Enough optimizer updates.** A small label set with a big batch takes too few steps and can
  stall at the class mix. The script uses an effective batch of 16 and sizes the epochs for
  about 300 updates.
- **Zero-shot first.** The base model's score is the floor. If the fine-tune does not clearly
  beat it, the labels or the question need work, not more epochs.
- If a run stays at the class mix, train again with `--seed 1`. Small runs can stall by chance.

## Step 7. Match the confidence (laptop)

```bash
python scripts/calibrate.py --preds results/ft.preds.jsonl --out results/gates.json --target 0.95
```

1. **Match the scores.** A two-number fit (Platt scaling) maps Laya's raw score to a probability
   that means what it says: of the leads it scores 0.9, about 90% get the same answer from Claude.
2. **Set the gate.** One confidence line: Laya keeps a lead alone at or above `t_keep`, drops it
   alone at or below `t_reject` (= 1 - `t_keep`), and sends the rest to Claude. The line is the
   lowest one at which the leads Laya judges alone still agree with Claude at the target.

Ask the user what bar they need. The output also lists 97%, 98% and 99% (`--also`), so they can
see the trade. On the demo: 98% lets Laya take 94% of leads, 99% lets it take 70%. Keep the bar
below how often Claude agrees with itself on their leads (the optional second label pass); on
real leads that was 94.5%, so a 99% bar there leaves Laya almost nothing.

Report the **cross-fitted** numbers to the user (fit on half the held-out rows, scored on the
other half, 200 times): "Laya judges X% of leads alone at Y% agreement with Claude." Never quote
the numbers on the rows the gate was fitted on; they flatter.

Gate on the route, never on raw argmax. On real leads, Laya's plain answer let through about a
third of Claude's rejects. The gate is what makes it safe.

## Step 8. Judge new leads

```bash
scripts/aws.sh run "python scripts/judge.py --model runs/ft --gates results/gates.json --leads data/new.csv --out results/judged.jsonl"
```

Each lead comes back `keep`, `reject` or `review`. Send the `review` rows to Claude with
`label.py`. For a few thousand leads, `judge.py` also runs on a laptop CPU once the weights are
pulled (`scripts/aws.sh pull --weights`).

## Step 9. Shut down

```bash
scripts/aws.sh pull --weights
scripts/aws.sh down
```

Confirm to the user that nothing is left running.

## When Laya is the wrong tool

- If a 20-line rule answers the question (an email domain matches the company name, a title
  contains "student"), use the rule. On real leads, a rule beat a fine-tuned Laya on the email
  domain check, 98.3% to 93.7%.
- If the user has fewer than about 500 leads to judge, just ask Claude.
