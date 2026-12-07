<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Cutline" src="assets/logo-light.svg" width="440">
  </picture>
</p>

<h3 align="center">Claude's judgment on every lead, in 5.7 milliseconds.</h3>

<p align="center">
Claude labels a few hundred of your leads. Laya learns them on one GPU.<br>
Then Laya scores the rest, says how sure it is, and sends only the unsure ones back to Claude.
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#faq"><b>FAQ</b></a> ·
  <a href="SKILL.md"><b>Claude skill</b></a>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="Cutline scoring leads: each lead gets a confidence score, and the 99% gate keeps it, drops it, or sends it to Claude" width="100%">
</p>

<p align="center"><sub>Real scores from the released demo model, on fictional leads it never trained on. The dashed lines are its 99% gate.</sub></p>

## The problem

You scraped 10,000 leads. Most are not decision-makers. You need to know which ones are.

- **Claude gets it right, but slowly.** 2.4 seconds a lead (median of 30 calls, Claude Opus 5.5).
  10,000 leads is hours of calls, and a bill for each one.
- **Jev is fast, but fixed.** One forward pass, but you cannot fine-tune it on your market.

## The fix

[Laya](https://huggingface.co/convaiinnovations/laya) is an open decision model (421M parameters,
Apache 2.0) that you *can* fine-tune. Cutline turns Claude into its teacher:

| | Claude | Cutline |
|---|---|---|
| Time per lead | 2.4 s | **5.7 ms** on one GPU |
| Agreement with Claude | 100% | **96.3%** on 700 held-out leads |
| Says how sure it is | in words | **a score matched to Claude** |
| Learns your market | prompt only | **fine-tuned on your labels** |

And a gate on top. You pick the agreement you need; two cut lines decide which leads Laya judges alone.
At a 99% bar, Laya judges **70%** of leads alone at **99.4%** agreement
with Claude, and sends the other 30% to Claude.

## Quickstart

You bring two keys: an Anthropic API key (or `ant auth login`) and an AWS account with GPU quota.
Nothing here uses anyone else's account.

**As a Claude skill** (it walks you through every step, cost first):

```bash
git clone https://github.com/Anshmamgain/cutline ~/.claude/skills/cutline
```

Then ask Claude Code: *"Use cutline on my leads in leads.csv."*

**By hand:**

```bash
pip install -r requirements.txt

# 1. Claude labels your leads (laptop)
python scripts/label.py --leads leads.csv --out data/labels.jsonl --limit 1200
python scripts/split.py --leads leads.csv --labels data/labels.jsonl --outdir data/split

# 2. One GPU box. It shows the cost first and stops itself when idle.
scripts/aws.sh cost && scripts/aws.sh up && scripts/aws.sh push

# 3. Train and test Laya on it
scripts/aws.sh run "bash scripts/train.sh data/split/train.jsonl runs/ft"
scripts/aws.sh run "python scripts/evaluate.py --model runs/ft --holdout data/split/holdout.jsonl --out results/ft"
scripts/aws.sh pull --weights

# 4. Match Laya's scores to Claude and set the gate (laptop)
python scripts/calibrate.py --preds results/ft.preds.jsonl --out results/gates.json --target 0.95

# 5. Score new leads: keep, drop, or review
python scripts/judge.py --model runs/ft --gates results/gates.json --leads new.csv --out judged.jsonl

scripts/aws.sh down
```

Leads are a `.csv` or `.jsonl` with `id, name, title, company, location, summary`.
Your question lives in [`config/question.json`](config/question.json). The default asks whether the
person owns or runs their own business.

## How it works

<p align="center"><img src="assets/how-it-works.svg" alt="How it works: Claude labels leads, Laya learns them on one GPU, its scores are matched to Claude, and a gate decides which leads Laya judges alone" width="100%"></p>

1. **Claude labels.** For each lead, Claude returns keep or reject *and* how sure it is. Laya trains on
   that probability, so it learns Claude's doubt as well as its answer.
2. **Laya learns.** A full fine-tune on one AWS GPU (`g5.xlarge`, about $1 an hour). Small label sets get
   enough training steps; the script sizes the epochs for you.
3. **Scores matched.** A two-number fit on held-out leads makes Laya's score mean what it says: of the
   leads it scores 0.9, about 9 in 10 get the same answer from Claude.
4. **The gate decides.** Above one line Laya keeps a lead alone, below the other it drops it alone. Between
   them, the lead goes to Claude. You pick the bar (95% by default); the lines are set so the leads Laya
   judges alone agree with Claude at that bar, measured on leads the lines were not fitted on.

## Results

<p align="center"><img src="assets/results.svg" alt="Agreement with Claude on 700 held-out leads: 0 labels 53.0%, 100 labels 89.1%, 200 labels 91.6%, 400 labels 94.3%, 800 labels 95.9%, 1,843 labels 96.3%" width="100%"></p>

| Labels from Claude | Agreement with Claude | Keep precision | Rejects caught | Calibration error (ECE) |
|---|---|---|---|---|
| 0 (base Laya, zero-shot) | 53.0% | 52.8% | 3.3% | 0.171 |
| 100 | 89.1% | 91.5% | 91.0% | 0.042 |
| 200 | 91.6% | 95.6% | 95.5% | 0.098 |
| 400 | 94.3% | 96.6% | 96.4% | 0.079 |
| 800 | 95.9% | 97.7% | 97.6% | 0.082 |
| 1,843 (all) | **96.3%** | 97.5% | 97.3% | 0.082 |

All on the same 700 held-out fictional leads, scored against Claude's label, on one NVIDIA A10G.
Each training run took 3 to 5 minutes. Speed: 5.7 ms a lead for the released model, batched (5.6 to
5.7 ms across runs); 2.4 s median a lead for Claude Opus 5.5 at low effort (30 calls, one at a time).
Base Laya calls almost every lead a keep, which is why it catches only 3.3% of the rejects: fine-tuning
is the whole game. Raw logs in [`results/`](results).

**The gate.** Matching the scores to Claude cut the calibration error from 0.082 to 0.018.
Then, for each bar, the share of leads Laya can judge alone, fitted on one random half of the 700 held-out
leads and scored on the other half, 200 times:

| Bar you set | Laya judges alone | Agreement on those | Sent to Claude |
|---|---|---|---|
| 95% | 99.8% | 96.3% | 0.2% |
| 97% | 97.3% | 97.4% | 2.7% |
| 98% | 94.3% | 98.3% | 5.7% |
| 99% | 70.1% | 99.4% | 29.9% |


**On real leads.** This was first built at Snowball, on real LinkedIn leads for a cold email campaign.
There, Laya went from 75% to 83% agreement with Claude after 800 labels. Real leads are personal data,
so they stay private. Everything in this repo was retrained on 2,543 fictional leads that Claude wrote.

**Read the ceiling right.** On these fictional leads, a second blind Claude pass agrees with the first
99.6% of the time. Real profiles are messier: there, two Claude passes agreed 94.5%. Expect lower
numbers on real data, and trust the gate, not the raw answer.

## FAQ

<details><summary><b>Why not just ask Claude about every lead?</b></summary>

You can, and for a few hundred leads you should. At 2.4 seconds and one paid call per lead, it
stops making sense in the thousands. Laya does the bulk; Claude keeps the hard cases.
</details>

<details><summary><b>Why not Jev?</b></summary>

Jev answers in one forward pass too, but it is hosted and fixed. You cannot teach it what a decision-maker
looks like in your market. Laya is open weights, so you can.
</details>

<details><summary><b>How many labels do I need?</b></summary>

On the demo, 400 labels reached 94.3% agreement with Claude. Label about 1,200: roughly 600 to train and
600 held out to check Laya and fit the gate. A 95% gate cannot be proven on fewer held-out leads.
</details>

<details><summary><b>Do I need a GPU?</b></summary>

For training, yes. `scripts/aws.sh` rents one (`g5.xlarge`, about $1 an hour), shows the price first, and
stops it after 30 idle minutes or 3 hours, whichever comes first. Scoring a few thousand leads also works on
a laptop CPU once you pull the weights.
</details>

<details><summary><b>Where does my lead data go?</b></summary>

To Anthropic for labelling, and to your own AWS box for training. Nowhere else. `data/` is git-ignored, so
real leads never get committed by accident.
</details>

<details><summary><b>Can I try it without training?</b></summary>

Yes. Download `cutline-demo-model.tar` from the [latest release](../../releases/latest) (846 MB, trained on the
fictional demo leads only), unpack it, and run:

```bash
python scripts/judge.py --model cutline-demo-model --gates cutline-demo-model/gates.json --leads leads.csv --out judged.jsonl
```

It answers the default question in `config/question.json`. For your own market, train your own.
</details>

<details><summary><b>Can it judge something other than "decision-maker"?</b></summary>

Yes. Edit the question and its two options in `config/question.json`. One yes/no question per model.
</details>


## What's inside

| | |
|---|---|
| [`SKILL.md`](SKILL.md) | the guide Claude follows when you install this as a skill |
| [`scripts/label.py`](scripts/label.py) | Claude as the teacher: a label and a probability per lead |
| [`scripts/aws.sh`](scripts/aws.sh) | one GPU box: cost, up, push, run, pull, stop, down |
| [`scripts/train.sh`](scripts/train.sh) | the fine-tune, with every setting explained |
| [`scripts/curve.sh`](scripts/curve.sh) | trains at 100, 200, 400, 800 and all labels to show what each buys |
| [`scripts/evaluate.py`](scripts/evaluate.py) | agreement with Claude on held-out leads |
| [`scripts/calibrate.py`](scripts/calibrate.py) | matches Laya's scores to Claude and sets the gate |
| [`scripts/judge.py`](scripts/judge.py) | scores new leads and routes them |
| [`scripts/scan.sh`](scripts/scan.sh) | the secret and private-name scan to run before every push |
| [`data/demo/`](data/demo) | 2,543 fictional leads and Claude's labels |
| [`results/`](results) | every number on this page |

## Credits

Laya is by [Convai Innovations](https://huggingface.co/convaiinnovations/laya)
([code](https://github.com/NandhaKishorM/laya)), Apache 2.0. This repo installs it; it does not copy its
code. Licensed Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

<p align="center"><sub>Built by <a href="https://anshmamgain.com">Ansh Mamgain</a></sub></p>
