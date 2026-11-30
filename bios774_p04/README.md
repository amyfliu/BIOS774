# Building an AI Agent for Complex Biomedical Data Analysis (BIOS 774, Project 4)

Given **a biomedical dataset and a user objective in plain language**, an AI
agent (Claude, run headless through Claude Code) works out on its own how the
data should be analysed. It profiles the data, **identifies the analytical
challenges** (imbalance, label noise, technical covariates, missing batch
information, text shortcuts, modality agreement, ...), **writes an analysis
plan** that maps each question and each challenge to an analysis with a
baseline and a success criterion, runs the plan with dataset-agnostic tools,
evaluates every result, revises the plan when the evidence demands it, and
writes a report with findings and recommendations. Every decision is logged
with its evidence.

```
./run_agent.sh <dataset> "<objective>" [report_name] [budget_minutes]
```

Unlike Projects 1–3, no single method family is the subject: the agent picks
from structure discovery (graph clustering), differential analysis (markers),
partition concordance, supervised prediction with imbalance handling and
calibration, and learned multimodal integration (from Project 3), depending
on the question and the challenges.

## Results at a glance

| Report | Dataset | Objective (short) |
|---|---|---|
| [`generated_report_1`](reports/generated_report_1.md) | 10x PBMC Multiome (scRNA-seq + scATAC-seq) | find cell populations, their markers, which are supported by both modalities, and whether structure is technical |
| [`generated_report_2`](reports/generated_report_2.md) | ROCOv2 (radiology images + captions) | label the imaging modality of figures that come without captions; reliability per modality, error sources, practical use |

Final write-up: [`reports/report.pdf`](reports/report.pdf) (≤ 4 pages).

## How it works

```
run_agent.sh ─► Claude reads AGENTS.md ─► per step, reads the matching skill ─► calls tools/ ─► reads JSON/PNG results

 ① inspect ─► ② objective ─► ③ diagnostic features ─► ④ CHALLENGES ─► ⑤ ANALYSIS PLAN (analysis_plan.md)
                                                                              │
 ⑥ execute plan step by step (cluster / markers / concordance / classify / integrate) ─► judge each result
                       ▲                                                              │
                       └──────────── revise plan (≤ 3×, appended to the plan) ◄────────┘
 ⑦ final test-split evaluation vs baselines ─► ⑧ recommendations ─► ⑨ report (+ PDF)
```

- **Decision layer** — `AGENTS.md` (workflow, hard rules, report format) and
  seven skills in `.agents/skills/`: `objective` (questions, use-time
  constraint, label policy, success criteria), `challenges` (challenge →
  consequence → response), `planning` (question type × data situation →
  analyses, baselines, criteria), `preprocessing`, `integration` (learned
  fusion, from Project 3), `evaluation` (how to read every metric; when to
  revise), `reporting`. No skill names a dataset.
- **Compute layer** — `tools/`, dataset-agnostic Python, no decisions.
- **Evidence** — every tool writes JSON/PNG under `outputs/<run_id>/`; the
  agent logs each decision to `decisions.jsonl`; the report quotes only
  numbers from those files.

## Project structure

```
├── run_agent.sh              # THE single command: dataset + objective -> plan + analyses + report
├── run_all.sh                # the two runs behind generated_report_1/2
├── smoke_test.sh             # checks every tool on both real datasets on this machine
├── AGENTS.md                 # workflow, rules, tool table, report format
├── .agents/skills/           # objective, challenges, planning, preprocessing, integration, evaluation, reporting
├── data/
│   ├── FORMAT.md             # common multimodal format every tool reads (from Project 3)
│   ├── pbmc_multiome/prepare.py, rocov2/prepare.py   # download + standardise (from Project 3)
├── tools/
│   ├── inspect_data.py       # profile.json (facts per modality)
│   ├── preprocess.py         # one modality -> feature matrix (fit on train)
│   ├── diagnose.py           # NEW: challenge detection -> challenges.json/.md/.png
│   ├── cluster.py            # NEW: Leiden clustering, stability, technical drive, UMAP
│   ├── differential.py       # NEW: marker genes / peaks / words per group
│   ├── concordance.py        # NEW: agreement of two partitions (modality vs modality, clusters vs labels)
│   ├── classify.py           # NEW: supervised prediction, class weighting, per-class, calibration,
│   │                         #      abstention, error list, paired difference vs a reference
│   ├── inputs.py             # NEW: shared loader (feature matrices / learned embeddings, weighted fusion)
│   ├── train.py, evaluate.py, compare_runs.py, export_representation.py   # learned integration (Project 3)
│   ├── log_decision.py, run_summary.py, export_report.py, show_progress.py, common.py
├── outputs/<run_id>/         # everything a run produced: analysis_plan.md, challenges.*, decisions.jsonl, ...
└── reports/                  # generated_report_1/2 (.md/.pdf), report.md/.pdf
```

## Setup

```bash
python3 -m pip install -r requirements.txt
cd data/pbmc_multiome && python3 prepare.py && cd ../..   # ~170 MB download
cd data/rocov2        && python3 prepare.py && cd ../..   # ~6.4 GB download (Zenodo)
./smoke_test.sh                                            # every step should PASS
```

ROCOv2 image/text features come from the frozen BiomedCLIP model (downloaded
on first use, ~800 MB) and are cached in `outputs/_cache/`.

The agent needs the Claude Code CLI (`claude`) on `PATH`, logged in. The
agent model is Claude Sonnet 5.5 (`claude-sonnet-5-5`) by default; set
`CLAUDE_MODEL=<model id>` before `run_agent.sh` to use another one.

## Run

```bash
./run_all.sh          # both reports (the exact objectives are in run_all.sh)
```

or one dataset with any objective, e.g.

```bash
./run_agent.sh pbmc_multiome "Which immune cell types can be told apart better with both modalities than with RNA alone?" my_report
```

Progress is printed live; the transcript is saved in
`outputs/<run_id>/agent_transcript.jsonl`; a repeated run moves the previous
attempt to `outputs/_previous/`.

## Reproducibility

Fixed splits (stored with the data), fixed seeds in every tool, every
analysis's configuration in its JSON output, every agent decision in
`decisions.jsonl`, the plan (with revisions) in `analysis_plan.md`, and the
exact tool commands in each report's Reproduce appendix. The tools are
deterministic given their arguments; the agent's choices are LLM reasoning
and can differ between invocations — the decision log records what was
chosen and why.
