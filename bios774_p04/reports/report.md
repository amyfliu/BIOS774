# Building an AI Agent for Complex Biomedical Data Analysis

**BIOS 774 — Project 4.** One command, `./run_agent.sh <dataset> "<objective>"`, starts an agent that decides *how* a multimodal biomedical dataset should be analysed: it inspects the data, interprets the objective, identifies the analytical challenges, writes an analysis plan, runs and judges each analysis, revises the plan when the evidence demands it, and writes a report with findings and recommendations. No analysis pipeline is fixed in advance; the two datasets below received entirely different plans from the same agent.

## 1. System architecture

![Agent architecture. The decision layer (an LLM following `AGENTS.md` and seven skill files) calls dataset-agnostic tools, reads the JSON and figures they write, and records every decision with its evidence. Steps 5–7 loop until every planned criterion has been checked.](figures/architecture.png){width=100%}

The system separates **deciding** from **computing** (Figure 1), as in Projects 1–3.

**Decision layer.** Claude (model `claude-sonnet-5-5`), run headless through the Claude Code CLI, follows `AGENTS.md` — the workflow, the hard rules and the report format — and reads the matching *skill* file before each decision: `objective`, `challenges`, `planning`, `preprocessing`, `integration`, `evaluation`, `reporting`. Skills contain decision *criteria* stated in terms of evidence (e.g. "if text alone predicts the label and text is absent at use time, text must not be a model input"), never dataset names or fixed recipes. The agent may run shell commands and read images, but may not edit the tools.

**Compute layer** (`tools/`, Python, no decision logic). `inspect_data` (facts per modality), `preprocess` (one modality → features, fitted on train), **`diagnose`** (challenge detection), **`cluster`** (Leiden graph clustering with stability, technical-drive checks and UMAP), **`differential`** (marker genes / peaks / words per group), **`concordance`** (agreement of two partitions), **`classify`** (supervised prediction with class weighting, per-class metrics, calibration, abstention and paired comparison), plus the learned-integration tools from Project 3 (`train`, `evaluate`, `compare_runs`: CLIP/VICReg/SupCon) and bookkeeping (`log_decision`, `run_summary`, `export_report`). (bold = new in Project 4).

**Common data format.** Each dataset's `prepare.py` writes `dataset.json` + `obs.csv` (one row per sample: split, labels, metadata) + one file per modality of kind *counts*, *image* or *text*. Only `prepare.py` is dataset-specific.

**Hard rules** keep the agent honest: every reported number must come from a file a tool wrote; the plan is written before any analysis and only *appended* to (dated revisions); fit on train, choose on validation, report on test, and nothing used in practice (e.g. a confidence threshold) is tuned on test; every result is judged against a simpler baseline, and "better" means a paired difference whose 95% CI excludes 0 (a tie on validation goes to the simpler model); every planned success criterion is reported as met, failed or inconclusive.

## 2. How the agent identifies analytical challenges

A tool measures; the agent judges. `diagnose.py` runs about a dozen generic checks on any dataset in the common format, each with its evidence and a coarse severity: size and features-per-sample ratio; missing values and empty modality entries; duplicates and train/test text overlap; **class imbalance** (ratio, rare classes, test counts); **label quality** (confidence columns, kNN label disagreement); train/test label shift; **technical covariates** (R² of every numeric metadata column on the top 10 PCs of each modality, *plus the part not explained by the reference label* — this separates "sequencing depth differs between cell types" from "depth shapes structure within a type"); **batch effects** (kNN batch mixing for any categorical metadata column, or "untestable" if none exists); **label signal per modality**; **text shortcuts** (does the text name its own label?); and **modality agreement** (overlap of neighbourhoods across modalities vs random).

The `challenges` skill then makes the agent decide, for *this objective*, whether each flag is **kept** (would change a conclusion), **noted** or **dismissed**, and maps each kept challenge to a consequence and a required response (e.g. imbalance → balanced accuracy, macro-F1 and per-class recall with CIs; technical covariate → per-cluster quality checks and marker inspection of suspect clusters; text shortcut + text absent at use → image-only model). The objective skill adds a **use-time constraint** (what will exist when the result is used), which proved decisive for ROCOv2.

## 3. How the agent selects analysis strategies

The `objective` skill turns the request into 2–4 questions and classifies each (structure discovery, differential, supervised prediction, integration, cross-modal, technical assessment). The `planning` skill maps *question type × data situation* to analyses, each with inputs, settings, a baseline that changes one factor, and a falsifiable success criterion; the agent writes this as `analysis_plan.md`, including binding "what would change the plan" triggers. During execution the `evaluation` skill tells the agent how to read every metric, when a result fails its criterion, and when it must revise ($\leq$ 3 revisions). Learned integration (`train.py`) is planned only when a cheaper analysis cannot answer the question — e.g. a shared embedding is needed for retrieval.

## 4. Tools and models

Python (NumPy, SciPy, pandas, scikit-learn), igraph + leidenalg (Leiden clustering), umap-learn, scanpy (Wilcoxon marker tests), PyTorch (learned integration; Apple MPS), frozen **BiomedCLIP** (ViT-B/16 + PubMedBERT, pretrained on PubMed figure–caption pairs) for image and text features, and the **Claude Code CLI** as agent runtime. Each run took under 5 minutes of wall-clock time and cost about US$0.45–0.55 in API usage (from the run transcripts).

## 5. Experimental results

The same agent, with the same instructions, was given two datasets and two objectives (verbatim objectives are at the top of each generated report). Table 1 shows how differently it behaved.

|  | **Report 1: 10x PBMC Multiome** (RNA + ATAC, 10,405 cells) | **Report 2: ROCOv2** (radiology figure + caption, 24,000 pairs) |
|:-------|:---------------------|:---------------------|
| Objective (short) | find populations, their markers, which both modalities support, and whether structure is technical | label the imaging modality of figures that arrive **without captions**; reliability per class, errors, practical use |
| Task types identified | structure discovery, differential, integration, technical | supervised prediction, error analysis, deployment |
| Challenges kept | technical covariates (gene count: 51% of RNA-PC variation, +33 points beyond cell type); 397× imbalance; RNA-derived noisy labels; weak cross-modal neighbourhood overlap; no batch column | **caption shortcut** (42% of captions name the label; words alone 0.91 balanced acc.); 62× imbalance (PET: 13 test images); no site/batch column |
| Plan (tools) | Leiden clustering of RNA, ATAC and joint at 3 resolutions → concordance → RNA and ATAC markers → technical checks | image-only classifiers: pretrained vs pixels, weighting, kNN vs logistic, chosen on val → test → error audit → abstention rule |
| Adaptation | **2 revisions**: a 723-cell cluster with 1/5 of typical RNA counts triggered a planned "depth-variant" re-clustering; the agent then found the component it would drop is *not* depth-related (r = −0.02), cancelled it, and judged the cluster from ATAC support, QC and markers | no trigger fired (logged); model chosen on a paired val difference (kNN vs logistic +0.009, CI 0.003–0.016); weighting a tie → unweighted |
| Key results | 12 stable joint clusters (stability ARI 0.85); 10 lineage populations with canonical markers (e.g. LYZ/FCN1, MS4A1/CD79A, GNLY/PRF1, JCHAIN/MZB1); RNA vs ATAC clusters ARI 0.46; 1 low-depth artefact cluster | balanced acc. 0.981 (0.974–0.986) vs 0.701 for pixels (paired +0.28, 0.25–0.32); recall $\geq$ 0.92 for every class; 42 of 57 errors = interventional X-rays called angiography; ECE 0.008 |
| Recommendation | use 10 populations; exclude the artefact cluster; T-cell subdivisions tentative; validate with doublet detection and more donors | use with a val-chosen confidence threshold (0.865: 91% auto-labelled at 0.993 accuracy); spot-check "angiography"; PET unproven |

![Evidence behind the two verdicts. (a) Report 1: joint clusters, reference labels and genes detected per cell — the low-depth cluster 4 is dark in the right panel. (b) Report 2: test confusion matrix and per-class recall — the only visible error is X-ray → angiography.](figures/results.png){width=78%}

**Robustness.** The choices diverged where the data did — unsupervised analyses for one dataset, supervised models and error audits for the other; learned integration was available but left unused by both, because no question needed a shared embedding. The tools also ran unchanged on an unseen variant (paired RNA+ATAC, all labels removed, different dimensions): label-based checks were skipped automatically and the technical/batch checks still reported.

## 6. Strengths and limitations

**Strengths.** (1) *Autonomy*: one command per dataset; no manual step between data and report. (2) *Challenge-driven plans*: the plan is written before analysis, every kept challenge has a planned response, and revisions are appended with their trigger — the reports show the agent changing course for a reason. (3) *Honest evaluation*: paired comparisons against one-factor baselines, val-only selection and thresholds, criteria reported as met/failed, and wording tied to label quality ("agreement with reference labels"). (4) *Traceability and reproducibility*: plan, decision log (with rejected alternatives) and exact commands are in every report; tools are deterministic and seeded; splits are fixed.

**Limitations.** (1) *Modality coverage*: counts, 2-D images and text only — no tabular clinical modality, 3-D volumes, spatial coordinates or survival outcomes; a new kind needs a new preprocessing spec. (2) *Pretrained image features* (BiomedCLIP) suit medical figures; histology would need a pathology encoder. (3) *LLM variability*: decisions can differ between invocations, and the agent still drifts from its own plan at times — in Report 1 the planned criterion "joint stability $\geq$ single-modality stability" was not reported (joint 0.85 vs RNA 0.90), and Report 2's headline calls PET "reliable" while its recommendations correctly say "cannot tell yet". (4) The agent occasionally computes small summaries with its own short scripts (saved to files, e.g. per-cluster QC medians, Wilson intervals) rather than tools. (5) Each dataset was run once with one seed; neither dataset has a batch column, so batch handling was exercised only as "untestable". (6) Iterative development: the instructions were tightened once after reviewing the first runs (binding revision triggers, val-chosen thresholds, tie rule, criteria reporting); both reports come from the revised agent.

## References

1. Rückert J. et al. (2024). ROCOv2: Radiology Objects in COntext version 2. *Scientific Data* 11:688.
2. 10x Genomics. 10k Human PBMCs, Multiome v1.0, Chromium X (public dataset).
3. Zhang S. et al. (2023). BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs. arXiv:2303.00915.
4. Traag V.A., Waltman L., van Eck N.J. (2019). From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* 9:5233.
5. Wolf F.A., Angerer P., Theis F.J. (2018). SCANPY: large-scale single-cell gene expression data analysis. *Genome Biology* 19:15.
6. Domínguez Conde C. et al. (2022). Cross-tissue immune cell analysis reveals tissue-specific features in humans (CellTypist). *Science* 376:eabl5197.
7. Anthropic. Claude Code documentation. https://docs.claude.com
