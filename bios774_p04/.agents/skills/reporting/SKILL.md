---
name: reporting
description: Turn the evidence into findings and recommendations, then write the generated report — consistent names, honest wording, figures that earn their place.
---

# When to apply
After the final evaluation. Log one `recommendation` decision, then run
`run_summary.py` and write the report in the AGENTS.md format.

# Findings
- One finding per planned question, each with: the answer in plain words,
  the 1–3 numbers that decide it (with baseline/chance and CI), and the
  figure that shows it.
- Use one name per thing, everywhere: "RNA-only clusters", "joint clusters",
  "image-only classifier (balanced weights)". A number always belongs to
  the same named analysis.
- Report every planned success criterion with its outcome (met / failed /
  inconclusive). A failed criterion is stated as failed, with what you did
  about it; never summarise as "mostly met" without naming the failures.
- Deployment rules (thresholds) come only from val-chosen settings
  (`selective.rows`), never from `selective_oracle`.
- Wording follows the challenges: "agreement with the reference labels"
  when labels are predicted; "suggestive" for claims resting on < 20 test
  samples; "likely a quality artefact" for suspect clusters.

# Recommendations — say what to DO
Pick from and adapt:
- **Use** (the analysis/model answers the objective; state for what and
  with which inputs);
- **Use with restrictions** (e.g. reliable for the large classes; send
  predictions below confidence t to manual review; do not use for class X
  until more samples exist);
- **Do not use / not supported** (and the better alternative);
- **Cannot tell** (what data would decide it: more rare-class samples, a
  batch column, independent labels...).
Each recommendation names its deciding numbers and what would change it.
Add 1–3 concrete next steps for the analyst (e.g. "validate the
low-quality cluster with doublet detection", "collect ≥ 100 PET images").

# Figures (main text: 3–5)
Pick the ones that decide the verdict: the challenges panel, the clustering
UMAP (clusters / labels / covariate), the markers heatmap, the confusion
matrix, the concordance heatmap. Look at each before writing its caption;
the caption states what is visible (e.g. "cluster 3 sits between T and NK
cells and is coloured bright in the gene-count panel").

# Report hygiene
- Main text without file names, flags or spec strings; the appendix keeps
  the technical record (decision log, plan, commands).
- The Answer line, Summary and Recommendations say the same thing.
- Limitations are about the analysis (labels, sample sizes, no batch
  column, single donor, one random seed...), not about the tools.
