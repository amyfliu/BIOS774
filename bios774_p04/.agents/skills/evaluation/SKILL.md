---
name: evaluation
description: Judge each analysis result against its planned criterion, its baseline, chance and the known challenges; decide whether it is a finding, needs a revision, or is inconclusive.
---

# When to apply
After every analysis tool call (log an `analysis` decision), and for the
final test-split comparison (log `evaluation`). Read the JSON AND look at the
figure.

# General rules
- A number means nothing alone: put it next to its baseline / chance and
  its CI. "Better" requires a paired difference whose CI excludes 0
  (`classify.py --reference`, `compare_runs.py --reference`). Overlapping
  per-model CIs are not evidence of "no difference".
- Small classes: a recall of 1.0 on 9 samples has a CI of roughly 0.7–1.0.
  Say how many samples back every per-class claim.
- Each result is checked against the challenges it was meant to handle
  (imbalance → rare-class numbers; technical covariate → technical drive;
  shortcut → no text at use time; label noise → wording).
- Decide one of: **meets criterion** / **fails criterion → revision**
  (say which) / **inconclusive** (say what evidence is missing). Check the
  result against EVERY criterion the plan attached to it, word for word; a
  failed criterion is reported as failed (in the `analysis` decision and in
  the report), even when you still use the result — then say why.
- **Planned triggers are binding.** If a result matches a line of the plan's
  "What would change the plan", you must either run the revision or log an
  `iteration` decision explaining, with evidence, why it is not needed.
  Writing "no revision was needed" while a trigger fired is not allowed.
- **Choosing between candidates on val:** compare them with a paired
  difference on val (`classify.py --final-split val --reference <other>`).
  If its CI includes 0, the candidates are tied: prefer the simpler,
  better-calibrated or more interpretable one and say it was a tie — do not
  present the point-estimate winner as better.

# Structure discovery — `cluster_metrics.json`, `cluster.png`

| Metric | Read as | Rough guide |
|---|---|---|
| `stability_ari_mean` / `_min` | do the clusters survive resampling 80% of samples? | ≥ 0.8 stable; 0.6–0.8 the coarse groups are real, boundaries fuzzy; < 0.6 fragile — prefer a lower resolution |
| `silhouette` (cosine) | separation in the input space | > 0.2 clear; ~0 continuum (e.g. T-cell states) — not a failure, a property |
| `ari_<label>` / `nmi_<label>` | agreement with the reference labels | yardstick only; a cluster split of a big class lowers ARI without being wrong — check `composition`; NMI is less hurt by such splits but tends to rise with the number of clusters, so compare NMI only across resolutions with similar cluster counts |
| `composition` (majority, purity, second) | what each cluster is relative to the reference | purity ≥ 0.8 → named after its majority label; mixed clusters → read markers |
| `technical.<cov>.eta2` | share of the covariate's variance explained by cluster membership | compare with what biology predicts; the clusters in `clusters_far_from_median` are suspects |
| `smallest_cluster` | are rare populations resolved? | a reference class with < 1% of samples without its own cluster = not resolved at this resolution |

Choose the resolution to report by: stable (≥ 0.7), interpretable (markers
distinct), and matching the objective's granularity. Report the others in
the appendix.

**Suspect (technical) cluster test** — a cluster far from the median in a
QC covariate (e.g. high mitochondrial fraction, low gene count, short text)
AND whose markers are generic (mitochondrial/ribosomal/stress/housekeeping
genes, `MALAT1`, or no specific marker; for text: boilerplate words) is
likely a quality artefact, not a population. Say so; do not name it as a
cell type.

# Markers — `markers.md`, `markers.csv`, `markers.png`
- A marker is convincing when `log2fc` is large (≥ 1), `frac_in` ≫
  `frac_out`, and `padj` tiny. Genes expressed everywhere with small fold
  changes are not markers.
- You may interpret markers with domain knowledge (e.g. known immune marker
  genes), but label it as interpretation: "markers LYZ, FCN1 are typical of
  classical monocytes" — and check it against the reference-label
  composition when one exists. Agreement of both is strong evidence.
- For peaks (`chr:start-end (nearest gene)`) the nearest gene is a hint, not
  proof of regulation.

# Concordance — `concordance.json`, `concordance.png`
- `ari`/`nmi` overall agreement; `groups_a[*].status`: supported
  (Jaccard ≥ 0.5) / partial / not supported. A population "supported by both
  modalities" = supported or partial in per-modality concordance AND stable.
- A group present in one modality only may be real biology visible in only
  one layer (e.g. activation states in RNA) or noise — check its markers and
  stability before deciding.

# Supervised prediction — `classify_metrics.json`, `confusion.png`, `errors.csv`

| Metric | Read as |
|---|---|
| `balanced_accuracy` (+CI) vs `baselines.chance_balanced_accuracy` | headline when classes are imbalanced |
| `macro_f1` | punishes poor precision on rare classes (balanced weighting can raise recall but lower precision) |
| `accuracy` vs `baselines.majority_accuracy` | only meaningful next to the majority baseline |
| `per_class.recall` + `support` | the rare-class story; small support → wide uncertainty |
| `top_confusions` | which errors; are they plausible (similar-looking modalities, sibling cell types) or systematic? |
| `calibration_ece` | < 0.05 well calibrated: probabilities can be used to triage |
| `selective.rows` | abstention rule for practical use: threshold chosen on VAL, applied to test → the coverage and accuracy it really achieves; recommend THESE thresholds |
| `selective_oracle` | the same with the threshold re-picked on the evaluated split: optimistic, descriptive only — never recommend its thresholds |
| `vs_reference.*_diff_ci` | the paired answer to "is A better than B?" |

Error analysis: read the top rows of `errors.csv` (most confident errors);
join their ids with obs (captions, QC values, label confidence) to name a
cause: reference-label doubt, genuinely ambiguous sample, composite figure,
technical quality, sibling class.

# Learned representations — `metrics*.json`, `comparison_*.md`
See the integration skill for training health; judge structure (probe
balanced accuracy, kNN), retrieval (recall@k vs chance k/n), cross-modal
prediction (vs train-mean baseline) — always next to single-modality and
early-fusion baselines.

# When to revise the plan (≤ 3 revisions)
- a criterion failed for a fixable reason (resolution too fine; a technical
  cluster that needs a preprocessing variant; class weighting hurting
  precision on a rare class);
- a new challenge appeared (a suspect cluster; errors concentrated in
  low-confidence labels);
- a planned step became pointless (e.g. the second modality adds nothing;
  skip the expensive learned integration and say why).
Append a "Revision n" section to `analysis_plan.md` and log `iteration`
with before/after numbers.
