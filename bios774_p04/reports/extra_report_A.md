# extra_report_A: PBMC Multiome — does chromatin accessibility add to gene expression for telling cell types apart?

**Objective (user's words):** "Does chromatin accessibility help tell immune cell types apart beyond what gene expression alone gives, especially for the rare types? I want a clear yes or no per cell type."

**Answer:** Mostly no. When a classifier is trained on the reference labels, adding accessibility to expression helps reliably only for monocytes (a small gain). It does not help T cells, B cells, ILC or DC. The rarest types (pDC, plasma cells, megakaryocyte precursors) cannot be judged this way, because expression already gets them all right and there are only 7, 6 and 2 test cells. Without labels, accessibility does help separate plasmacytoid DC (pDC) and DC, which expression-only clusters blur. Use expression for labelling, and add accessibility for label-free discovery of rare dendritic populations.

## 1. Summary

- **Question:** For each of 8 immune cell types, does adding accessibility (ATAC) to expression (RNA) improve identification?
- **Approach:** Logistic regression on RNA alone, ATAC alone and both combined, with paired bootstrap tests per type on the held-out test set. Unsupervised clustering with each input checks whether rare types get their own cluster.
- **Findings:** Overall balanced accuracy is 0.976 (RNA), 0.953 (ATAC) and 0.974 (both). The difference "both minus RNA" is −0.001 (95% CI −0.015 to 0.009). Only monocyte recall gains reliably (+0.017, CI 0.005 to 0.031). In clustering, ATAC isolates pDC (overlap with the reference type 0.92 vs 0.19 for RNA) and DC (0.75 vs 0.39).
- **Recommendation:** RNA alone is enough for labelling with these labels. Include ATAC when looking for rare dendritic cell groups without labels. Rare-type claims need more cells.

## 2. Data at a glance

- 10,405 nuclei from one healthy donor, measured for RNA (25,598 genes) and ATAC (111,698 peaks) in the same cells. Split 70/15/15 into train, validation and test.
- Reference labels (8 coarse types) were predicted by a classifier (CellTypist) from RNA alone. Results are therefore "agreement with the reference labels", and RNA is favoured by construction. A "no" for ATAC is a conservative statement.
- Class sizes (all cells): T cells 6239, Monocytes 2780, ILC 586, B cells 555, DC 143, pDC 48, plasma cells 39, megakaryocyte precursors 15. Test counts for the three rarest are 7, 6 and 2.

![Data profile: training counts per type and library-size distributions](../outputs/extra_report_A_pbmc_multiome/profile.png){width=90%}

*Left: the training set is dominated by T cells and monocytes; the three rarest types are barely visible. Middle and right: RNA and ATAC library sizes are unimodal with a low-count tail.*

## 3. Analytical challenges

| challenge | evidence | why it matters here | how the plan handles it |
|:---|:---|:---|:---|
| Class imbalance (high) | largest/smallest class 397×; test n = 2, 6, 7 for the rarest | rare-type recall has very wide CIs | balanced weights; per-type recall with CI and n; tiny classes called inconclusive |
| Labels derived from RNA | CellTypist on RNA | favours RNA, understates ATAC | wording "agreement with the reference labels"; "no" read as conservative |
| Ceiling effect | RNA-only validation balanced accuracy 0.98 | little room for any gain | paired per-type tests |
| Technical covariates | gene count explains 51% of RNA structure (27% by label alone); ATAC depth 11% | structure may partly reflect depth | cluster-level covariate checks; no correction |
| Modalities share structure | neighbourhood overlap 24× random | combining is testable | RNA vs RNA+ATAC comparison |
| No batch column; single donor | — | batch effects cannot be tested | stated as a limitation |

## 4. Analysis plan

- Q1/Q2 (classification on val, then test): RNA vs ATAC vs both, one factor at a time. Criterion: ATAC helps a type if the paired recall difference (both − RNA) has a CI above 0 on test.
- Q3 (clustering and concordance): RNA, ATAC and joint clusters at 3 resolutions. Criterion: stability ≥ 0.7; a rare type is "supported" if a cluster overlaps it with Jaccard ≥ 0.5.
- No revision was needed. The planned trigger on suspect clusters was checked and did not require a change (see decision 10). Full plan in Appendix B.

## 5. Decision path

| # | Step | Decision | Why |
|:---|:------|:------------------|:-------------------------|
| 1 | Goal | Does ATAC add to RNA per cell type | Compare RNA alone against RNA plus ATAC for each cell type |
| 2 | Data prep | Standard features for each modality | RNA-like and ATAC-like profiles call for standard reductions |
| 3 | Challenges | Imbalance, label bias, ceiling effect matter | Rare types have few test cells; labels come from RNA |
| 4 | Plan | Compare RNA, ATAC, RNA+ATAC per type | Paired per-type test is the cheapest honest answer |
| 5 | Method | Logreg per input, class-weight compared | Simple models isolate the value of adding ATAC |
| 6 | Method | Cluster each modality and joint | Unsupervised check of rare-type recovery |
| 7 | Analysis | Val: balanced weighting chosen | Rare-type recall is the goal; balanced raises balanced accuracy |
| 8 | Analysis | Test: ATAC adds little supervised | Joint matches RNA overall; only monocytes gain reliably |
| 9 | Analysis | Unsupervised: ATAC separates pDC and DC | RNA clusters merge them; ATAC and joint clusters isolate them |
| 10 | Adjust | No revision needed; trigger checked | Far-from-median clusters are real types, not artefacts |
| 11 | Evaluate | Final per-type verdicts | Verdicts follow the planned paired-CI rule on test |
| 12 | Recommend | Use RNA; add ATAC for pDC/DC discovery | ATAC adds no supervised gain overall but resolves rare myeloid groups |

The turning point was the validation result. RNA alone was already at 0.98 balanced accuracy, so labelled gains from ATAC could not be large. That made the unsupervised cross-check the place where ATAC's value shows.

## 6. Results
### 6.1 Does ATAC add to RNA when predicting the labels? (Q1/Q2)
Class weighting: balanced weights were chosen on validation because they give higher balanced accuracy than no weighting (difference −0.019 for no weighting, CI −0.042 to −0.004). No weighting gave higher macro-F1 (+0.055, CI 0.002 to 0.102), a trade-off that favours rare-type recall. On test (balanced weights):

| input | balanced accuracy (95% CI) | macro-F1 | difference vs RNA, balanced accuracy (95% CI) |
|:---|:---|---:|:---|
| RNA alone (baseline) | 0.976 (0.960–0.987) | 0.887 | — |
| ATAC alone | 0.953 (0.902–0.983) | 0.931 | −0.023 (−0.075 to 0.012) |
| RNA + ATAC | 0.974 (0.954–0.989) | 0.958 | −0.001 (−0.015 to 0.009) |

Overall, ATAC adds nothing to balanced accuracy (criterion not met). It raises macro-F1 by +0.071 (CI 0.010 to 0.114), through fewer false alarms for some rare types, not through higher recall.

Per cell type (recall, RNA+ATAC minus RNA, paired bootstrap on test cells):

| cell type | test n | RNA recall | RNA+ATAC recall | difference (95% CI) | verdict: does ATAC help? |
|:---|---:|---:|---:|:---|:---|
| Monocytes | 417 | 0.974 | 0.990 | +0.017 (0.005 to 0.031) | **Yes** (small) |
| T cells | 936 | 0.949 | 0.957 | +0.009 (−0.001 to 0.018) | No |
| B cells | 83 | 0.988 | 1.000 | +0.012 (0.000 to 0.036) | No (CI touches 0; 1 cell) |
| ILC | 88 | 0.943 | 0.943 | 0.000 (−0.034 to 0.034) | No |
| DC | 21 | 0.952 | 0.905 | −0.048 (−0.143 to 0.000) | No (suggestive, n = 21) |
| pDC | 7 | 1.000 | 1.000 | 0.000 | Cannot tell: RNA already perfect, n = 7 |
| Plasma cells | 6 | 1.000 | 1.000 | 0.000 | Cannot tell: n = 6 |
| Megakaryocyte precursor | 2 | 1.000 | 1.000 | 0.000 | Cannot tell: n = 2 |

For the three rarest types, there is no room to improve and almost no cells to test. A "yes" or "no" cannot be defended here. ATAC alone matches RNA on every type except plasma cells (0.83, 5 of 6 correct), which is based on one cell.

![Test confusion matrix and per-type recall for RNA + ATAC](../outputs/extra_report_A_pbmc_multiome/test_joint_bal/confusion.png){width=80%}

*Nearly all mass is on the diagonal. The weakest types are DC (0.90) and ILC (0.94), confused with monocytes and T cells; the three rarest types sit at 1.00 on 7, 6 and 2 cells.*

### 6.2 Without labels, do RNA, ATAC or joint clusters recover the rare types? (Q3)
Clusters (resolution 0.8) are stable in all three views (stability ARI: RNA 0.90, ATAC 0.76, joint 0.85; criterion ≥ 0.7 met). Overlap (Jaccard) of the best cluster with each reference type:

| type (all cells) | RNA clusters | ATAC clusters | joint clusters |
|:---|---:|---:|---:|
| pDC (48) | 0.19 | 0.92 | 0.94 |
| DC (143) | 0.39 | 0.75 | 0.75 |
| Plasma cells (39) | 0.87 | 1.00 | 0.85 |
| Megakaryocyte precursors (15) | 0.05 | 0.01 | 0.21 |

ATAC and joint clusters isolate pDC and DC, which RNA clusters merge into one mixed cluster (purity 0.44). Markers of the joint pDC cluster (TCF4, PLD4) fit pDC; this is interpretation, supported by agreement with the reference labels. Plasma cells are found equally by all views. Megakaryocyte precursors (15 cells) are not resolved by any view (criterion not met). These counts are small, so the pDC and DC results are suggestive rather than definitive.

![Reference types vs ATAC clusters](../outputs/extra_report_A_pbmc_multiome/conc_label_atac/concordance.png){width=75%}

*pDC maps almost entirely to one ATAC cluster (c13) and DC to another (c11); megakaryocyte precursors fall inside a large T-cell-dominated cluster (c2).*

![Joint clusters coloured by reference label and gene count](../outputs/extra_report_A_pbmc_multiome/joint_clusters/cluster.png){width=90%}

*Left and middle: B cells, plasma cells and pDC form separate islands in the joint map; T cells form one continuous mass. Right: plasma cells and monocytes have higher gene counts, which is expected biology rather than an artefact. Clusters far from the median in a QC measure (8, 11) have specific markers (HLA-DR; JCHAIN, MZB1). Cluster 9 (73 cells, ribosomal markers, purity 0.49) is likely a low-information cluster and is not named as a type.*

## 7. Recommendations

- **Use RNA alone** for labelling cell types against these labels. Adding ATAC changed balanced accuracy by −0.001 (CI −0.015 to 0.009). Only monocytes gain reliably (+0.017).
- **Use ATAC (alone or joint) for label-free discovery** of rare dendritic populations: pDC overlap 0.92–0.94 vs 0.19 and DC 0.75 vs 0.39 for RNA clusters.
- **Cannot tell** for pDC, plasma cells and megakaryocyte precursors in a supervised sense (n = 7, 6, 2; RNA already perfect). Next steps: collect more cells of these types; use labels not derived from RNA (for example surface-protein or manual gating); repeat in more than one donor.
- What would change this: a CI above 0 for any type's recall difference in a larger test set, or labels derived independently of RNA.

## 8. Limitations

- Labels are RNA-predicted, so the comparison favours RNA; a true ATAC benefit may be hidden.
- Rare-type results rest on 2–7 test cells (15–48 cells in clustering); CIs are wide.
- One donor and no batch column: batch effects could not be tested.
- Single split and single random seed; one model family (logistic regression) on 50-dimensional reductions. Fine labels (17 types) were not analysed.
- The per-type paired test was computed by a small script from the saved test predictions (not a shared tool).

## Appendix A. Full decision log

1. **Goal** *(objective skill)* — Q1: per-class recall, RNA-only vs RNA+ATAC early fusion (supervised, paired CI, test). Q2: ATAC-only vs RNA-only per class (signal). Q3: do unsupervised clusters from ATAC/joint recover rare types better (cluster.py, concordance). Use-time: both modalities assumed available (question is added value); no deployment constraint. Labels=coarse 'label' (CellTypist from RNA, noisy reference, biased toward RNA). Criterion: ATAC helps a type = paired recall difference (joint minus RNA) CI excludes 0 on test, else 'no'; rare classes with <=7 test cells reported inconclusive.
   - *Evidence:* profile.json: 8 classes, test counts 936/417/88/83/21/7/6/2; smallest train class 11
   - *Alternatives rejected:* Fine labels (17) rejected for headline: more noise, tinier classes; deep integration (train.py) rejected: question is added information, not embedding quality
2. **Data prep** *(preprocessing skill)* — rna: log1p_hvg2000_pca50; atac: tfidf_lsi50_drop1 (first component correlates with depth r=0.86, so dropped)
   - *Evidence:* profile.json: rna 68% nonzeros =1, atac 10% =1 but 91.8% zeros, 111698 peaks; atac__tfidf_lsi50_drop1.json depth r=0.86
   - *Alternatives rejected:* lsi100/pca100: only if fine-vs-coarse gap shows; no-drop1 rejected since r>=0.7
3. **Challenges** *(challenges skill)* — Kept: (1) class_imbalance high: rare test n=2/6/7 -> per-class recall with CIs, balanced weighting, rare classes called inconclusive if CI wide; (2) label_uncertainty/RNA-derived labels: favour RNA -> say agreement with reference labels; a 'no' for ATAC is conservative; (3) ceiling: RNA val bal. acc 0.98 leaves little room -> paired per-class tests; (4) technical_covariate high (n_genes_rna, n_counts_atac) -> mostly label-linked, note; check in clustering; (5) modality_agreement 24x random -> shared structure, fusion testable. Noted: high_dimensional (handled by PCA/LSI), batch unknown (limitation).
   - *Evidence:* challenges.json: imbalance 397x; test rare 2/6/7; rna val BA 0.98, atac 0.91, chance 0.12; kNN overlap 0.030 vs random 0.0013
   - *Alternatives rejected:* label_fine challenges dismissed for headline: noisier, 16% conf<0.5
4. **Plan** *(planning skill)* — Classify val then test (logreg) RNA vs ATAC vs concatenation with paired differences per class; cluster cross-check; no deep training
   - *Evidence:* analysis_plan.md
   - *Alternatives rejected:* train.py integration rejected: no shared space needed
5. **Method** *(planning skill)* — classify logreg: rna, atac, rna+atac; balanced vs none on val; reference=RNA same weighting
   - *Evidence:* challenges.json signal rna 0.98 atac 0.91
   - *Alternatives rejected:* knn/mlp: unnecessary, signal already high
6. **Method** *(planning skill)* — cluster.py rna, atac, joint at 0.3,0.8,1.5; concordance vs label
   - *Evidence:* kNN overlap 24x random
   - *Alternatives rejected:* skip: but rare-type question merits unsupervised check
7. **Analysis** *(evaluation skill)* — A1 done. Use balanced logreg. Joint vs RNA val BA diff -0.014 CI [-0.035,0.004] (tie); ATAC alone BA 0.916 vs RNA 0.983 diff -0.066 CI [-0.136,0.006]; weight none vs balanced BA -0.019 CI [-0.042,-0.004] but macro-F1 +0.055 CI [0.002,0.102] (tradeoff). Criteria: ATAC-alone>=0.8 met; weighting chosen by balanced accuracy.
   - *Evidence:* val_rna_bal, val_rna_none, val_atac_bal, val_joint_bal classify_metrics.json
   - *Alternatives rejected:* none weighting: better precision but lower rare recall, objective stresses rare types
8. **Analysis** *(evaluation skill)* — A2 done on test. Overall BA RNA 0.976, ATAC 0.953, joint 0.974; joint-RNA BA diff -0.001 CI [-0.015,0.009] (no gain); macro-F1 +0.071 CI [0.010,0.114] (precision of rare types). Per-type recall joint-RNA: Monocytes +0.017 [0.005,0.031] n=417 (criterion met); B +0.012 [0.000,0.036], T +0.009 [-0.001,0.018], ILC 0.000, DC -0.048 [-0.143,0] (not met); pDC/Plasma/Mk recall already 1.0 at n=7/6/2 (inconclusive)
   - *Evidence:* test_*_bal/classify_metrics.json; per_class_paired/paired_recall.json
   - *Alternatives rejected:* none
9. **Analysis** *(evaluation skill)* — A3/A4 at res 0.8: stability RNA 0.90, ATAC 0.76, joint 0.85 (>=0.7 met). Jaccard vs reference: pDC RNA 0.19, ATAC 0.92, joint 0.94; DC RNA 0.39, ATAC 0.75, joint 0.75; Plasma 0.87/1.0/0.85; Megakaryocyte 0.05/0.01/0.21 (unresolved by all). Joint pDC cluster markers TCF4, PLD4 (interpretation: pDC). Criterion met for pDC, DC; not for Megakaryocyte
   - *Evidence:* *_clusters/cluster_metrics.json, conc_label_*/concordance.json, joint_clusters_markers/markers.md
   - *Alternatives rejected:* none
10. **Adjust** *(evaluation skill)* — Plan trigger on QC-far clusters checked: joint clusters 8 (DC, HLA-DR markers) and 11 (plasma, JCHAIN/MZB1) are far in RNA counts but have specific markers -> biology; cluster 9 (ribosomal markers, purity 0.49, 73 cells) is a likely low-information cluster, not named as a type. Other triggers did not fire (ATAC BA 0.953 > 0.8). Megakaryocyte n=2 reported inconclusive as planned.
   - *Evidence:* cluster_metrics.json technical; markers.md
   - *Alternatives rejected:* extra differential runs rejected: not needed
11. **Evaluate** *(evaluation skill)* — Supervised (labels from RNA): YES Monocytes; NO B, T, ILC, DC; INCONCLUSIVE pDC, Plasma, Megakaryocyte (RNA already perfect, n=7/6/2). Unsupervised: ATAC helps separate pDC and DC (yes); Plasma equal; Megakaryocyte unresolved.
   - *Evidence:* paired_recall.json; conc_label_*
   - *Alternatives rejected:* fine labels not analysed
12. **Recommend** *(reporting skill)* — For labelling with RNA-derived labels, RNA alone suffices (small gain for monocytes only). For label-free discovery of rare dendritic populations, include ATAC. Confirm rare-type claims with more cells and non-RNA-derived labels.
   - *Evidence:* see evaluation
   - *Alternatives rejected:* recommend joint everywhere: rejected, overall BA diff CI includes 0

## Appendix B. Full analysis plan

# Analysis plan — extra_report_A_pbmc_multiome
Objective (user's words): "Does chromatin accessibility help tell immune cell types apart beyond what gene expression alone gives, especially for the rare types? I want a clear yes or no per cell type."
Reading: Q1 per cell type, does adding ATAC to RNA improve identification of that type? Q2 how much does ATAC alone carry per type vs RNA alone? Q3 (unsupervised cross-check) do clusters from joint/ATAC recover rare types better than RNA clusters?
Use-time constraint: none stated; both modalities assumed available (question is added value). Label policy: `label` (8 coarse CellTypist types, predicted from RNA = noisy reference, biased toward RNA); fit on train, choose on val, report on test.

## Challenges and how they are handled

| # | challenge | evidence | consequence | handled by |
|:---|:---|:---|:---|:---|
| 1 | class imbalance (high) | 397x; test n = 2/6/7 for rarest | rare-type recall has huge CIs | balanced weighting vs none on val; per-class recall + CI + n; rare types with CI too wide = inconclusive, not "no" |
| 2 | labels derived from RNA | CellTypist on RNA | RNA favoured; ATAC gain understated | wording "agreement with reference labels"; a "no" is labelled conservative |
| 3 | ceiling | RNA val BA 0.98 | little room to improve | paired bootstrap differences per class |
| 4 | technical covariates | high R2 for n_genes, n_counts_atac | structure partly depth | check `technical` in clustering; no correction |
| 5 | modality agreement 24x random | kNN overlap 0.030 | fusion is testable | A3 vs A1 |

## Analyses
| step | question | analysis (tool) | inputs | method + settings | baseline | success criterion |
| A1 | Q1/Q2 | classify val: RNA, ATAC, RNA+ATAC | rna:log1p_hvg2000_pca50, atac:tfidf_lsi50_drop1 | logreg, balanced vs none, select by balanced_accuracy, final-split val | RNA alone | choose class weight; tie -> simpler (none) |
| A2 | Q1/Q2 | classify test: RNA (baseline), ATAC, RNA+ATAC | same | chosen weighting, final-split test, --reference RNA | RNA alone | per type: ATAC helps = paired recall diff (joint - RNA) CI excludes 0 and >0; overall: BA diff CI excludes 0 |
| A3 | Q3 | cluster: rna, atac, rna+atac | same features | resolutions 0.3,0.8,1.5 | RNA clusters | joint "helps" rare type if it gets its own cluster (purity>=0.8) where RNA does not; stability ARI >= 0.7 |
| A4 | Q3 | concordance clusters vs label (rna vs joint) | A3 clusters | per-group Jaccard | RNA | rare type supported (Jaccard >= 0.5) |

## Order and dependencies
A1 -> A2 ; A3 -> A4 (independent of A1/A2)

## What would change the plan

- if RNA/ATAC/joint val differences all include 0 and class weight ties, use `none` and skip further tuning;
- if ATAC-alone BA < 0.8 on val, drop ATAC-weighted variants and report ATAC as weak;
- if a cluster is far from median in a QC covariate with generic markers, run differential.py on it;
- if any rare type has < 10 test cells, report it as inconclusive regardless of point estimate.

## Appendix C. Additional results

- Validation: RNA 0.983 (CI 0.974–0.989), ATAC 0.916 (0.847–0.987), RNA+ATAC 0.969 (0.945–0.987); RNA+ATAC minus RNA −0.014 (−0.035 to 0.004), a tie.
- Cluster counts and agreement with reference labels at resolution 0.8 (ARI): RNA 12 clusters 0.342, ATAC 15 clusters 0.247, joint 12 clusters 0.391. Reference types with a supported match: RNA 4 of 8, ATAC 6 of 8, joint 6 of 8.
- Per-type paired recall table: `per_class_paired/paired_recall.json`.

## Appendix D. Glossary

- **ATAC / chromatin accessibility:** which DNA regions are open in a cell. **RNA:** gene expression.
- **Balanced accuracy:** mean recall across types, so rare types count equally. **Recall:** fraction of a type's cells correctly identified.
- **Paired bootstrap CI:** 95% interval for a difference measured on the same cells, by resampling cells.
- **pDC / DC:** plasmacytoid / conventional dendritic cells. **ILC:** innate lymphoid cells.
- **Jaccard overlap:** shared cells divided by combined cells of a type and a cluster (1 = identical).
- **Stability ARI:** how well clusters re-appear after resampling 80% of cells.

## Appendix E. Reproduce
Tool calls in the order the agent ran them (smoke tests and --help omitted):

```bash
python3 tools/inspect_data.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome --modality rna --spec log1p_hvg2000_pca50
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome --modality atac --spec tfidf_lsi50_drop1
python3 tools/diagnose.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome --features rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/val_rna_bal --label label --inputs rna:log1p_hvg2000_pca50 --model logreg --class-weight balanced --final-split val
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/val_rna_none --label label --inputs rna:log1p_hvg2000_pca50 --model logreg --class-weight none --final-split val
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/val_atac_bal --label label --inputs atac:tfidf_lsi50_drop1 --model logreg --class-weight balanced --final-split val --reference outputs/extra_report_A_pbmc_multiome/val_rna_bal
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/val_joint_bal --label label --inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1 --model logreg --class-weight balanced --final-split val --reference outputs/extra_report_A_pbmc_multiome/val_rna_bal
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/val_rna_none --label label --inputs rna:log1p_hvg2000_pca50 --model logreg --class-weight none --final-split val --reference outputs/extra_report_A_pbmc_multiome/val_rna_bal
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/test_rna_bal --label label --inputs rna:log1p_hvg2000_pca50 --model logreg --class-weight balanced --final-split test
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/test_atac_bal --label label --inputs atac:tfidf_lsi50_drop1 --model logreg --class-weight balanced --final-split test --reference outputs/extra_report_A_pbmc_multiome/test_rna_bal
python3 tools/classify.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/test_joint_bal --label label --inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1 --model logreg --class-weight balanced --final-split test --reference outputs/extra_report_A_pbmc_multiome/test_rna_bal
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/rna_clusters --inputs rna:log1p_hvg2000_pca50 --resolutions 0.3,0.8,1.5
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/joint_clusters --inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1 --resolutions 0.3,0.8,1.5
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/atac_clusters --inputs atac:tfidf_lsi50_drop1 --resolutions 0.3,0.8,1.5
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/conc_label_rna --a label --b outputs/extra_report_A_pbmc_multiome/rna_clusters/clusters.csv:res_0.8 --names "Reference label,RNA clusters"
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/conc_label_atac --a label --b outputs/extra_report_A_pbmc_multiome/atac_clusters/clusters.csv:res_0.8 --names "Reference label,ATAC clusters"
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/conc_label_joint --a label --b outputs/extra_report_A_pbmc_multiome/joint_clusters/clusters.csv:res_0.8 --names "Reference label,Joint clusters"
python3 tools/differential.py --data data/pbmc_multiome --out outputs/extra_report_A_pbmc_multiome/joint_clusters_markers --modality rna --groups outputs/extra_report_A_pbmc_multiome/joint_clusters/clusters.csv:res_0.8
```
