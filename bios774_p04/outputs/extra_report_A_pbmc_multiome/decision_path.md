| # | Step | Decision | Why |
|--|------|------------------|-------------------------|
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
