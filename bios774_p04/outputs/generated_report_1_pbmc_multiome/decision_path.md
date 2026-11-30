| # | Step | Decision | Why |
|--|------|------------------|-------------------------|
| 1 | Goal | Find populations, markers, cross-modal support, technical drivers | Unsupervised discovery plus technical check; labels only a yardstick |
| 2 | Data prep | Standard normalisation per modality | RNA is overdispersed counts; ATAC near-binary, depth-linked first component |
| 3 | Challenges | Technical covariates and rare types matter most | Depth and gene count track PCs; rare cell types risk being merged |
| 4 | Plan | Cluster per modality and jointly, then markers | Discovery question; support and technical checks need per-modality clusters |
| 5 | Method | Graph clustering on RNA, ATAC, joint | Stability and technical drive come with clustering |
| 6 | Method | Compare RNA and ATAC clusters | Support by both data types needs partition overlap |
| 7 | Method | Marker tests per joint cluster | Defining genes and peaks per population |
| 8 | Analysis | Joint clusters stable; one low-depth cluster | Stability met; cluster 4 has far lower counts and generic markers |
| 9 | Adjust | Skip depth-drop recluster; first component isn't depth | RNA first component barely tracks depth, so dropping removes biology |
| 10 | Evaluate | Criteria outcomes for discovery | Report every planned criterion as met, failed or inconclusive |
| 11 | Recommend | Use ten populations; drop low-depth cluster | Lineage populations are stable and cross-modal; one cluster is depth-driven |
