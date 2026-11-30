| challenge | severity | evidence |
|---|---|---|
| class_imbalance | high | label: largest/smallest class = 397x; 2 classes with < 30 train samples; rarest test classes {'Megakaryocyte precursor': 2, 'Plasma cells': 6, 'pDC': 7} |
| class_imbalance | high | label_fine: largest/smallest class = 243x; 3 classes with < 30 train samples; rarest test classes {'CD16- NK cells': 5, 'Megakaryocyte precursor': 2, 'Naive B cells': 19, 'Plasma cells': 6, 'pDC': 7} |
| technical_covariate | high | rna:log1p_hvg2000_pca50: 'n_genes_rna' explains 51% of its variation in the top 10 PCs (|corr| with PC1 0.38); 27% is explained by label alone, and adding the PCs to label raises R² by a further 33% - structure may partly reflect this covariate |
| technical_covariate | high | atac:tfidf_lsi50_drop1: 'n_counts_atac' explains 11% of its variation in the top 10 PCs (|corr| with PC1 0.31); 8% is explained by label alone, and adding the PCs to label raises R² by a further 37% - structure may partly reflect this covariate |
| technical_covariate | high | atac:tfidf_lsi50_drop1: 'n_peaks_atac' explains 11% of its variation in the top 10 PCs (|corr| with PC1 0.26); 16% is explained by label alone, and adding the PCs to label raises R² by a further 33% - structure may partly reflect this covariate |
| high_dimensional | medium | rna: 25598 raw features vs 7285 train samples - reduce dimension / regularise before modelling |
| high_dimensional | medium | atac: 111698 raw features vs 7285 train samples - reduce dimension / regularise before modelling |
| label_uncertainty | medium | label_fine: labels are predictions, 16% with confidence < 0.5 and 25% < 0.8 - treat as noisy reference, not ground truth |
| technical_covariate | medium | rna:log1p_hvg2000_pca50: 'n_counts_rna' explains 36% of its variation in the top 10 PCs (|corr| with PC1 0.32); 29% is explained by label alone, and adding the PCs to label raises R² by a further 23% - structure may partly reflect this covariate |
| technical_covariate | medium | rna:log1p_hvg2000_pca50: 'n_counts_atac' explains 24% of its variation in the top 10 PCs (|corr| with PC1 0.20); 8% is explained by label alone, and adding the PCs to label raises R² by a further 20% - structure may partly reflect this covariate |
| technical_covariate | medium | rna:log1p_hvg2000_pca50: 'n_peaks_atac' explains 29% of its variation in the top 10 PCs (|corr| with PC1 0.32); 16% is explained by label alone, and adding the PCs to label raises R² by a further 17% - structure may partly reflect this covariate |
| technical_covariate | medium | atac:tfidf_lsi50_drop1: 'n_counts_rna' explains 10% of its variation in the top 10 PCs (|corr| with PC1 0.16); 29% is explained by label alone, and adding the PCs to label raises R² by a further 18% - structure may partly reflect this covariate |
| technical_covariate | medium | atac:tfidf_lsi50_drop1: 'n_genes_rna' explains 11% of its variation in the top 10 PCs (|corr| with PC1 0.14); 27% is explained by label alone, and adding the PCs to label raises R² by a further 22% - structure may partly reflect this covariate |
| label_structure_mismatch | medium | label_fine: in the most informative features (rna:log1p_hvg2000_pca50) 16% of samples have neighbours mostly of another label - labels overlap or are noisy |
| modality_agreement | low | rna:log1p_hvg2000_pca50 vs atac:tfidf_lsi50_drop1: neighbourhoods overlap 0.030 (random 0.0013, 24x) - modalities share local structure |
| batch_effect | unknown | no batch / donor / site column in the metadata - batch effects cannot be tested directly; technical covariates are checked instead |
| signal | info | rna:log1p_hvg2000_pca50: label val balanced accuracy 0.98 (chance 0.12) |
| signal | info | rna:log1p_hvg2000_pca50: label_fine val balanced accuracy 0.85 (chance 0.06) |
| signal | info | atac:tfidf_lsi50_drop1: label val balanced accuracy 0.91 (chance 0.12) |
| signal | info | atac:tfidf_lsi50_drop1: label_fine val balanced accuracy 0.83 (chance 0.06) |
| missing_values | none | no missing values or empty modality entries found |
