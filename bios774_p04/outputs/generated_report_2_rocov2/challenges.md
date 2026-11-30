| challenge | severity | evidence |
|---|---|---|
| class_imbalance | high | label: largest/smallest class = 62x; 0 classes with < 30 train samples; rarest test classes {'PET': 13} |
| text_shortcut | high | text reveals label: 42% of texts name it literally, words alone give 91% balanced accuracy - text cannot be an honest input for predicting label if text is unavailable at use time |
| technical_covariate | medium | text:biomedclip: 'text_length_words' explains 28% of its variation in the top 10 PCs (|corr| with PC1 0.44); 2% is explained by label alone, and adding the PCs to label raises R² by a further 27% - structure may partly reflect this covariate |
| modality_agreement | low | image:biomedclip vs text:biomedclip: neighbourhoods overlap 0.105 (random 0.0013, 84x) - modalities share local structure |
| batch_effect | unknown | no batch / donor / site column in the metadata - batch effects cannot be tested directly; technical covariates are checked instead |
| signal | info | image:biomedclip: label val balanced accuracy 0.97 (chance 0.17) |
| signal | info | text:biomedclip: label val balanced accuracy 0.95 (chance 0.17) |
| missing_values | none | no missing values or empty modality entries found |
