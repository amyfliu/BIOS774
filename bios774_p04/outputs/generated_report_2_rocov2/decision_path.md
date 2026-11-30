| # | Step | Decision | Why |
|--|------|------------------|-------------------------|
| 1 | Goal | Image-only modality labeller needed | Deployed images arrive without captions, so text cannot be input |
| 2 | Data prep | Pretrained biomedical image features chosen | In-domain encoder suits figures; pixels kept as weak baseline |
| 3 | Challenges | Imbalance and caption shortcut dominate | Rare PET and caption leakage change how results are read |
| 4 | Plan | Image-only classifier with baselines | Captions absent at use; rare PET needs per-class evidence |
| 5 | Method | Logistic regression on pretrained features | Strong simple head; image only; compare to pixels and weighting |
| 6 | Analysis | Pretrained image features crush pixel baseline | Image-only labelling works; criterion on baseline met |
| 7 | Analysis | Class weighting gives no gain; knn wins | Weighting tied on balanced accuracy; neighbours beat linear model |
| 8 | Evaluate | Test: 0.98 balanced accuracy, image only | Beats pixel baseline; all classes above 0.8 recall |
| 9 | Analysis | Errors: interventional X-rays mistaken for angiography | Fluoroscopy images resemble angiograms; label boundary is blurry |
| 10 | Recommend | Use with confidence-based human review | Small error rate, concentrated in low-confidence cases |
