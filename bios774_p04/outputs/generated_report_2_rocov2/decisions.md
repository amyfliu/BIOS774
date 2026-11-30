1. **Goal** *(objective skill)* — Q1 image-only classifier of 6 modalities (supervised); Q2 per-class reliability incl. PET with CIs; Q3 error sources; Q4 deployment use (abstention). Text NOT a deployed input. Criteria: macro-recall>=0.85 and every class recall>=0.8 with CI; image beats pixel baseline by paired CI>0; class weighting judged vs none.
   - *Evidence:* profile.json: caption words alone give 0.91 bal.acc, 0.42 captions name label; PET train 113
   - *Alternatives rejected:* Clustering/integration rejected: objective is prediction; fusing text rejected: captions absent at use
2. **Data prep** *(preprocessing skill)* — image:biomedclip (main), image:pixels32_pca50 (baseline), text:biomedclip (diagnosis/interpretation only)
   - *Evidence:* profile.json: 70% grayscale, median 296x256, 20000 train
   - *Alternatives rejected:* tfidf text features not needed; fine-tuning deferred
3. **Challenges** *(challenges skill)* — KEEP: class_imbalance (high): PET rare -> balanced metrics, per-class recall with CI, weighting compared; text_shortcut (high): captions absent at use -> image-only input, text only for interpretation; label_noise/ambiguity (not flagged, labels curated): inspect errors; batch_effect unknown (limitation: test papers differ from train). NOTE: technical_covariate (medium, text length on text features only; image R2 ~0.1) no consequence for image-only model
   - *Evidence:* challenges.json: ratio 62x, PET test n=13; words alone 0.91 bal.acc, 42% name label; image val bal.acc 0.97 (chance 0.17); text_length R2 0.28 text / ~0.10 image
   - *Alternatives rejected:* modality_agreement (low flag but 84x random) not relevant to image-only labelling; missing_values none
4. **Plan** *(planning skill)* — A1 image vs pixels; A2 weighting; A3 test final + abstention; A4 errors; A5 caption words interpretation. See analysis_plan.md
   - *Evidence:* challenges.json
   - *Alternatives rejected:* train.py fine-tuning/fusion: not needed unless val<0.90
5. **Method** *(planning skill)* — classify logreg image:biomedclip balanced vs none, val; pixel baseline; knn check; then test
   - *Evidence:* image val bal.acc 0.97 in diagnose
   - *Alternatives rejected:* mlp only if underfit; text fusion excluded
6. **Analysis** *(evaluation skill)* — A1 met: logreg balanced pretrained vs pixels, paired bal.acc diff CI excludes 0
   - *Evidence:* cls_img_logreg_bal vs cls_pix_logreg_bal val: 0.973 vs 0.629, diff +0.345 [0.322,0.368]
   - *Alternatives rejected:* none
7. **Analysis** *(evaluation skill)* — A2: weighting tie on bal.acc (logreg none-bal +0.003 [-0.002,0.007]; macro-F1 favours none +0.028 CI>0) -> use none. knn (k=15) beats logreg none: +0.009 [0.003,0.016]. knn ignores weights (identical). Choose knn, none. PET val recall 1.0 on n=9 only. No planned trigger fired (val bal.acc 0.985>=0.90, PET recall>=0.5)
   - *Evidence:* cls_img_logreg_none, cls_img_knn_none classify_metrics.json val; ECE 0.015 knn
   - *Alternatives rejected:* mlp not needed: no underfit
8. **Evaluate** *(evaluation skill)* — Final: kNN(k=15) on pretrained image features. Criteria: bal.acc>=0.90 MET; every class recall>=0.80 MET (lowest X-ray 0.924, CI 0.899-0.943); PET recall 1.0 on n=13 (Wilson CI 0.77-1.0, inconclusive precision of claim); ECE<0.05 MET (0.008); beats pixel kNN MET. logreg tie with knn on test (diff -0.004 CI incl 0). Angiography precision only 0.65 (42 X-rays called angiography)
   - *Evidence:* test_img_knn/classify_metrics.json: bal.acc 0.981 [0.974,0.986], macro-F1 0.952, acc 0.972 (majority 0.359, chance bal 0.167); vs pixels +0.280 [0.251,0.317]; recall_wilson_ci.json
   - *Alternatives rejected:* logreg: tie, no gain; balanced weighting: no gain
9. **Analysis** *(evaluation skill)* — A4/A5: 42 of 57 test errors are X-ray->Angiography (mean conf 0.73, only 3 at >=0.9); 21/42 captions mention vascular/interventional words (stent, balloon, catheter, contrast, ERCP) vs 58/565 for all X-ray; remaining errors CT/MRI cross-calls on reformats and cardiac/MR cholangiography, several caption names the other modality (label doubt). Caption markers per class are modality terms (descriptive only). Criterion met
   - *Evidence:* test_img_knn/errors.csv, classify_metrics.json top_confusions, xray_angio_errors.py output, text_words_by_label/markers.md
   - *Alternatives rejected:* no tuning on errors
10. **Recommend** *(reporting skill)* — Deploy image-only kNN labeller; route images with confidence below val-derived threshold 0.865 to review (9% of images, accuracy on kept 0.993) or 0.734 (4%; 0.983). Treat Angiography labels as low precision (0.65), spot-check; PET reliable-looking but n=13 only; confirm PET on more data.
   - *Evidence:* test_img_knn selective.rows; per_class
   - *Alternatives rejected:* caption fusion rejected (captions absent)
