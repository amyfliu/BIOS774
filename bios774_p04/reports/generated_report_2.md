# generated_report_2: ROCOv2 — labelling the imaging modality of figures without captions

**Objective (user's words):** "We want to automatically label the imaging modality (CT, MRI, X-ray, ultrasound, angiography, PET) of radiology figures that will come WITHOUT captions. Build and evaluate such a labeller, tell me how reliable it is for each modality including the rare ones, what the main sources of error are, and how it should be used in practice."

**Answer:** An image-only labeller reaches 0.981 balanced accuracy (95% CI 0.974–0.986; chance 0.167) on papers it has never seen. It is reliable for CT, MRI, ultrasound and (on only 13 test images) PET. It is weaker for X-ray, 7.6% of which it calls angiography. Use it with automatic review of low-confidence images and a spot-check of everything it labels angiography.

## 1. Summary

- **Question:** How well can the modality be read from the image alone, per class, where does it fail, and how should it be used?
- **Approach:** A frozen biomedical image encoder (BiomedCLIP) with a simple classifier, compared with a raw-pixel baseline; model choices on validation data, numbers from the paper-disjoint test set. Captions were never a model input.
- **Findings:** Balanced accuracy 0.981 vs 0.701 for pixels (paired difference +0.280, CI 0.251–0.317). Every class has recall ≥ 0.92. Angiography precision is only 0.65, caused by interventional X-rays.
- **Recommendation:** Deploy with a confidence threshold chosen on validation; spot-check angiography; collect more PET images before trusting its figure.

## 2. Data at a glance

- 24,000 figures (20,000 train / 2,000 val / 2,000 test), six curated modality labels; test papers differ from train papers.
- Strong imbalance: CT is 62 times more frequent than PET (113 train images, 13 test images).
- Captions name the modality in 42% of cases and words alone give 0.91 balanced accuracy, so captions would "solve" the task but are absent at use time.
- No batch, site or scanner column exists, so batch effects cannot be tested.

![Profile of the data: class counts (PET tiny), example images, caption length](../outputs/generated_report_2_rocov2/challenges.png){width=90%}
*Left: training images per class on a log scale (PET far below the rest). Middle: text length explains 28% of caption-feature variation but ~10% of image-feature variation. Right: both image and caption features separate the labels (0.97 and 0.95 balanced accuracy on validation).*

## 3. Analytical challenges

| challenge | evidence | why it matters here | how the plan handles it |
|:---|:---|:---|:---|
| Class imbalance (high) | 62× ratio; 13 PET test images | accuracy hides rare-class failure; PET CIs are wide | balanced accuracy and macro-F1 headline; per-class recall with CI and support; weighting compared with none |
| Caption shortcut (high) | 42% captions name the label; words alone 0.91 | a caption model would answer the wrong question | image-only inputs; captions only to interpret errors |
| Unknown batch (unknown) | no site/scanner column | optimism possible, sources of shift unknown | paper-disjoint test; stated as a limitation |
| Text-length covariate (medium) | R² 0.28 text, ≈0.10 image | irrelevant for an image-only model | noted only |

## 4. Analysis plan
Image-only classifier. A1: pretrained features vs raw pixels (criterion: paired CI excludes 0). A2: class weighting and neighbour vs linear model, chosen on validation (ties go to the simpler). A3: final test with criteria balanced accuracy ≥ 0.90, every class recall ≥ 0.80, calibration error < 0.05, and abstention thresholds from validation. A4–A5: error analysis and caption-word interpretation. No revision was needed: no planned trigger fired. No end-to-end training was done, so the 15-minute budget was not used.

## 5. Decision path

| # | Step | Decision | Why |
|:---|:------|:------------------|:-------------------------|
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

The turning point was the choice of model on validation: class weighting made no difference to balanced accuracy, and a neighbour-based classifier was slightly better than the linear one, so the simplest unweighted neighbour model was taken.

## 6. Results
### 6.1 How well can the image alone predict modality? (Q1)
The final image-only labeller (neighbour classifier, unweighted) obtains balanced accuracy 0.981 (CI 0.974–0.986), macro-F1 0.952 (0.939–0.963) and accuracy 0.972 (0.965–0.979; majority-class baseline 0.359). The raw-pixel baseline of the same model gives 0.701; the paired difference is +0.280 (CI 0.251–0.317), so the pretrained image features are clearly better. A linear classifier ties with the neighbour model on test (difference −0.004, CI −0.012 to +0.002), so the choice is not critical. On validation, balanced weighting gave no gain in balanced accuracy (difference +0.003, CI −0.002 to +0.007 for none vs balanced), and unweighted had the better macro-F1 (+0.028, CI 0.009–0.060). Criteria: balanced accuracy ≥ 0.90 **met**; beats pixels **met**.

### 6.2 Reliability per modality (Q2)

| modality | test images | recall (95% Wilson CI) | precision |
|:---|---:|:---|---:|
| CT | 717 | 0.989 (0.978–0.994) | 0.996 |
| MRI | 301 | 0.983 (0.962–0.993) | 0.977 |
| Ultrasound | 322 | 1.000 (0.988–1.000) | 0.997 |
| X-ray | 565 | 0.924 (0.899–0.943) | 0.996 |
| Angiography | 82 | 0.988 (0.934–0.998) | 0.648 |
| PET | 13 | 1.000 (0.772–1.000) | 1.000 |

Every class reaches recall ≥ 0.80 (criterion **met**). The rare class PET was found 13 of 13 times, but with so few test images the data are only consistent with a true recall between about 0.77 and 1.0: this is suggestive, not established. Angiography has high recall but low precision, because X-rays are wrongly labelled as angiography.

![Confusion matrix and per-class recall on test](../outputs/generated_report_2_rocov2/test_img_knn/confusion.png){width=85%}
*Left: row-normalised confusion matrix on test; the only visible off-diagonal cell is X-ray → angiography (0.07). Right: recall per class, all above 0.92.*

### 6.3 Main sources of error (Q3)
There were 57 test errors. 42 are X-rays labelled angiography; they have moderate confidence (mean 0.73, only 3 at ≥ 0.9). In 21 of those 42 the caption mentions stents, balloons, catheters, contrast or similar interventional terms, against 58 of 565 for all test X-rays; these are fluoroscopic intervention images that look like angiograms and sit on a blurry label boundary. The remaining errors are mostly CT ↔ MRI (e.g. reformatted or cardiac images), several of which have captions naming the other modality, which suggests reference-label doubt. Caption words characteristic of each class are plain modality terms (e.g. "fdg pet", "flair", "lao"), confirming the labels are mostly sensible.

### 6.4 Use in practice (Q4)
Probabilities are well calibrated (calibration error 0.008, criterion < 0.05 **met**). Abstention thresholds chosen on validation and applied unchanged to test:

| target coverage | confidence threshold | coverage achieved | accuracy on kept | sent to review |
|:---|---:|---:|---:|---:|
| 100% | 0 | 100% | 0.972 | 0 |
| 95% | 0.734 | 95.8% | 0.983 | 84 |
| 90% | 0.865 | 91.2% | 0.993 | 177 |
| 80% | 0.940 | 80.0% | 0.999 | 400 |

## 7. Recommendations

- **Use** the image-only labeller for CT, MRI and ultrasound labels (recall ≥ 0.98, precision ≥ 0.98).
- **Use with restrictions:** route images below confidence 0.865 to human review (about 9% of images, accuracy on the rest 0.993). Spot-check every image labelled angiography (precision 0.65); an X-ray labelled angiography is the typical mistake.
- **Cannot tell yet for PET:** 13 of 13 correct, but CI 0.77–1.0; collect at least 100 more PET images before relying on it.
- Next steps: add fluoroscopy/interventional X-ray examples or a "fluoroscopy" class; audit the reference labels of the confident CT/MRI errors.

## 8. Limitations

- PET evaluation rests on 13 test images (9 in validation).
- Labels are curated but not perfect; some "errors" may be label errors.
- No batch/site column; test papers differ from train, but shift beyond that is untested.
- Single random subset and seed; thresholds were chosen on 2,000 validation images.
- Frozen encoder only; no fine-tuning was attempted, since validation was already 0.985.

## Appendix A. Full decision log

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

## Appendix B. Full analysis plan

# Analysis plan — generated_report_2_rocov2
Objective (user's words): "We want to automatically label the imaging modality (CT, MRI, X-ray, ultrasound, angiography, PET) of radiology figures that will come WITHOUT captions. Build and evaluate such a labeller, tell me how reliable it is for each modality including the rare ones, what the main sources of error are, and how it should be used in practice."
Reading: Q1 how well can modality be predicted from the image alone; Q2 per-class reliability (incl. PET, n=13 test); Q3 main error sources; Q4 how to use it (abstention thresholds, calibration).
Use-time constraint: input = image only. Captions are NOT a model input (only for interpreting errors).
Label policy: `label` is a curated (radiologist-checked) reference; target only; fit on train, choose on val, report on test.

## Challenges and how they are handled

| # | challenge | evidence | consequence | handled by |
|:---|:---|:---|:---|:---|
| 1 | class imbalance (high) | 62x ratio; PET train 113, test 13 | accuracy misleading; PET CI wide | balanced acc/macro-F1 headline, per-class recall+CI+support, weighting balanced vs none (A2) |
| 2 | text shortcut (high) | words alone 0.91 bal.acc; 42% name label | text input would answer wrong question | image-only inputs; text used only in A5 |
| 3 | no batch/site column | batch unknown | test papers differ from train; optimism possible | report on paper-disjoint test; state limitation |
| 4 | text-length covariate (medium, text only) | R2 0.28 text, ~0.10 image | irrelevant to image-only | noted |

## Analyses
| step | question | analysis (tool) | inputs | method + settings | baseline | success criterion |
| A1 | Q1 | classify, val | image:biomedclip | logreg, balanced, select by balanced_accuracy | pixels32_pca50 same model (A1b); majority/chance | beats pixel baseline, paired CI excludes 0 |
| A2 | Q1/Q2 | classify, val | image:biomedclip | balanced vs none weights; also knn check | none-weight logreg | balanced wins only if paired CI excludes 0 on val, else tie -> simpler (none) |
| A3 | Q1-Q4 | classify, test final | chosen config | final model, --reference pixel baseline on test | pixels baseline | macro recall (balanced acc) >= 0.90 AND every class recall >= 0.80 (CI reported); ECE < 0.05; selective rule from val |
| A4 | Q3 | error analysis | errors.csv + obs captions | top_confusions, confusion.png, read confident errors | - | each major confusion named with a cause |
| A5 | Q3 | differential text by label (tool) | text, groups=label | words per class (interpretation only) | - | descriptive |

## Order and dependencies
A1 -> A2 -> A3 -> A4 -> A5. No train.py (budget unused: frozen encoder + linear head suffices).

## What would change the plan

- if PET recall on val < 0.5 with balanced weights, then try knn/mlp or a PET-focused variant (revision).
- if image features fail to beat pixels (CI incl. 0), then reconsider encoder.
- if val bal.acc < 0.90, then try mlp / more flexible head.

## Appendix C. Additional results
Validation comparisons (balanced accuracy): pixels, balanced logistic 0.629; pretrained, balanced logistic 0.973 (diff +0.345, CI 0.322–0.368); pretrained, unweighted logistic 0.977; pretrained neighbours 0.985 (vs unweighted logistic +0.009, CI 0.003–0.016). Neighbour classifiers ignore class weights, so weighted and unweighted are identical.

## Appendix D. Glossary

- **Balanced accuracy / macro recall:** mean of per-class recall; chance is 1/6.
- **Macro-F1:** mean of per-class F1; penalises low precision on small classes.
- **Recall / precision:** share of a class found / share of predictions of a class that are right.
- **kNN:** label by the most common label among the 15 most similar training images.
- **BiomedCLIP:** image encoder pretrained on biomedical figures.
- **Calibration error:** gap between stated confidence and actual accuracy.
- **Wilson CI:** confidence interval for a proportion, valid for small samples.

## Appendix E. Reproduce
Tool calls in the order the agent ran them (smoke tests and --help omitted):

```bash
python3 tools/inspect_data.py --data data/rocov2 --out outputs/generated_report_2_rocov2
python3 tools/preprocess.py --data data/rocov2 --out outputs/generated_report_2_rocov2 --modality image --spec biomedclip > outputs/generated_report_2_rocov2/pp_img.log
python3 tools/preprocess.py --data data/rocov2 --out outputs/generated_report_2_rocov2 --modality image --spec pixels32_pca50
python3 tools/preprocess.py --data data/rocov2 --out outputs/generated_report_2_rocov2 --modality text --spec biomedclip
python3 tools/diagnose.py --data data/rocov2 --out outputs/generated_report_2_rocov2 --features image:biomedclip,text:biomedclip
# (not reproducible verbatim — used a shell variable) /usr/bin/python3 tools/classify.py $D --out outputs/generated_report_2_rocov2/cls_pix_logreg_bal --inputs image:pixels32_pca50 --class-weight balanced
# (not reproducible verbatim — used a shell variable) /usr/bin/python3 tools/classify.py $D --out outputs/generated_report_2_rocov2/cls_img_logreg_bal --inputs image:biomedclip --class-weight balanced --reference outputs/generated_report_2_rocov2/cls_pix_logreg_bal
python3 tools/classify.py --data data/rocov2 --label label --model logreg --final-split val --out outputs/generated_report_2_rocov2/cls_pix_logreg_bal --inputs image:pixels32_pca50 --class-weight balanced
python3 tools/classify.py --data data/rocov2 --label label --model logreg --final-split val --out outputs/generated_report_2_rocov2/cls_img_logreg_bal --inputs image:biomedclip --class-weight balanced --reference outputs/generated_report_2_rocov2/cls_pix_logreg_bal
python3 tools/classify.py --data data/rocov2 --label label --model logreg --final-split val --out outputs/generated_report_2_rocov2/cls_img_logreg_none --inputs image:biomedclip --class-weight none --reference outputs/generated_report_2_rocov2/cls_img_logreg_bal
python3 tools/classify.py --data data/rocov2 --label label --model knn --final-split val --out outputs/generated_report_2_rocov2/cls_img_knn_bal --inputs image:biomedclip --class-weight balanced --reference outputs/generated_report_2_rocov2/cls_img_logreg_bal
python3 tools/classify.py --data data/rocov2 --label label --model knn --final-split val --out outputs/generated_report_2_rocov2/cls_img_knn_none --inputs image:biomedclip --class-weight none --reference outputs/generated_report_2_rocov2/cls_img_logreg_none
python3 tools/classify.py --data data/rocov2 --label label --model knn --final-split test --out outputs/generated_report_2_rocov2/test_pix_knn --inputs image:pixels32_pca50 --class-weight none
python3 tools/classify.py --data data/rocov2 --label label --model knn --final-split test --out outputs/generated_report_2_rocov2/test_img_knn --inputs image:biomedclip --class-weight none --reference outputs/generated_report_2_rocov2/test_pix_knn
python3 tools/classify.py --data data/rocov2 --label label --model logreg --final-split test --out outputs/generated_report_2_rocov2/test_img_logreg --inputs image:biomedclip --class-weight none --reference outputs/generated_report_2_rocov2/test_img_knn
python3 tools/differential.py --data data/rocov2 --out outputs/generated_report_2_rocov2/text_words_by_label --modality text --groups label
```
