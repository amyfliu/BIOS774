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
