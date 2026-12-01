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
