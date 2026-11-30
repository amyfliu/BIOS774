Tool calls in the order the agent ran them (smoke tests and --help omitted):

```bash
python3 tools/inspect_data.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --modality rna --spec log1p_hvg2000_pca50
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --modality atac --spec tfidf_lsi50_drop1
python3 tools/diagnose.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --features rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/rna_clusters --inputs rna:log1p_hvg2000_pca50 --resolutions 0.3,0.8,1.5 --plot-resolution 0.8
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/atac_clusters --inputs atac:tfidf_lsi50_drop1 --resolutions 0.3,0.8,1.5 --plot-resolution 0.8
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/joint_clusters --inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1 --resolutions 0.3,0.8,1.5 --plot-resolution 0.8
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/conc_rna_atac --a outputs/generated_report_1_pbmc_multiome/rna_clusters/clusters.csv:res_0.8 --b outputs/generated_report_1_pbmc_multiome/atac_clusters/clusters.csv:res_0.8 --names "RNA clusters,ATAC clusters"
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/conc_joint_rna --a outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8 --b outputs/generated_report_1_pbmc_multiome/rna_clusters/clusters.csv:res_0.8 --names "Joint,RNA"
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/conc_joint_atac --a outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8 --b outputs/generated_report_1_pbmc_multiome/atac_clusters/clusters.csv:res_0.8 --names "Joint,ATAC"
python3 tools/differential.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/joint_markers_rna --modality rna --groups outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8
python3 tools/differential.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/joint_markers_atac --modality atac --groups outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --modality rna --spec log1p_hvg2000_pca50_drop1
```
