#!/usr/bin/env bash
# smoke_test.sh — check that every analysis tool runs on this machine, on both real datasets
# (about 3-6 minutes on a laptop; no agent, no training unless torch is installed).
#   ./smoke_test.sh            outputs go to outputs/_smoke/ (safe to delete)
set -uo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
FAIL=0
step() { local name="$1"; shift; local t0=$SECONDS
  if "$@" > /tmp/smoke_step.log 2>&1; then echo "PASS  $name ($((SECONDS - t0))s)";
  else echo "FAIL  $name"; tail -5 /tmp/smoke_step.log; FAIL=1; fi; }

D=data/pbmc_multiome; O=outputs/_smoke/pbmc_multiome; mkdir -p $O
step "inspect (multiome)"        $PY tools/inspect_data.py --data $D --out $O
step "preprocess rna"            $PY tools/preprocess.py --data $D --out $O --modality rna --spec log1p_hvg2000_pca50
step "preprocess atac"           $PY tools/preprocess.py --data $D --out $O --modality atac --spec tfidf_lsi50_drop1
step "diagnose"                  $PY tools/diagnose.py --data $D --out $O --features rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1
step "cluster rna"               $PY tools/cluster.py --data $D --out $O/rna_clusters --inputs rna:log1p_hvg2000_pca50 --resolutions 0.8
step "cluster atac"              $PY tools/cluster.py --data $D --out $O/atac_clusters --inputs atac:tfidf_lsi50_drop1 --resolutions 0.8
step "concordance"               $PY tools/concordance.py --data $D --out $O/conc --a $O/rna_clusters/clusters.csv:res_0.8 --b $O/atac_clusters/clusters.csv:res_0.8 --names "RNA,ATAC"
step "differential rna"          $PY tools/differential.py --data $D --out $O/markers --modality rna --groups $O/rna_clusters/clusters.csv:res_0.8
step "classify rna (val)"        $PY tools/classify.py --data $D --out $O/cls_rna --label label --inputs rna:log1p_hvg2000_pca50 --final-split val
step "classify rna+atac vs rna"  $PY tools/classify.py --data $D --out $O/cls_both --label label --inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1 --final-split val --reference $O/cls_rna
if $PY -c "import torch" 2>/dev/null; then
  step "train clip (smoke)"      $PY tools/train.py --data $D --out $O/clip --inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1 --method clip --smoke
else
  echo "SKIP  train.py (torch not installed)"
fi

D=data/rocov2; O=outputs/_smoke/rocov2; mkdir -p $O
step "inspect (rocov2)"          $PY tools/inspect_data.py --data $D --out $O
step "preprocess image (cached)" $PY tools/preprocess.py --data $D --out $O --modality image --spec biomedclip
step "preprocess text (cached)"  $PY tools/preprocess.py --data $D --out $O --modality text --spec biomedclip
step "diagnose"                  $PY tools/diagnose.py --data $D --out $O --features image:biomedclip,text:biomedclip
step "classify image (val)"      $PY tools/classify.py --data $D --out $O/cls_img --inputs image:biomedclip --final-split val
step "differential text"         $PY tools/differential.py --data $D --out $O/words --modality text --groups label
step "cluster image"             $PY tools/cluster.py --data $D --out $O/img_clusters --inputs image:biomedclip --resolutions 0.5

[ $FAIL -eq 0 ] && echo "ALL PASSED" || { echo "SOME STEPS FAILED"; exit 1; }
