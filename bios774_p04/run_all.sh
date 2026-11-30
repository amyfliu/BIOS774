#!/usr/bin/env bash
# run_all.sh — the two agent runs behind reports/generated_report_1 and _2.
# Each is ONE call of run_agent.sh: a dataset + a plain-language objective.
set -euo pipefail
cd "$(dirname "$0")"

./run_agent.sh pbmc_multiome \
  "Find the cell populations in this blood sample using both gene expression and chromatin accessibility. Tell me what defines each population (marker genes), which populations are supported by both data types, and whether any of the structure is driven by technical factors such as sequencing depth or cell quality rather than biology." \
  generated_report_1 15

./run_agent.sh rocov2 \
  "We want to automatically label the imaging modality (CT, MRI, X-ray, ultrasound, angiography, PET) of radiology figures that will come WITHOUT captions. Build and evaluate such a labeller, tell me how reliable it is for each modality including the rare ones, what the main sources of error are, and how it should be used in practice." \
  generated_report_2 15
