#!/usr/bin/env bash
# Second download queue (resumable; safe to re-run): high-value cohorts from docs/cohorts2.md that the first queue did not cover. Log: raw/queue2.log
cd "$(dirname "$0")/.."; cx() { prep/fetch.sh "https://datasets.cellxgene.cziscience.com/$1.h5ad" "raw/cellxgene/$2.h5ad"; }
cx 777cf301-2f1a-4429-9bb9-19173ba586d2 li_lbcl_atlas          # Li 2025, LBCL atlas, 227 donors
cx 0e9b7016-e1ee-48c6-b771-c472a6d54af9 zatzman_osimertinib    # Zatzman 2026, 73 donors
for g in GSE243572 GSE266919 GSE247531 GSE252990; do prep/geo_all.sh $g; done   # Kim 2024 HCC; Zhang Y 2025 TNBC; Wu 2025 aplastic anaemia; Chin 2025 mesothelioma
cx 4a8b9568-965e-46b8-a427-baab6bf018e5 marteau_crc_atlas      # Marteau 2026 colorectal atlas (31 GB), treated subset has response labels
echo ALLDONE
