#!/usr/bin/env bash
# Fifth search pass (docs/cohorts5.md), batch 1: candidates listed in cohorts2-4 that were never fetched (the first queue was terminated),
# small ones first. One file at a time, rate-limited, each series in its own folder under raw/. Log: raw/queue6.log
cd "$(dirname "$0")/.."
f() { # f <url> <output path>   resumable, 40 MB/s cap, stops if less than 150 GB is free
  local url=$1 out=$2; mkdir -p "$(dirname "$out")"; [ -s "$out" ] && { echo "have $out"; return 0; }
  [ "$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)" -lt 150 ] && { echo "LOW DISK, skipped $out"; return 1; }
  for i in $(seq 1 120); do
    curl -sS --fail -L --retry 5 --retry-all-errors --retry-delay 5 --limit-rate 40M -C - -o "$out.part" "$url" 2>/dev/null && { mv "$out.part" "$out"; echo "ok $out $(du -h "$out" | cut -f1)"; return 0; }
    sleep 60
  done; echo "FAILED $out"; return 1; }
geo() { local g=$1; shift; for n in "$@"; do f "https://ftp.ncbi.nlm.nih.gov/geo/series/${g:0:${#g}-3}nnn/$g/suppl/$n" "raw/$g/$n"; done; }
cx() { f "https://datasets.cellxgene.cziscience.com/$1.h5ad" "raw/$2/$2.h5ad"; }
geo GSE166181 GSE166181_Metadata.tsv.gz GSE166181_Raw_UMI_CountMatrix_unnormalized_.tsv.gz      # De Biasi 2021 melanoma CD8, 20 patients
geo GSE314906 GSE314906_whole_obs.csv.gz                                                         # Zhao 2026 ESCC: labels only, to decide on the 25 GB h5ad
for n in barcodes.tsv features.tsv cell-metadata.tsv; do f "https://zenodo.org/records/7924238/files/Kwok-et-al_2023_BD-Rhapsody_whole-blood_$n?download=1" raw/zenodo_7924238/Kwok-et-al_2023_BD-Rhapsody_whole-blood_$n; done
geo GSE233844 filelist.txt GSE233844_RAW.tar                                                     # Unterman 2024 IPF progression
geo GSE229706 filelist.txt GSE229706_RAW.tar                                                     # Dolgalev 2023 LUAD recurrence
geo GSE180578 GSE180578_cillo_covid19_study_aggregrated_annotated_data.h5ad.gz                   # Cillo 2021 critical COVID
cx 36d1ebc5-9ad3-4b6d-b321-eb1ceaa550cf cellxgene_whitfield_sarcoma_ext                          # Whitfield 2026 sarcoma, extension cohort
cx 5b17f548-5f45-4dff-998b-1d4c413f09a5 cellxgene_whitfield_sarcoma_disc                         # discovery cohort
cx c477b5ea-3848-49f2-96a3-bbbcc95a3e14 cellxgene_yu_neuroblastoma                               # Yu 2025 neuroblastoma
cx 644d2ec8-d99c-4571-a94a-0f89cb33b251 cellxgene_lim_tall                                       # Lim 2025 T-ALL extension cohort
echo ALLDONE
