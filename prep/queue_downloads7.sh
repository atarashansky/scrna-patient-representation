#!/usr/bin/env bash
# Sixth search pass (docs/cohorts6.md). Same fetch rules as queue_downloads6.sh (resumable, 40 MB/s cap, each source in its own folder
# under raw/), but called with the file to fetch, so the list of what was fetched is the block of commands at the bottom:
#   bash prep/queue_downloads7.sh geo <GSE> <file> [<file> ...]      GEO series supplementary files -> raw/<GSE>/
#   bash prep/queue_downloads7.sh url <url> <output path>
# Log: raw/queue7.log (append). At most two of these run at a time.
cd "$(dirname "$0")/.."
f() { local url=$1 out=$2; mkdir -p "$(dirname "$out")"; [ -s "$out" ] && { echo "have $out"; return 0; }
  [ "$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)" -lt 150 ] && { echo "LOW DISK, skipped $out"; return 1; }
  for i in $(seq 1 120); do
    curl -sS --fail -L --retry 5 --retry-all-errors --retry-delay 5 --limit-rate 40M -C - -o "$out.part" "$url" 2>/dev/null && { mv "$out.part" "$out"; echo "ok $out $(du -h "$out" | cut -f1)"; return 0; }
    sleep 60
  done; echo "FAILED $out"; return 1; }
geo() { local g=$1; shift; for n in "$@"; do f "https://www.ncbi.nlm.nih.gov/geo/download/?acc=$g&format=file&file=$n" "raw/$g/$n"; done; }   # this endpoint was 10 MB/s when ftp.ncbi over https gave 0.3 MB/s
url() { f "$1" "$2"; }
gsm() { for g in "$@"; do f "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=$g&targ=gsm&form=text&view=brief" "raw/GSE305971_geo/$g.gsm.txt"; done; }   # GEO sample records of a series, as text
"$@" >> raw/queue7.log 2>&1
# Fetched in this pass (2026-12-27). Converted cohorts:
#   geo GSE305971 GSE305971_cells_annotation_for_geo_ver_20250306.xlsx      (fetched with prep/fetch.sh before this script existed)
#   geo GSE305971 GSE305971_RAW.tar                                         mm_zada_2026
#   gsm GSE305967 GSE305968 GSE305969 GSE305970                             (first fetched with plain curl from the same URL, before gsm() existed)
#   geo GSE232988 GSE232988_Integrated_processed_data.h5ad.gz               mm_bergiers_2025; then
#       mkdir raw/GSE232988_h5ad; python3 -I prep/gunzip_to.py raw/GSE232988/GSE232988_Integrated_processed_data.h5ad.gz raw/GSE232988_h5ad/integrated.h5ad
#   geo GSE266546 GSE266546_Annotation_TI_Endoscopy.txt.gz GSE266546_Annotation_AC_Endoscopy.txt.gz GSE266546_Annotation_TI_Surgical.txt.gz GSE266546_Annotation_AC_Surgical.txt.gz
#   geo GSE266546 GSE266546_Raw_counts_TI_Endoscopy.txt.gz                  cd_li_2024
#   geo GSE314906 GSE314906_whole.h5ad                                      escc_zhao_2026 (25 GB)
# Fetched to examine, then rejected (docs/cohorts6.md):
#   geo GSE229733 GSE229733_barcodes.tsv.gz GSE229733_features.tsv.gz
#   geo GSE235090 GSE235090_MO_MCC_073.tar.gz
#   url https://datasets.cellxgene.cziscience.com/36d1ebc5-9ad3-4b6d-b321-eb1ceaa550cf.h5ad raw/cellxgene_whitfield_sarcoma_ext/whitfield_sarcoma_ext.h5ad
#   url https://datasets.cellxgene.cziscience.com/5b17f548-5f45-4dff-998b-1d4c413f09a5.h5ad raw/cellxgene_whitfield_sarcoma_disc/whitfield_sarcoma_disc.h5ad
