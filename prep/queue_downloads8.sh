#!/usr/bin/env bash
# prep/queue_downloads8.sh <command> [args]   Downloads of the seventh pass (docs/cohorts7.md). Log: raw/queue8.log. One file at a time per call, CPUs 24-27;
# several calls were run side by side on different mirrors (NCBI_IP=130.14.250.12 / .13 / .10 / .7), because one connection gave 0.1-0.4 MB/s.
#   geo <GSE> <file> [file ...]     series supplementary files into raw/<GSE>/
#   url <url> <output path>         any other open file
#   gsm <list file> <directory>     lines "<GSM> <file name>": sample supplementary files into raw/<directory>/
# NCBI addresses are pinned (--resolve) because the local resolver drops NCBI names at times; no other request header is changed.
set -u; cd "$(dirname "$0")/.."
get() { url=$1; out=$2; mkdir -p "$(dirname "$out")"; [ -s "$out" ] && { echo "have $out"; return 0; }
  for i in $(seq 1 240); do
    taskset -c 24-27 curl -g -sS --fail -L --retry 5 --retry-all-errors --retry-delay 5 -C - --resolve ftp.ncbi.nlm.nih.gov:443:${NCBI_IP:-130.14.250.12} --resolve www.ncbi.nlm.nih.gov:443:34.107.134.59 -o "$out.part" "$url" 2>/dev/null && { mv "$out.part" "$out"; echo "ok $out $(du -h "$out" | cut -f1)"; return 0; }
    sleep 30
  done; echo "FAILED $out"; return 1; }
geo() { g=$1; shift; for f in "$@"; do get "https://ftp.ncbi.nlm.nih.gov/geo/series/${g:0:${#g}-3}nnn/$g/suppl/$f" "raw/$g/$f"; done; }
url() { get "$1" "$2"; }
gsm() { while read -r a f; do get "https://ftp.ncbi.nlm.nih.gov/geo/samples/${a:0:${#a}-3}nnn/$a/suppl/$f" "raw/$2/$f"; done < "$1"; }
"$@" >> raw/queue8.log 2>&1
# Fetched in the seventh pass (docs/cohorts7.md):
#   geo GSE315928 GSE315928_<patient>_B.h5ad  for the 33 patients of the paper's Table S2      gastric_wright_2026 (2.8 GB)
#   gsm raw/GSE271896/list_hl.txt GSE271896     44 "Flu Year 1 Day 0" files (high / low B/Phuket responders)   fluvax_gong_2025
#   gsm raw/GSE271896/list_rest.txt GSE271896   the other 48 day-0 files (needed only for --strain)
#   geo GSE317902 GSE317902_RAW.tar GSE317902_cell_metadata.csv.gz                              fhp_leach_2025; then tar -xf into raw/GSE317902/ext/
#   The list files were written from the GEO sample records (raw/GSE271896/geo_records.txt: acc.cgi?acc=GSE271896&targ=gsm&form=text&view=brief).
#   A few files were finished by a direct curl of the same URL into a side directory and moved in (marked in raw/queue8.log).
# Paper tables, from the PMC open-access bucket https://pmc-oa-opendata.s3.amazonaws.com/<PMCID>.1/<file> (plain curl, no login):
#   PMC13400181 mmc2.xlsx mmc3.xlsx                    -> raw/GSE315928/paper/
#   PMC12711581 41586_2025_9686_MOESM8_ESM.xlsx        -> raw/GSE271896/paper/
#   PMC12102275 41467_2025_59904_MOESM4_ESM.xlsx       -> raw/PMC12102275_cheloni_2025/
#   PMC9930609  jitc-2022-005509supp008.xlsx           -> raw/PMC9930609_kim_2023/
# Fetched to examine, then rejected: Zenodo 16786994 scrnaseq.zip -> raw/zenodo_16786994/ (8 patients).
