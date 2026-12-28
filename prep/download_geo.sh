#!/usr/bin/env bash
# Processed supplementary files from NCBI GEO, one folder per series under raw/. Usage: prep/download_geo.sh GSE file [file ...]
set -u; cd "$(dirname "$0")/.."; g=$1; shift; mkdir -p raw/$g
for f in "$@"; do
  [ -s raw/$g/$f ] && { echo "have $g/$f"; continue; }
  curl -sS --fail --retry 8 --retry-all-errors --retry-delay 5 -C - -o raw/$g/$f.part "https://ftp.ncbi.nlm.nih.gov/geo/series/${g:0:${#g}-3}nnn/$g/suppl/$f" && mv raw/$g/$f.part raw/$g/$f && echo "ok $g/$f $(du -h raw/$g/$f | cut -f1)" || echo "FAILED $g/$f"
done
