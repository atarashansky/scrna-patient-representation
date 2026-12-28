#!/usr/bin/env bash
# prep/geo_all.sh GSE [grep -E pattern of file names to take; default all]   Fetches a series' supplementary files with persistent retries.
set -u; cd "$(dirname "$0")/.."; g=$1; pat=${2:-.}; base="https://ftp.ncbi.nlm.nih.gov/geo/series/${g:0:${#g}-3}nnn/$g/suppl/"
for i in $(seq 1 60); do l=$(curl -sS --fail --retry 5 --retry-all-errors "$base" 2>/dev/null | grep -o 'href="[^"?/][^"]*"' | cut -d'"' -f2 | grep -v '://' | grep -v '/$'); [ -n "$l" ] && break; sleep 60; done
for f in $(echo "$l" | grep -E "$pat"); do prep/fetch.sh "$base$f" "raw/$g/$f"; done
