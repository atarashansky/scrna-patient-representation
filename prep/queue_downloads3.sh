#!/usr/bin/env bash
# Series skipped on 2026-12-25 while prep/geo_all.sh had a syntax error. Log: raw/queue3.log
cd "$(dirname "$0")/.."
for g in GSE158724 GSE290722 GSE267097 GSE241934 GSE253173; do prep/geo_all.sh $g; done; prep/geo_all.sh GSE309086 'pb2|acute_all_rna\.h5ad'; prep/geo_all.sh GSE157344; prep/geo_all.sh GSE233844; echo ALLDONE
