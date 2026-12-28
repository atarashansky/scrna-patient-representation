#!/usr/bin/env bash
# Third search pass (docs/cohorts3.md): the cohorts with a confirmed response label first.
cd "$(dirname "$0")/.."
f() { bash prep/fetch.sh "$1" "$2"; }
f "https://datasets.cellxgene.cziscience.com/e94bd3cc-6271-424a-baac-12f8eb320a0e.h5ad" raw/cellxgene/yan_tnbc_chemo.h5ad
f "https://zenodo.org/records/24585234/files/NSCLC_PBMC_patient_metadata.xlsx?download=1" raw/zenodo_24585234/NSCLC_PBMC_patient_metadata.xlsx
f "https://zenodo.org/records/24585234/files/NSCLC_PBMC_GEX.h5ad.gz?download=1" raw/zenodo_24585234/NSCLC_PBMC_GEX.h5ad.gz
f "https://zenodo.org/records/23947326/files/ScRNAseq_DATA.zip?download=1" raw/zenodo_23947326/ScRNAseq_DATA.zip
for n in RNA-counts.mtx barcodes.tsv features.tsv cell-metadata.tsv; do f "https://zenodo.org/records/7924238/files/Kwok-et-al_2023_BD-Rhapsody_whole-blood_$n?download=1" raw/zenodo_7924238/Kwok-et-al_2023_BD-Rhapsody_whole-blood_$n; done
echo ALLDONE
