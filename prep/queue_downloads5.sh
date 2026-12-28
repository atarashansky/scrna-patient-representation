#!/usr/bin/env bash
# Fourth search pass (docs/cohorts4.md): cohorts with a confirmed per-patient label, small ones first.
cd "$(dirname "$0")/.."
f() { bash prep/fetch.sh "$1" "$2"; }
Z=https://zenodo.org/records/14851902/files
for n in INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv Supplementary_Table_1.xlsx; do f "$Z/$n?download=1" raw/zenodo_14851902/$n; done
bash prep/geo_all.sh GSE178404; bash prep/geo_all.sh GSE131907; bash prep/geo_all.sh GSE279904; bash prep/geo_all.sh GSE165080; bash prep/geo_all.sh GSE277937
for n in INFLAMMATION_ATLAS_validation_afterQC.h5ad INFLAMMATION_ATLAS_external_afterQC.h5ad INFLAMMATION_ATLAS_main_afterQC.h5ad; do f "$Z/$n?download=1" raw/zenodo_14851902/$n; done
f "https://datasets.cellxgene.cziscience.com/7bfa165b-b3af-4f84-9a89-ca22d3e093f3.h5ad" raw/cellxgene/ad_resilience.h5ad
f "https://datasets.cellxgene.cziscience.com/952b77ff-4717-425e-b1e2-7257f49ad07c.h5ad" raw/cellxgene/ad_microglia.h5ad
echo ALLDONE
