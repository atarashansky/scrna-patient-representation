#!/usr/bin/env bash
# One sequential download queue (resumable; safe to re-run). Log: raw/queue.log
cd "$(dirname "$0")/.."; cx() { prep/fetch.sh "https://datasets.cellxgene.cziscience.com/$1.h5ad" "raw/cellxgene/$2.h5ad"; }
cx c55dc602-d168-4d15-acc1-5de4f2f5d551 perez_lupus; cx 481a2da9-2e61-424a-87e4-171e940006a4 ren_covid; cx d8c1db06-c05d-4412-ae76-1c500ac6a025 ifn_covid
cx 4cd166f1-ef51-4137-869d-0a3688bc2bc8 kidney_injury; cx 6d0b8b8a-2b22-4578-b8ee-8ca4ab893594 reichart_heart; cx 498b1730-9e9e-4901-87ad-2532d94ebe90 ra_progression
prep/fetch.sh "https://zenodo.org/records/14007626/files/TAURUS_raw_counts_annotated_final.h5ad?download=1" raw/taurus/taurus.h5ad
for g in GSE158724 GSE290722 GSE267097 GSE241934 GSE253173; do prep/geo_all.sh $g; done; prep/geo_all.sh GSE309086 'pb2|acute_all_rna\.h5ad'; prep/geo_all.sh GSE157344; prep/geo_all.sh GSE233844
cx 4554d5bf-9182-47af-8caf-6b2c93513829 yoshida_covid; cx 644d2ec8-d99c-4571-a94a-0f89cb33b251 lim_tall; cx c3d9262e-0dc5-4eca-bf20-56e6d96d0306 natri_ild
cx c477b5ea-3848-49f2-96a3-bbbcc95a3e14 yu_neuroblastoma; cx 36d1ebc5-9ad3-4b6d-b321-eb1ceaa550cf whitfield_sarcoma; cx 5b17f548-5f45-4dff-998b-1d4c413f09a5 whitfield_sarcoma_discovery
for g in GSE314906 GSE235863 GSE135779 GSE166181; do prep/geo_all.sh $g; done; prep/geo_all.sh GSE212217 'RAW|meta|Meta'
for g in GSE200996 GSE246613 GSE236581 GSE197268 GSE205506 GSE176021 GSE279452 GSE179994; do prep/geo_all.sh $g; done; echo ALLDONE
