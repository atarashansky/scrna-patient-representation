#!/usr/bin/env bash
# Embeds every cohort with both Geneformer versions, one GPU job at a time, then scores them.
cd "$(dirname "$0")/.."
for c in sade_feldman_2018 icb_bassez icb_alvarez_breckenridge icb_pozniak icb_yost cart_li_2023 covid_stephenson_2021 covid_combat_2022 nsclc_liu_2025; do
  for v in v1 v2; do
    [ -s runs/emb/${c}_geneformer_$v.npz ] || flock ${GPU_LOCK:-runs/.gpu.lock} taskset -c 16-19 python3 fm/geneformer_embed.py $c $v 2>&1 | grep -v "Warning\|UNEXPECTED\|^$\|Notes\|Key " | tail -4
  done
  taskset -c 16-19 python3 run.py $c geneformer_v1_mean geneformer_v1_ct geneformer_v2_mean geneformer_v2_ct 2>&1 | grep AUROC
done
echo ALLDONE
