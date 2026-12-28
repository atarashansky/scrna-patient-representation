#!/usr/bin/env bash
cd "$(dirname "$0")/.."
for c in sade_feldman_2018 icb_bassez icb_alvarez_breckenridge icb_pozniak icb_yost cart_li_2023 covid_stephenson_2021 covid_combat_2022 nsclc_liu_2025; do
  for v in v2cancer v2big; do
    [ -s runs/emb/${c}_geneformer_$v.npz ] || flock ${GPU_LOCK:-runs/.gpu.lock} taskset -c 16-19 python3 fm/geneformer_embed.py $c $v 2>&1 | grep "saved\|Error\|error" | tail -2
  done
  taskset -c 16-19 python3 run.py $c geneformer_v2cancer_mean geneformer_v2cancer_ct geneformer_v2big_mean geneformer_v2big_ct 2>&1 | grep "AUROC\|Error"
done
echo ALLDONE
