"""python summarize2.py [reference=ours_v1+f]   Tables from results/v2.csv (shared splits): AUROC per cohort and method, average
ranks, and the paired comparison of the reference against every other method (difference per repeat on identical folds, and a
95% bootstrap interval over patients). Writes results/v2_table.csv and results/v2_paired.csv."""
import sys, os, numpy as np, pandas as pd
from spr import protocol as PR
ref = sys.argv[1] if len(sys.argv) > 1 else 'ours_v1+f'; d = pd.read_csv('results/v2.csv'); m = d.groupby(['method', 'cohort']).auc.mean().unstack(1)
OUT = ['nsclc_liu_2025', 'icb_bassez', 'sade_feldman_2018', 'cart_li_2023', 'icb_yost', 'icb_pozniak', 'icb_alvarez_breckenridge', 'tb_nathan_2021', 'covid_stephenson_2021', 'covid_combat_2022']; SAT = ['lupus_perez_2022', 'ipf_adams_2020']
m = m[[c for c in OUT + SAT if c in m]]; m.round(4).to_csv('results/v2_table.csv'); rows = []
for c in m.columns:
    D = np.load(f'runs/blocks/{c}.npz'); y, g = D['y'], D['groups']
    if ref not in m.index or np.isnan(m.loc[ref, c]): continue
    for b in m.index[m[c].notna()]:
        if b != ref: rows.append(PR.paired(c, ref, b, y, g, n_boot=1000))
p = pd.DataFrame(rows); p.to_csv('results/v2_paired.csv', index=False)
if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300); big = [c for c in ['nsclc_liu_2025', 'tb_nathan_2021', 'icb_bassez', 'covid_stephenson_2021', 'covid_combat_2022'] if c in m]
    for nm, cols in (('outcome cohorts with >= 77 patients', big), ('all outcome cohorts', [c for c in OUT if c in m])):
        f = m[cols].dropna()
        if len(f) < 2 or not cols: continue
        r = f.rank(ascending=False).mean(1).sort_values(); t = pd.DataFrame({'rank': r, 'mean': f.mean(1)[r.index]})
        if len(p):
            q = p[p.cohort.isin(cols)]; w = q.assign(win=q.lo > 0, loss=q.hi < 0).groupby('b')[['win', 'loss']].sum(); t[f'{ref} sig. better'] = w.win.reindex(t.index); t[f'sig. worse'] = w.loss.reindex(t.index)
        print(f'\n{nm}: {len(cols)} cohorts, {len(f)} methods complete on all'); print(t.round(3).head(45).to_string())
