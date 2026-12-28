"""Mean AUROC per cohort and method, and the average rank over cohorts (1 = best). python summarize.py [method ...]
cart_deng_2020 is left out: all of its patients are part of cart_li_2023."""
import sys, pandas as pd
d = pd.read_csv('results/auc.csv'); d = d[d.cohort != 'cart_deng_2020']; m = d.groupby(['cohort', 'method']).auc.mean().unstack()
if len(sys.argv) > 1: m = m[sys.argv[1:]]
m = m.dropna(); r = m.rank(axis=1, ascending=False); out = m.T.round(3); out['mean_auc'] = m.mean().round(3); out['avg_rank'] = r.mean().round(2)
print(out.sort_values('avg_rank').to_string()); print('cohorts:', len(m))
