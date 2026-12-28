"""Pass 7, time-to-event table for the existing cohort lbcl_cheloni_2025 (read-only on data/): writes docs/survival/lbcl_cheloni_2025.csv.
Source: Supplementary Data 1 of Cheloni et al. 2025 (41467_2025_59904_MOESM4_ESM.xlsx, from the PMC open-access files of PMC12102275,
stored in raw/PMC12102275_cheloni_2025/), sheet "Table 1_Patient Characteristics", columns "Ongoing Response" and "Time of Relapse
(Months after CAR-T infusion within 1 year)". The times are visit-binned (1, 3 or 6 months; 1 = stable / progressive disease at the
1-month assessment). Long-term Responders have NO time in the table: they are written as censored at 12 months, the lower bound that
the paper's definition gives (ongoing response for more than 1 year). That 12 is a bound, not a measured follow-up time; a concordance
index is unaffected by it (every event lies before 12 months), any other survival statistic is not valid on this table.
Usage: python3 -I prep/survival_lbcl_cheloni_2025.py"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlsx_rows as X
xl, samples, out = 'raw/PMC12102275_cheloni_2025/41467_2025_59904_MOESM4_ESM.xlsx', 'data/lbcl_cheloni_2025/samples.csv', 'docs/survival/lbcl_cheloni_2025.csv'
rows = X.rows(xl, 0); h = [i for i, r in enumerate(rows) if r and r[0].strip() == 'Patient'][0]
hdr = [c.replace('\xa0', ' ').strip() for c in rows[h]]
assert hdr[3] == 'Ongoing Response' and hdr[4].startswith('Time of Relapse (Months after CAR-T infusion within 1 year)')
tab = {r[0].strip(): (r[3].replace('\xa0', ' ').strip(), r[4].strip()) for r in rows[h + 1:] if r and r[0].strip().startswith('P')}
det = {}
for r in csv.DictReader(open(samples)): det.setdefault(r['patient'], set()).add(r['detail'])
exp = {'NR': 'Non-responder', 'R': 'Relapsed', 'LtR': 'Long-term Responder'}
src = 'Supplementary Data 1 (41467_2025_59904_MOESM4_ESM.xlsx) of PMC12102275: Time of Relapse (months after CAR-T infusion; 1 = stable/progressive disease at 1 month) for events; Long-term Responders have no relapse time and are censored at 12 = lower bound from the paper definition (ongoing response > 1 year)'
out_rows = []
for p in sorted(det, key=lambda s: int(s[1:])):
    assert len(det[p]) == 1 and p in tab, p
    status, t = tab[p]; assert exp[next(iter(det[p]))] == status, (p, det[p], status)       # the table agrees with the cohort's own detail column
    if status == 'Long-term Responder': assert t == '-'; out_rows.append([p, '12', 'months', '0', src])
    else: assert float(t) > 0; out_rows.append([p, t, 'months', '1', src])
w = csv.writer(open(out, 'w', newline='')); w.writerow(['patient', 'time', 'time_unit', 'event', 'source']); w.writerows(out_rows)
print(len(out_rows), 'rows; events', sum(r[3] == '1' for r in out_rows))
