"""Pass 7 check, read-only: the patients of data/nsclc_pbmc_zenodo_24585234 (Zenodo 24585234, no paper located in pass 4) against
Kim et al. 2023, J Immunother Cancer, doi:10.1136/jitc-2022-005509 (PMC9930609, open access), Supplementary Table 2, sheet "scRNA"
(jitc-2022-005509supp008.xlsx from the PMC open-access files, stored in raw/PMC9930609_kim_2023/): one row per patient and library
with Batch ID, Pooling ID, Patients, Clinical response, Samples. The same patient ids sit in the same pools in both sources, and the
response labels disagree. Prints the cross-tabulation; changes nothing.
Usage: python3 -I prep/check_nsclc_pbmc_labels.py"""
import sys, os, collections, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xlsx_rows import rows
r = rows('raw/PMC9930609_kim_2023/jitc-2022-005509supp008.xlsx', 0); assert r[2][:5] == ['Batch ID', 'Pooling ID', 'Patients', 'Clinical response', 'Samples'], r[2][:5]
T, batch, pool = [], '', ''
for x in r[3:]:
    if len(x) < 5 or not x[2].strip(): continue
    batch, pool = (x[0] or batch), (x[1] or pool)                             # merged cells: the value is on the first row of the pool
    if x[4].endswith('_Pre'): T.append(dict(patient=x[2].replace('-', '_'), paper_response=x[3].replace(' ', ''), paper_batch=batch, paper_pool=pool))
T = pd.DataFrame(T); assert T.patient.is_unique; S = pd.read_csv('data/nsclc_pbmc_zenodo_24585234/samples.csv')
M = S.merge(T, on='patient'); print('patients: cohort', len(S), '| paper table (pre-treatment rows)', len(T), '| in both', len(M))
print('pools: paper', M.paper_pool.nunique(), '| cohort', M.pool.nunique(), '| pairs (paper pool, cohort pool)', len(M[['paper_pool', 'pool']].drop_duplicates()), '(equal numbers = the patients are pooled the same way in both)')
print('\npaper Clinical response (rows) x cohort detail (columns)\n', pd.crosstab(M.paper_response, M.detail).to_string())
print('\npaper batch x cohort label\n', pd.crosstab(M.paper_batch, M.label).to_string())
