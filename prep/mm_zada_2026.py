"""Zada et al. 2026 (Nat Genet, doi:10.1038/s41588-026-02725-5; GEO GSE305971, four subseries): MARS-seq of bone-marrow plasma-cell and
CD45 sorts from a myeloma atlas. Task built here: newly diagnosed, untreated myeloma (Disease = NDMM, label 1) against the precursor
conditions MGUS and SMM (label 0). Both groups are untreated, so this is a disease-stage label, not an outcome.

Files (all open, GEO): GSE305971_RAW.tar (one genes x 384 wells UMI table per plate), GSE305971_cells_annotation_for_geo_ver_20250306.xlsx
(one row per QC-passed cell: well id, plate, sequencing batch, patient code, biopsy number, author cell population, disease, tissue,
protocol), and the GEO sample records of the four subseries (raw/GSE305971_geo/*.gsm.txt: sorting gate, batch, sequencer per plate).

Rules, all fixed without the label: a sample whose annotation rows carry two different Disease values is excluded (one case, bel03);
first biopsy of a patient only (Biopsy.Sequence = 1); bone marrow only; only plates of the plasma-cell
sorting gate (gate = PC), because patients differ in whether CD45-gate plates were made at all and mixing the two gates would make cell
composition a function of the sorting design; samples under 50 cells dropped; 2,000 cells per sample (seed 0); duplicate symbols summed.
A plate id (AB...) can occur twice in the tar (two libraries), so wells are matched by their well id, which is unique, and the GEO
record of a plate (gate, sequencer) is looked up by plate id AND sequencing batch.
Usage: python3 -I prep/run_isolated.py prep/mm_zada_2026.py [--dry] [--root DIR]     (writes DIR/mm_zada_2026, default DIR = data)"""
import sys, os, re, gzip, tarfile, zipfile, numpy as np, pandas as pd, scipy.sparse as sp, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
DRY = '--dry' in sys.argv; ROOT = sys.argv[sys.argv.index('--root') + 1] if '--root' in sys.argv else 'data'
NAME, CAP, MIN, R = 'mm_zada_2026', 2000, 50, 'raw/GSE305971/'; POS, NEG = ['NDMM'], ['MGUS', 'SMM']

def xlsx(path):                                                                    # first sheet -> DataFrame, streamed (the sheet is 194 MB of XML)
    M = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'; z = zipfile.ZipFile(path); ss, rows = [], []
    for _, el in ET.iterparse(z.open('xl/sharedStrings.xml')):
        if el.tag == M + 'si': ss.append(''.join(x.text or '' for x in el.iter(M + 't'))); el.clear()
    for _, row in ET.iterparse(z.open('xl/worksheets/sheet1.xml')):
        if row.tag != M + 'row': continue
        cur = {}
        for c in row.findall(M + 'c'):
            col = 0
            for ch in re.match(r'[A-Z]+', c.get('r')).group(0): col = col * 26 + ord(ch) - 64
            v = c.find(M + 'v'); cur[col - 1] = ss[int(v.text)] if c.get('t') == 's' and v is not None else ''.join(x.text or '' for x in c.iter(M + 't')) if c.get('t') == 'inlineStr' else (v.text if v is not None else '')
        rows.append([cur.get(i, '') for i in range(9)]); row.clear()
    return pd.DataFrame(rows[1:], columns=rows[0])

A = xlsx(R + 'GSE305971_cells_annotation_for_geo_ver_20250306.xlsx'); assert list(A.columns) == ['index', 'Amp.Batch.ID', 'Seq.Batch.ID', 'Hospital.Code', 'Biopsy.Sequence', 'Populations', 'Disease', 'Tissue', 'Method'] and A['index'].is_unique
print('annotated cells', len(A), 'patients', A['Hospital.Code'].nunique(), 'plates', A['Amp.Batch.ID'].nunique())
G = []                                                                             # GEO sample records: one per plate library
for g in ('GSE305967', 'GSE305968', 'GSE305969', 'GSE305970'):
    for b in open(f'raw/GSE305971_geo/{g}.gsm.txt').read().split('^SAMPLE = ')[1:]:
        ch = dict((k.strip(), v.strip()) for k, v in re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', b))
        G.append(dict(gsm=b.split('\n')[0].strip(), plate=re.search(r'!Sample_title = (.*)', b).group(1).strip(), gate=ch['gate'], geo_batch=ch['batch'], sequencer=re.search(r'!Sample_instrument_model = (.*)', b).group(1).strip()))
G = pd.DataFrame(G); assert G.gsm.is_unique; print('GEO plate libraries', len(G), 'gate', G.gate.value_counts().to_dict())
t = tarfile.open(R + 'GSE305971_RAW.tar'); mem = [m for m in t.getmembers() if m.name.endswith('.txt.gz')]; W = {}             # well id -> tar member
for m in mem:
    assert m.isfile() and '/' not in m.name; gsm, ab = m.name[:-7].split('_', 1)
    for w in gzip.open(t.extractfile(m), 'rt').readline().rstrip('\n').split('\t'):
        assert w not in W, f'well {w} is in two plates'; W[w] = (m.name, gsm, ab)
A = A[A['index'].isin(W)].copy(); a = np.array([W[w] for w in A['index']]); A['member'], A['gsm'] = a[:, 0], a[:, 1]; assert (a[:, 2] == A['Amp.Batch.ID']).all()
# 68 plate ids occur twice (two libraries, different protocol and batch). For those, the GEO record reached through the GSM in the
# file name carries the batch of the OTHER library, so the record is taken by (plate id, sequencing batch) from the annotation instead.
byname = A.gsm.map(G.set_index('gsm').geo_batch); print('annotated cells found in the tar', len(A), '; batch of the GEO record named in the file name equals the annotation batch for', round(float((byname == A['Seq.Batch.ID']).mean()), 4))
Gk = G.set_index(['plate', 'geo_batch']); assert Gk.index.is_unique; key = pd.MultiIndex.from_arrays([A['Amp.Batch.ID'], A['Seq.Batch.ID']])
for k in ('gate', 'sequencer'): A[k] = Gk[k].reindex(key).fillna('no GEO record').to_numpy()
print('cells with a GEO record for their (plate, batch):', int((A.gate != 'no GEO record').sum()), 'without:', int((A.gate == 'no GEO record').sum()), '(these are never used: the gate is unknown)')
A['sample'] = A['Hospital.Code'] + '_b' + A['Biopsy.Sequence'].astype(str); nd = A.groupby('sample').Disease.nunique(); bad = sorted(nd.index[nd > 1])
print('samples whose annotation gives more than one Disease, excluded:', {s_: A[A['sample'] == s_].Disease.value_counts().to_dict() for s_ in bad}); A = A[~A['sample'].isin(bad)]
P0 = A[(A['Biopsy.Sequence'].astype(str) == '1') & (A.Tissue == 'BM')]; print('first bone-marrow biopsies by Disease (patients):', P0.groupby('Hospital.Code').Disease.first().value_counts().to_dict())
F = P0[P0.Disease.isin(POS + NEG)]; allg = F.groupby('sample').gate.agg(lambda x: '+'.join(sorted(set(x)))); allc = F.groupby('sample').size()
F = F[F.gate == 'PC']; j = lambda x: '+'.join(sorted(set(x)))
S = F.groupby('sample').agg(patient=('Hospital.Code', 'first'), detail=('Disease', 'first'), protocol=('Method', j), sequencer=('sequencer', j), seq_batch=('Seq.Batch.ID', j), plates=('member', 'nunique'), cells_total=('index', 'size')).reset_index()
S['label'] = S.detail.isin(POS).astype(int); S['site'] = [re.sub(r'[-_ ]?\d.*$', '', p) for p in S.patient]; S['gates_made'] = S['sample'].map(allg).to_numpy(); S['cells_all_gates'] = S['sample'].map(allc).to_numpy()
print('patients with PC-gate cells', len(S), '; under', MIN, 'cells, dropped:', S[S.cells_total < MIN][['sample', 'detail', 'cells_total']].to_dict('records')); S = S[S.cells_total >= MIN].sort_values('sample').reset_index(drop=True)
print(S.to_string()); print('class counts', S.label.value_counts().to_dict())
for k in ('site', 'protocol', 'sequencer', 'gates_made'): print(f'\n{k} x label\n', pd.crosstab(S[k], S.label).to_string())
if DRY: sys.exit()
F = F[F['sample'].isin(S['sample'])].reset_index(drop=True); r = np.random.default_rng(0); keep = np.zeros(len(F), bool)
for s, ix in sorted(F.groupby('sample').indices.items()): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
K = F[keep]; Xs, order, genes = [], [], None
for name, ws in sorted(K.groupby('member')['index'].agg(list).items()):
    f = gzip.open(t.extractfile(name), 'rt'); h = f.readline().rstrip('\n').split('\t'); pos = {w: i for i, w in enumerate(h)}; ci = np.array([pos[w] for w in ws]); g, rw, cl, vl = [], [], [], []
    for i, line in enumerate(f):
        nm, b = line.rstrip('\n').split('\t', 1); v = np.array(b.split('\t'), dtype=np.float32); assert len(v) == len(h); v = v[ci]; nz = np.flatnonzero(v)
        g.append(nm); rw.append(np.full(len(nz), i, np.int32)); cl.append(nz.astype(np.int32)); vl.append(v[nz])
    if genes is None: genes = g
    assert g == genes, 'plates have different gene lists'; Xs.append(sp.csr_matrix((np.concatenate(vl), (np.concatenate(cl), np.concatenate(rw))), shape=(len(ws), len(g)))); order += ws
    if len(Xs) % 50 == 0: print('plates read', len(Xs), flush=True)
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0, 'not raw integer counts'
K = K.set_index('index').loc[order]; o = np.argsort(K['sample'].to_numpy(), kind='stable'); X, K = X[o], K.iloc[o]
u, inv = np.unique(genes, return_inverse=True); ndup = len(genes) - len(u)
if ndup: X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
S['cells'] = S['sample'].map(K['sample'].value_counts()).to_numpy()
meta = dict(citation='Zada et al., Nat Genet (2026), doi:10.1038/s41588-026-02725-5, PMID 42680839 (citation from the Europe PMC record; the article is not open access and was NOT read: everything below comes from the GEO record and the deposited files)',
    source='GEO GSE305971 (subseries GSE305967, GSE305968, GSE305969, GSE305970): GSE305971_RAW.tar, GSE305971_cells_annotation_for_geo_ver_20250306.xlsx, and the GEO sample records of the subseries (gate, batch, sequencer per plate)',
    label=f'annotation column Disease of the first bone-marrow biopsy: {POS} = 1 (newly diagnosed myeloma), {NEG} = 0 (precursor conditions); patients with any other value (non_naive_NDMM, RRMM, AL, Healthy, MM_Unknown) dropped. A disease-stage label among untreated patients, not an outcome; the binary cut is ours',
    timing='not a treatment cohort. Sampling is at diagnosis / before treatment as far as the deposit says: the GEO series text describes NDMM as "newly diagnosed multiple myeloma (treatment-naive)" and the annotation has a separate class non_naive_NDMM, which is not used; MGUS and SMM are untreated precursor stages',
    treatment='none before sampling (see timing)', tissue='bone marrow aspirate, cells sorted on the plasma-cell gate (GEO sample field gate = PC); CD45-gate plates not used',
    assay='MARS-seq and MARS-seq v2, plate-based, 384 wells per plate (samples.csv column protocol); sequencers NextSeq 500, NovaSeq 6000, NovaSeq X (column sequencer)',
    note=f'Cells are the QC-passed cells of the authors\' annotation table, restricted to plates of the PC sorting gate (a rule fixed without the label: patients differ in whether CD45-gate plates exist, column gates_made). One sample per patient = first biopsy (Biopsy.Sequence 1). Patient bel03 is excluded because its first-biopsy rows carry two Disease values (NDMM and RRMM). 68 plate ids occur twice in the deposit; for them the GEO record named in the file name carries the batch of the other library, so gate and sequencer are taken from the GEO record with the same plate id and the sequencing batch given in the annotation. celltype = the authors\' Populations; their class "Malignant" is itself a call made from expression, so a method that uses author cell types is handed part of the answer. site = letters of the patient code (our parsing; the deposit does not define the codes). No sex or age is released. Gene names as deposited (57,874 rows incl. non-coding); {ndup} duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped.',
    converter='prep/mm_zada_2026.py')
c = Cohort(NAME, X, genes, pd.DataFrame({'sample': K['sample'].to_numpy(), 'celltype': K.Populations.to_numpy()}),
           S[['sample', 'patient', 'label', 'detail', 'site', 'protocol', 'sequencer', 'seq_batch', 'gates_made', 'plates', 'cells_all_gates', 'cells_total', 'cells']], meta)
save(c, ROOT); print('saved', ROOT, c.name, c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), 'max count', X.data.max(), 'duplicates summed', ndup)
