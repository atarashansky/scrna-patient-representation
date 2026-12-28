"""Cohort format (one folder per cohort under data/):
  counts.npz   scipy CSR, cells x genes, raw counts (or TPM for plate data; then meta.json has "normalized": true, "logged": true
               when the values are log-scaled, and "matrix" naming the exact transform, see MATRIX_KINDS below)
  genes.txt    one gene symbol per line
  cells.csv    one row per cell: sample (required), celltype (optional, authors' annotation)
  samples.csv  one row per sample: sample, patient, label (0/1), optional study / timepoint columns
  meta.json    free-form: citation, source, how the label was derived
A sample is the unit that is represented; all samples of a patient always fall in the same fold."""
import json, os
import numpy as np, pandas as pd, scipy.sparse as sp

class Cohort:
    def __init__(self, name, X, genes, cells, samples, meta=None):
        self.name, self.X, self.genes, self.cells, self.samples, self.meta = name, sp.csr_matrix(X, dtype=np.float32), np.asarray(genes), cells.reset_index(drop=True), samples.reset_index(drop=True), meta or {}
        keep = self.cells['sample'].isin(self.samples['sample']).to_numpy()
        if not keep.all(): self.X, self.cells = self.X[keep], self.cells[keep].reset_index(drop=True)
        self.samples = self.samples[self.samples['sample'].isin(self.cells['sample'])].reset_index(drop=True)
        self.sidx = pd.Categorical(self.cells['sample'], categories=self.samples['sample']).codes.astype(np.int64)   # cell -> sample row
        assert (self.sidx >= 0).all() and self.X.shape == (len(self.cells), len(self.genes))
    @property
    def y(self): return self.samples['label'].to_numpy().astype(int)
    @property
    def groups(self): return pd.factorize(self.samples['patient'])[0]

# What counts.npz holds, declared in meta.json under "matrix" (absent = raw counts). The value names the transform, so that a script
# that needs linear-scale values inverts with the right base instead of guessing it from the "logged" flag.
MATRIX_KINDS = {'counts': None,                                         # raw integer counts (UMI or reads)
                'tpm': lambda v: v,                                     # normalised, linear scale
                'log1p_tpm': np.expm1,                                  # ln(TPM + 1)
                'log2p1_tpm': lambda v: np.expm1(v * np.log(2.0))}      # log2(TPM + 1)  ->  2^x - 1
def matrix_kind(meta):
    """The declared content of the stored matrix. A cohort flagged normalized/logged must say which transform ("matrix"): the base
    of the logarithm is not recoverable from a flag, and the wrong inverse silently changes every rank-based model input."""
    k = meta.get('matrix')
    if k is None:
        if meta.get('logged') or meta.get('normalized'): raise ValueError('meta.json flags the matrix as normalized/logged but has no "matrix" key (one of ' + ', '.join(MATRIX_KINDS) + '); refusing to guess the transform')
        return 'counts'
    if k not in MATRIX_KINDS: raise ValueError(f'unknown "matrix": {k!r} in meta.json (known: ' + ', '.join(MATRIX_KINDS) + ')')
    return k
def linear_values(X, meta):
    """The matrix on the linear scale (counts, or TPM for a normalised cohort): a CSR copy with the declared transform inverted.
    Raw-count cohorts are returned unchanged."""
    f = MATRIX_KINDS[matrix_kind(meta)]
    if f is None: return X
    X = X.copy(); X.data = f(X.data.astype(np.float64)).astype(np.float32); return X

def load(name, root='data'):
    d = os.path.join(root, name)
    meta = json.load(open(f'{d}/meta.json')) if os.path.exists(f'{d}/meta.json') else {}
    return Cohort(name, sp.load_npz(f'{d}/counts.npz'), open(f'{d}/genes.txt').read().split('\n')[:-1] if open(f'{d}/genes.txt').read().endswith('\n') else open(f'{d}/genes.txt').read().split('\n'),
                  pd.read_csv(f'{d}/cells.csv', dtype={'sample': str}), pd.read_csv(f'{d}/samples.csv', dtype={'sample': str, 'patient': str}), meta)

def save(c, root='data'):
    d = os.path.join(root, c.name); os.makedirs(d, exist_ok=True)
    sp.save_npz(f'{d}/counts.npz', c.X); open(f'{d}/genes.txt', 'w').write('\n'.join(c.genes) + '\n')
    c.cells.to_csv(f'{d}/cells.csv', index=False); c.samples.to_csv(f'{d}/samples.csv', index=False); json.dump(c.meta, open(f'{d}/meta.json', 'w'), indent=1)

def synthetic(n_pat=40, cells=300, genes=600, seed=0, effect=1.0, kind='both'):
    """A toy cohort with 5 cell types. Outcome changes (a) the proportion of type 0 and (b) a 30-gene program inside type 1."""
    r = np.random.default_rng(seed); K = 5; base = r.gamma(0.6, 1.0, (K, genes)) * (r.random((K, genes)) < 0.5) + 0.05
    y = np.arange(n_pat) % 2; rows, cs, cts = [], [], []
    for p in range(n_pat):
        pr = np.ones(K); pr[0] += effect * y[p] * (kind in ('both', 'comp')); pr = r.dirichlet(pr * 8)
        ct = r.choice(K, cells, p=pr); mu = base[ct] * np.exp(r.normal(0, 0.15, (1, genes)))          # patient effect on every gene
        if kind in ('both', 'state'): mu[np.ix_(ct == 1, np.arange(30))] *= np.exp(0.7 * effect * y[p])
        rows.append(sp.csr_matrix(r.poisson(mu * r.uniform(0.5, 2, (cells, 1))).astype(np.float32))); cs += [f's{p}'] * cells; cts += list(ct)
    return Cohort(f'synthetic_{kind}', sp.vstack(rows), [f'g{i}' for i in range(genes)], pd.DataFrame({'sample': cs, 'celltype': [f'ct{c}' for c in cts]}),
                  pd.DataFrame({'sample': [f's{p}' for p in range(n_pat)], 'patient': [f'p{p}' for p in range(n_pat)], 'label': y}))
