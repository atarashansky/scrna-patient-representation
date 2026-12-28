"""fm/gene_map.py <cellxgene.h5ad> [more ...]   Gene symbol -> Ensembl id table from the var tables of CELLxGENE files (feature_name, index).
Writes runs/gene_symbol_ensembl.json (first id seen wins).
NOT USED by any embedding script: fm/scvi_embed.py maps symbols with Geneformer's V2 dictionary and then HGNC (spr/genes.py) and
never reads this table. Adding it would recover at most 3 more of the scVI model's 8,000 genes per cohort
(tools/fm_audit_coverage.py, docs/fm_preprocessing_audit.md section 5); the genes the scVI model misses are absent from the
deposits. The table is read only by that audit helper."""
import sys, json, h5py
m = {}
for p in sys.argv[1:]:
    with h5py.File(p, 'r') as f:
        v = f['var']; dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a]
        col = lambda k: dec(v[k]['categories'][:][v[k]['codes'][:]]) if isinstance(v[k], h5py.Group) else dec(v[k][:])
        ids, names = col(v.attrs.get('_index', '_index')), col('feature_name')
        for i, n in zip(ids, names):
            if i.startswith('ENSG') and not n.startswith('ENSG'): m.setdefault(n, i)
    print(p, len(m))
json.dump(m, open('runs/gene_symbol_ensembl.json', 'w'))
