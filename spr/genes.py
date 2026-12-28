"""Gene-symbol harmonisation. Deposits use the gene names of their alignment reference, models use the names of theirs, and HGNC
renames genes every year, so an exact string match silently drops renamed genes (up to 8% of a model's usable genes in the
cohorts here). map_genes matches exactly first and then through HGNC's previous-symbol table, in both directions, only where
the previous symbol is unambiguous and the target is not already taken by an exact match."""
import csv
_T = None
def _tables(path='raw/hgnc/hgnc_complete_set.txt'):
    global _T
    if _T is None:
        cur, prev, olds, ens = set(), {}, {}, {}
        for r in csv.DictReader(open(path, encoding='utf-8'), delimiter='\t', quoting=csv.QUOTE_NONE):
            s = r['symbol']; cur.add(s)
            if r['ensembl_gene_id']: ens[s] = r['ensembl_gene_id']
            for p in r['prev_symbol'].strip('"').split('|'):
                if p: prev.setdefault(p, set()).add(s)
        prev = {p: next(iter(v)) for p, v in prev.items() if len(v) == 1 and p not in cur}
        for p, s in prev.items(): olds.setdefault(s, []).append(p)
        _T = (prev, olds, ens)
    return _T

def map_genes(genes, has, upper=False):
    """For each gene name, the name under which `has` knows it (itself, its current symbol, or a previous symbol), else None."""
    prev, olds, _ = _tables(); f = (lambda s: s.upper()) if upper else (lambda s: s)
    out = [f(g) if has(f(g)) else None for g in genes]; taken = {o for o in out if o is not None}
    for i, g in enumerate(genes):
        if out[i] is not None: continue
        c = prev.get(g) or prev.get(g.upper()) if upper else prev.get(g)
        for k in ([c] if c else []) + olds.get(g, []) + (olds.get(c, []) if c else []):
            k = f(k)
            if k not in taken and has(k): out[i] = k; taken.add(k); break
    return out

def ensembl(symbol): return _tables()[2].get(symbol)
