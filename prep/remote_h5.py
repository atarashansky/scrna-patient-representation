"""python3 -I prep/run_isolated.py prep/remote_h5.py <url of an .h5ad / .h5> [--obs out.csv [col,col,...]]
Prints the layout of a remote HDF5 file (groups, shapes, dtypes, first values of X / raw/X / layers) by HTTP range requests, so that
"are these raw counts, and which obs columns exist" is answered before a multi-gigabyte download. Standard library + h5py only."""
import sys, io, time, urllib.request, h5py
def _get(req, t):                                                             # the local resolver drops out at times: retry
    for i in range(30):
        try: return urllib.request.urlopen(req, timeout=t)
        except OSError: time.sleep(5)
    raise OSError('no answer from ' + req.full_url)
class Remote(io.RawIOBase):
    def __init__(s, url, block=2 << 20):
        s.url, s.block, s.pos, s.cache, s.n = url, block, 0, {}, 0
        s.size = int(_get(urllib.request.Request(url, method='HEAD'), 120).headers['Content-Length'])
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0): s.pos = o if w == 0 else s.pos + o if w == 1 else s.size + o; return s.pos
    def _blk(s, i):
        if i not in s.cache:
            a = i * s.block; r = urllib.request.Request(s.url, headers={'Range': f'bytes={a}-{min(a + s.block, s.size) - 1}'})
            s.cache[i] = _get(r, 300).read(); s.n += 1
            if len(s.cache) > 64: s.cache.pop(next(iter(s.cache)))
        return s.cache[i]
    def readinto(s, b):
        n = min(len(b), s.size - s.pos); out = bytearray()
        while len(out) < n: i, off = divmod(s.pos + len(out), s.block); out += s._blk(i)[off:off + n - len(out)]
        b[:n] = out; s.pos += n; return n
if __name__ == '__main__':
    R = Remote(sys.argv[1]); f = h5py.File(io.BufferedReader(R, 1 << 20), 'r'); print('size', R.size)
    def show(g, d=0):
        for k in g:
            x = g[k]
            if isinstance(x, h5py.Group):
                print(' ' * d + k + '/', {a: (v if not hasattr(v, 'shape') or v.size < 6 else '...') for a, v in x.attrs.items()} if d < 2 else '')
                if d < 1 or k in ('layers', 'raw', 'obs', 'var'): show(x, d + 1)
            else: print(' ' * d + k, x.shape, x.dtype)
    show(f)
    for p in ['X', 'raw/X'] + (['layers/' + k for k in f['layers']] if 'layers' in f else []):
        if p in f: print(p, 'first values', f[p]['data'][:40] if isinstance(f[p], h5py.Group) else f[p][:2, :30])
    if '--obs' in sys.argv:                                                     # all (or the named) obs columns of one dtype-safe kind -> csv
        import pandas as pd; i = sys.argv.index('--obs'); o = f['obs']; want = sys.argv[i + 2].split(',') if len(sys.argv) > i + 2 else list(o)
        dec = lambda a: [x.decode() if isinstance(x, bytes) else x for x in a]; D = {}
        for k in want:
            g = o[k]
            if isinstance(g, h5py.Group) and 'categories' in g: c = dec(g['categories'][:]) + ['NA']; D[k] = pd.Categorical.from_codes([len(c) - 1 if x < 0 else x for x in g['codes'][:]], c)
            elif isinstance(g, h5py.Dataset): D[k] = dec(g[:]) if g.dtype.kind in 'SO' else g[:]
        pd.DataFrame(D).to_csv(sys.argv[i + 1], index=False)
    print('range requests', R.n)
