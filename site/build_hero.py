"""python3 site/build_hero.py   Data for the page's opening animation (site/hero.js, window.HERO): for three cohorts, a t-SNE map
of a sample of real cells (from the 30 principal components), each cell's patient and cell type, and each patient's label and
out-of-fold score from the proposed method. Run on the efficiency cores; takes a few minutes."""
import json, os, sys, numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sklearn.manifold import TSNE
D = json.loads(open('site/data.js').read().split('=', 1)[1].rstrip().rstrip(';')); PROPOSED = D['proposed']; HERO = [h['id'] for h in D['hero']]
C = {c['id']: c for c in D['cohorts']}
out = []
for c in HERO:
    z = np.load(f'runs/prep/{c}.npz'); o = np.load(f'results/oof/{c}/{PROPOSED}.npy').mean(0); y = z['y'].astype(int); assert len(o) == len(y)
    r = np.random.default_rng(0); per = max(20, 4200 // len(y)); ix = np.sort(np.concatenate([(lambda a: r.choice(a, min(per, len(a)), replace=False))(np.flatnonzero(z['sidx'] == s)) for s in range(len(y))]))
    E = TSNE(n_components=2, perplexity=30, init='pca', random_state=0, n_jobs=2).fit_transform(z['Z'][ix].astype(np.float32)); E -= E.mean(0); E /= np.abs(E).max()
    top = np.argsort(-np.bincount(z['types'][ix]))[:5]; t = np.array([int(np.flatnonzero(top == v)[0]) if v in top else 5 for v in z['types'][ix]])
    sc = (o - o.min()) / (o.max() - o.min())
    out.append(dict(id=c, name=C[c]['name'], task=C[c]['task'], y=[int(v) for v in y], score=[round(float(v), 3) for v in sc], n=int(len(ix)),
                    x=[int(v) for v in np.round(E[:, 0] * 1000)], yy=[int(v) for v in np.round(E[:, 1] * 1000)], t=[int(v) for v in t], p=[int(v) for v in z['sidx'][ix]]))
    print(c, len(y), 'patients', len(ix), 'cells', flush=True)
open('site/hero.js', 'w').write('window.HERO = ' + json.dumps(out, separators=(',', ':')) + ';\n'); print('bytes', os.path.getsize('site/hero.js'))
