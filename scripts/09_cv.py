"""Base model without any well nearby: whole 2 x 2 degree blocks of wells are hidden, training years end in 2012.
Three input sets show what GRACE adds. Predictions of the hidden blocks are kept for all months (the later years are the test).
Run: ./run.sh scripts/09_cv.py weather|grace|satellites"""
import sys
from gw import *
name = sys.argv[1]; W, lat, lon, ids = wells(); F, t, gla, glo = grid_inputs(); xy = KM(lat, lon); dg, pt = cKDTree(KM(gla, glo)).query(xy)
use = np.nonzero(dg < 9)[0]; W, lat, lon, xy, pt, ids = W.iloc[:, use], lat[use], lon[use], xy[use], pt[use], ids[use]
mt = W.index[W.index >= "2003-02"]; mt = mt[np.all([np.isfinite(F[k][t.get_indexer(mt)]).any(1) for k in SAT], 0)]; tr = np.asarray(mt <= TRAIN_END)
Z = zscore(W.values, np.asarray(W.index <= TRAIN_END))[W.index.get_indexer(mt)]; ref = np.asarray((t >= "2003") & (t <= TRAIN_END)); ti = t.get_indexer(mt)
ks = [k for k in F if k not in SAT] + {"weather": [], "grace": ["grace", "grace12"], "satellites": list(SAT)}[name]
X = np.stack([zscore(F[k], ref)[ti][:, pt] for k in ks] + season(mt, len(lat)), -1); N = len(lat); rng = np.random.default_rng(1)
b = (np.floor(lat / 2) * 100 + np.floor(lon / 2)).astype(int); u = np.unique(b); fold = (rng.permutation(len(u)) % 5)[np.searchsorted(u, b)]; p = np.empty((len(mt), N), "float32")
for f in range(5):
    a, e = np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]; A = X[np.ix_(tr, a)].reshape(-1, X.shape[-1]); y = Z[np.ix_(tr, a)].ravel(); s = rng.choice(len(y), 150000, replace=False)
    p[:, e] = model().fit(A[s], y[s]).predict(X[:, e].reshape(-1, X.shape[-1])).reshape(len(mt), -1)
print(name, "wells", N, "months", len(mt), "test", (~tr).sum(), f"| median r {np.median(r(p[~tr], Z[~tr])):.3f} | no season {np.median(r(deseason(p[~tr], mt[~tr]), deseason(Z[~tr], mt[~tr]))):.3f}")
np.savez_compressed(P / f"base_{name}.npz", p=p, Z=Z, months=mt.values, lat=lat, lon=lon, ids=ids, tr=tr, blk=b)
