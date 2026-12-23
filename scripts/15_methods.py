"""Methods from the literature on the strict split of 08 (unseen 2 x 2 degree blocks and unseen years 2013-2022).
  base     best model of script 08
  memory   longer memory: accumulation to 132 months (Ebeling et al. 2025) and exponential reservoirs (transfer-function idea)
  matched  memory + for each well the weather series at the response time predicted from depth, aquifer and terrain (Bloomfield & Marchant 2013, Kumar et al. 2016)
  donors   matched + the wells of the rest of the country in the same month, at distances as in the test (Haaf et al. 2023)
Settings fixed in advance. Run: ./run.sh scripts/15_methods.py base|memory|matched|donors"""
import sys, re
src = (__import__("pathlib").Path(__file__).parent / "08_supervised.py").read_text(encoding="utf-8"); exec(src[:src.index("sets = {")].replace("__file__", repr(__file__).replace("15_methods", "08_supervised")))
from gw import KM, neighbours
from joblib import Parallel, delayed
name = sys.argv[1]; full_t = wb.index; te = ~tr; xy = KM(lat, lon)
f = {**loc, **sat, **era}
ends = both                                                                      # months used
if name != "base":
    for n in (18, 48, 84, 108, 132): f[f"wb{n}"] = z(rs(wb, n))
    for tau in (2, 4, 8, 16, 32, 64): f[f"res{tau}"] = z(wb.ewm(halflife=tau, adjust=True).mean().reindex(both).values)
    f = {k: v for k, v in f.items() if np.isfinite(v[:, ok]).all()}
resp = [k for k in f if k.startswith(("p", "wb", "res", "sm"))]
C = np.stack([(f[k][tr] * Y[tr]).mean(0) for k in resp], 1).astype("float32")     # fit of every accumulation with the well, training years
def donors(b):
    """Values of wells outside the target's own 2-degree block, so training wells see donors as far away as test wells do."""
    pool = ok & (fo != b); D = np.zeros((T, N, 3), "float32")
    for u in np.unique(blk[ok]):
        s = np.nonzero(ok & (blk == u))[0]; p = np.nonzero(pool & (blk != u))[0]; d, j = cKDTree(xy[p]).query(xy[s], k=60); w = 1 / (d + 20); w /= w.sum(1, keepdims=True); v = np.clip(Y[:, p][:, j], -3, 3)
        D[:, s, 0] = (v * w).sum(-1); D[:, s, 1] = v[:, :, :10].mean(-1); D[:, s, 2] = v.std(-1)
    return D
def fold(b):
    a, e = np.nonzero(ok & (fo != b))[0], np.nonzero(ok & (fo == b))[0]; X = [f[k] for k in f] + season
    if name in ("matched", "donors"):
        R = np.empty((N, len(resp)), "float32"); ga = blk[a]; ub_ = np.unique(ga); g = ub_[np.random.default_rng(b).permutation(len(ub_))]
        from sklearn.ensemble import ExtraTreesRegressor
        S = np.nan_to_num(stat, nan=-9); et_ = lambda: ExtraTreesRegressor(200, min_samples_leaf=5, max_features=.4, n_jobs=2, random_state=0)
        for h in np.array_split(g, 4):                                           # cross-fitted inside training, so training wells get honest predictions
            i = np.isin(ga, h); R[a[i]] = et_().fit(S[a[~i]], C[a[~i]]).predict(S[a[i]])
        R[e] = et_().fit(S[a], C[a]).predict(S[e]); w = np.exp(12 * (R - R.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
        X += [sum(f[k] * w[:, i] for i, k in enumerate(resp))]; ex = np.stack([R[:, resp.index(k)] for k in ("p3", "wb6", "wb12", "wb24", "wb60", "sm")], 1)
    else: ex = np.empty((N, 0), "float32")
    X = np.stack(X, -1)
    if name == "donors": X = np.concatenate([X, donors(b)], -1)
    st_ = np.concatenate([stat, ex], 1); full = lambda t, s: np.concatenate([X[np.ix_(t, s)].reshape(-1, X.shape[-1]), np.tile(st_[s], (len(t), 1))], 1)
    rng = np.random.default_rng(b); ti_, tj = rng.integers(0, tr.sum(), 150000), rng.integers(0, len(a), 150000); tt = np.nonzero(tr)[0]
    A = np.concatenate([X[tt[ti_], a[tj]], st_[a[tj]]], 1); m = HistGradientBoostingRegressor(max_iter=250, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=5, random_state=0).fit(A, Y[tt[ti_], a[tj]])
    return e, m.predict(full(np.nonzero(te)[0], e)).reshape(-1, len(e))
p = np.full((te.sum(), N), np.nan, "float32")
for b in range(5): e, v = fold(b); p[:, e] = v
yt = Y[te]; o, q = yt[:, ok], p[:, ok]; rr = r(q, o); nse = 1 - ((q - o) ** 2).sum(0) / ((o - o.mean(0)) ** 2).sum(0)
sb = np.full(ok.sum(), np.nan); c1 = ((np.floor(lat) * 100 + np.floor(lon)).astype(int))[ok]
for c in np.unique(c1):
    s = np.nonzero(c1 == c)[0]
    if len(s) >= 5: sb[s] = r(q[:, s] - q[:, s].mean(1, keepdims=True), o[:, s] - o[:, s].mean(1, keepdims=True))
print(f"{name}: r {np.median(rr):.3f} | no season {np.median(r(des(p)[:, ok], des(yt)[:, ok])):.3f} | r>0.8 {(rr > .8).mean():.0%} | median NSE {np.median(nse):.2f} | inside 1 deg {np.nanmedian(sb):.3f} | inputs {len(f)}")
np.savez_compressed(P / f"m_{name}.npz", p=p, y=yt, ok=ok, blk=blk, months=both[te].values, lat=lat, lon=lon)
