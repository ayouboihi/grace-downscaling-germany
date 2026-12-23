"""Supervised downscaling: the model learns from wells, with GRACE as one input among local variables.
Strict test: wells in 2 x 2 degree blocks never seen in training AND years never seen (train <= 2012, test 2013-2022).
Target: monthly well level, standardised per well. Run: ./run.sh scripts/08_supervised.py"""
import json, time, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")
P = Path(__file__).resolve().parents[1] / "data/proc"; G0 = Path(__file__).resolve().parents[2] / Path("groundwater-drought-germany/data/processed")
w = np.load(P / "wells_monthly.npz", allow_pickle=True); idx = pd.DatetimeIndex(w["months"]); W = pd.DataFrame(w["gwl"].T.astype("float64"), index=idx).interpolate(limit=3)
g = np.load(G0 / "wells.npz", allow_pickle=True); dv = list(g["dyn_vars"]); di = pd.DatetimeIndex(g["dates"]); st = pd.read_csv(G0 / "static.csv")
lat, lon = w["lat"], w["lon"]
d = np.load(P / "downscaled.npz"); gm = pd.DatetimeIndex(d["months"]); k = np.load(P / "li_kusche.npz"); km = pd.DatetimeIndex(k["months"]); q = np.load(P / "gldas.npz"); qm = pd.DatetimeIndex(q["months"])
both = idx[idx.isin(gm) & idx.isin(km) & idx.isin(qm)]; ti = idx.get_indexer(both); mo = both.month.values; tr = np.asarray(both < "2013")
near = lambda a, v: np.abs(a[:, None] - v).argmin(0)
_, pt = cKDTree(np.c_[d["lat"], d["lon"]]).query(np.c_[lat, lon])
sat = {"grace": d["tws_raw"][gm.get_indexer(both)][:, pt], "lk": k["a"][km.get_indexer(both)][:, near(k["lat"], lat), near(k["lon"], lon)],
       "gldas": q["a"][qm.get_indexer(both), 0][:, near(q["lat"], lat), near(q["lon"], lon)]}
def mon(v): return pd.DataFrame(g["dyn"][:, :, dv.index(v)].T, index=di).resample("MS").mean()
rs = lambda a, n: a.rolling(n, min_periods=n).mean().reindex(both).values
pr, et, sm = mon("HYRAS_pr"), mon("DWD_evapo_r"), mon("DWD_soil_moist"); wb = pr - et
loc = {"p1": rs(pr, 1), "p3": rs(pr, 3), "sm": rs(sm, 1), "sm6": rs(sm, 6), "tas": rs(mon("HYRAS_tas"), 1), **{f"wb{n}": rs(wb, n) for n in (3, 6, 12, 24, 36, 60)}}
era = {"era_soil": d["sm_fine"][gm.get_indexer(both)][:, pt]}
z = lambda a: ((a - a[tr].mean(0)) / (a[tr].std(0) + 1e-9)).astype("float32")                # each well's own past only
sat, loc, era = ({n: z(a) for n, a in s.items()} for s in (sat, loc, era)); Y = z(W.values[ti])
stat = st.drop(columns=[c for c in st if c in ("MW_ID", "Proj_ID", "Operator", "lon", "lat", "state") or "EPSG" in c])
stat = np.stack([stat[c].astype("float32") if pd.api.types.is_numeric_dtype(stat[c]) else pd.factorize(stat[c])[0] for c in stat], 1).astype("float32")
ok = np.isfinite(Y).all(0) & np.all([np.isfinite(a).all(0) for s in (sat, loc, era) for a in s.values()], 0)
blk = (np.floor(lat / 2) * 100 + np.floor(lon / 2)).astype(int); ub = np.unique(blk[ok]); fold = np.random.default_rng(1).permutation(len(ub)) % 5; fo = fold[np.searchsorted(ub, np.clip(blk, ub[0], ub[-1])).clip(0, len(ub) - 1)]
T, N = Y.shape; print("wells", ok.sum(), "months", T, "test months", (~tr).sum(), "blocks", len(ub), flush=True)
def r(a, b): a = a - a.mean(0); b = b - b.mean(0); return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
def des(a):
    a = a.copy()
    for m in range(1, 13): a[mo[~tr] == m] -= a[mo[~tr] == m].mean(0)
    return a
season = [np.repeat(f(2 * np.pi * mo / 12)[:, None], N, 1).astype("float32") for f in (np.sin, np.cos)]
sets = {"local weather": (loc, False), "local weather + aquifer": (loc, True), "+ GRACE": ({**loc, "grace": sat["grace"]}, True), "+ all satellites + ERA5": ({**loc, **sat, **era}, True)}
yt = Y[~tr]; rep = {"wells": int(ok.sum())}; keep = {}; rng = np.random.default_rng(0)
c1 = (np.floor(lat) * 100 + np.floor(lon)).astype(int)
def score(name, p):
    a = r(p[:, ok], yt[:, ok]); b = r(des(p)[:, ok], des(yt)[:, ok]); sub = []
    for c in np.unique(c1[ok]):
        s = np.nonzero((c1 == c) & ok)[0]
        if len(s) >= 5: dp, dy = p[:, s] - p[:, s].mean(1, keepdims=True), yt[:, s] - yt[:, s].mean(1, keepdims=True); sub += list(r(dp, dy)[dp.std(0) > 1e-6])
    keep[name] = a; keep[name + "|sub"] = np.full(N, np.nan)
    for c in np.unique(c1[ok]):
        s = np.nonzero((c1 == c) & ok)[0]
        if len(s) >= 5: keep[name + "|sub"][s] = r(p[:, s] - p[:, s].mean(1, keepdims=True), yt[:, s] - yt[:, s].mean(1, keepdims=True))
    rep[name] = dict(r=round(float(np.median(a)), 3), r_no_season=round(float(np.median(b)), 3), share_r_over_08=round(float((a > .8).mean()), 2), within_1deg=round(float(np.nanmedian(sub)), 3) if sub else None)
    print(name, rep[name], flush=True)
for n in ("grace", "lk", "gldas"): score(n + " alone", sat[n][~tr])
for name, (f, us) in sets.items():
    t0 = time.time(); X = np.stack(list(f.values()) + season, -1); p = np.full((int((~tr).sum()), N), np.nan, "float32")
    full = lambda t, s: np.concatenate([X[np.ix_(t, s)].reshape(-1, X.shape[-1])] + ([np.tile(stat[s], (len(t), 1))] if us else []), 1)
    for b in range(5):
        a, e = np.nonzero(ok & (fo != b))[0], np.nonzero(ok & (fo == b))[0]; A = full(np.nonzero(tr)[0], a); ya = Y[np.ix_(tr, a)].ravel(); s = rng.choice(len(ya), min(150000, len(ya)), replace=False)
        m = HistGradientBoostingRegressor(max_iter=250, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=5, random_state=0).fit(A[s], ya[s]); p[:, e] = m.predict(full(np.nonzero(~tr)[0], e)).reshape(-1, len(e))
    score(name, p); rep[name]["sec"] = round(time.time() - t0)
json.dump(rep, open(P / "supervised.json", "w"), indent=1)
np.savez_compressed(P / "supervised_scores.npz", ok=ok, blk=blk, c1=c1, **keep)
