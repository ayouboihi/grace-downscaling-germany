"""At which scale does the satellite see groundwater? Wells are averaged over areas of growing size and compared with the
products averaged the same way. All predictions come from models that never saw the wells of their 2 x 2 degree block, nor the
test years 2013-2022. Run: ./run.sh scripts/11_scale.py"""
import json
from gw import *
B = {n: np.load(P / f"base_{n}.npz") for n in ("weather", "satellites")}; q = B["satellites"]; tr = q["tr"]; te = ~tr; mt = pd.DatetimeIndex(q["months"]); tm = mt[te]; Z = q["Z"][te]; la, lo = q["lat"], q["lon"]
F, t, gla, glo = grid_inputs(); _, pt = cKDTree(KM(gla, glo)).query(KM(la, lo)); ref = np.asarray((t >= "2003") & (t <= TRAIN_END)); ti = t.get_indexer(tm)
Q = {"GRACE (COST-G)": zscore(F["grace"], ref)[ti][:, pt], "Li & Kusche": zscore(F["lk"], ref)[ti][:, pt], "model, weather only": B["weather"]["p"][te], "model, weather + satellites": q["p"][te]}
def groups(deg): return np.zeros(len(la), int) if deg == 99 else (np.floor(la / deg) * 1000 + np.floor(lo / deg)).astype(int)
rep = {}
for deg, lab, nmin in ((0, "single well", 1), (.5, "0.5 deg", 5), (1, "1 deg", 10), (2, "2 deg", 20), (3, "3 deg", 30), (99, "Germany", 1)):
    if deg == 0: mean = lambda a: a; n = len(la)
    else:
        c = groups(deg); u = [x for x in np.unique(c) if (c == x).sum() >= nmin]; n = len(u); mean = lambda a: np.stack([np.nanmean(a[:, c == x], 1) for x in u], 1)
    o = mean(Z); rep[lab] = {"areas": n}
    for k, p in Q.items():
        m = mean(p); rep[lab][k] = [round(float(np.nanmedian(r(m, o))), 3), round(float(np.nanmedian(r(deseason(m, tm), deseason(o, tm)))), 3)]
    print(lab, rep[lab])
o = Z.mean(1, keepdims=True); yr = np.asarray(tm.year); rng = np.random.default_rng(0); rep["germany_95ci_by_year"] = {}
for k, p in Q.items():
    m = np.nanmean(p, 1, keepdims=True); d1, d2 = deseason(m, tm)[:, 0], deseason(o, tm)[:, 0]; bs = []
    for _ in range(2000):
        s = np.concatenate([np.nonzero(yr == y)[0] for y in rng.choice(np.unique(yr), len(np.unique(yr)))]); bs.append((np.corrcoef(m[s, 0], o[s, 0])[0, 1], np.corrcoef(d1[s], d2[s])[0, 1]))
    rep["germany_95ci_by_year"][k] = np.percentile(bs, [2.5, 97.5], 0).round(2).T.tolist()
rep["germany_rmse_sigma"] = round(float(np.sqrt(((q["p"][te].mean(1) - o[:, 0]) ** 2).mean())), 2); rep["germany_bias_sigma"] = round(float((q["p"][te].mean(1) - o[:, 0]).mean()), 2)
print(rep["germany_95ci_by_year"], rep["germany_rmse_sigma"], rep["germany_bias_sigma"]); json.dump(rep, open(P / "scale.json", "w"), indent=1)
np.savez(P / "germany_series.npz", months=tm.values, obs=o[:, 0], model=q["p"][te].mean(1), grace=Q["GRACE (COST-G)"].mean(1))
