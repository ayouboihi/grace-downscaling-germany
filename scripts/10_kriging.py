"""Add the wells back: regression-kriging. Residuals (well - base model) are kriged from other wells at least d km away.
Covariance fitted on the training years only; scores on 2013-2022. Run: ./run.sh scripts/10_kriging.py"""
import json
from scipy.optimize import curve_fit
from gw import *
B = {n: np.load(P / f"base_{n}.npz") for n in ("weather", "satellites")}; q = B["satellites"]; Z, tr, mt = q["Z"], q["tr"], pd.DatetimeIndex(q["months"]); xy = KM(q["lat"], q["lon"]); te = ~tr; obs = Z[te]
def fit(V):                                                                     # correlation against distance, training years
    rng = np.random.default_rng(0); i, j = rng.integers(0, V.shape[1], (2, 400000)); d = np.hypot(*(xy[i] - xy[j]).T); m = (d > 0.3) & (d < 300); i, j, d = i[m], j[m], d[m]
    s2 = (V ** 2).mean(); e = np.array([0.3, 3, 6, 10, 15, 25, 40, 60, 90, 130, 200, 300]); c, dd = [], []
    near = cKDTree(xy).query_pairs(12, output_type="ndarray"); i, j = np.r_[i, near[:, 0]], np.r_[j, near[:, 1]]; d = np.hypot(*(xy[i] - xy[j]).T)
    for a, b in zip(e[:-1], e[1:]):
        k = (d >= a) & (d < b); c.append((V[:, i[k]] * V[:, j[k]]).mean() / s2); dd.append(d[k].mean())
    (n, L), _ = curve_fit(lambda x, n, L: (1 - n) * np.exp(-x / L), dd, c, p0=(.3, 50), bounds=((0, 2), (.95, 600))); return float(L), float(n), [round(float(x), 2) for x in c]
par = {"kriging": fit(Z[tr]), "satellites": fit((Z - q["p"])[tr]), "weather": fit((Z - B["weather"]["p"])[tr])}; [print(k, "range km", round(v[0]), "nugget", round(v[1], 2), v[2]) for k, v in par.items()]
rep = {"params": {k: v[:2] for k, v in par.items()}, "n_wells": len(xy), "test_months": int(te.sum()), "base": {n: round(float(np.median(r(b["p"][te], obs))), 3) for n, b in B.items()}, "by_buffer": {}}; keep = {}
inp = np.clip(obs, -CAP, CAP)
def one(dmin):
    row = {}
    D, J = cKDTree(xy).query(xy, k=1200); D = np.where(D < dmin, np.inf, D); o = np.argsort(D, 1)[:, :8]; w = 1 / np.take_along_axis(D, o, 1); w /= w.sum(1, keepdims=True); row["interpolation"] = (inp[:, np.take_along_axis(J, o, 1)] * w).sum(-1)
    row["kriging"] = krige(xy, xy, inp, *par["kriging"][:2], dmin=dmin)[0]
    for n in B: row["model_" + n] = B[n]["p"][te] + krige(xy, xy, np.clip((Z - B[n]["p"])[te], -CAP, CAP), *par[n][:2], dmin=dmin)[0]
    return dmin, row
from concurrent.futures import ThreadPoolExecutor
for dmin, row in ThreadPoolExecutor(3).map(one, (0.5, 5, 10, 20, 40, 80)):
    rep["by_buffer"][dmin] = {n: round(float(np.nanmedian(r(v, obs))), 3) for n, v in row.items()}; print(dmin, "km:", rep["by_buffer"][dmin], flush=True)
    keep[f"{dmin}"] = row["model_satellites"]
np.savez_compressed(P / "krige_cv.npz", obs=obs, months=mt[te].values, lat=q["lat"], lon=q["lon"], **{"d" + k: v for k, v in keep.items()}); json.dump(rep, open(P / "kriging.json", "w"), indent=1)
