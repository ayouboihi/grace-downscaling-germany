"""Shared loading for the well-supervised models: inputs that exist on the whole 0.1-degree grid, so the same model can draw maps."""
import numpy as np, pandas as pd, xarray as xr
from pathlib import Path
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
R = Path(__file__).resolve().parents[1]; P = R / "data/proc"; TRAIN_END = "2012-12-31"
KM = lambda la, lo: np.c_[np.asarray(la) * 111.2, np.asarray(lo) * 111.32 * np.cos(np.radians(51))]
def model(it=300): return HistGradientBoostingRegressor(max_iter=it, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=5, random_state=0)
def wells():
    w = np.load(P / "wells_monthly.npz", allow_pickle=True); W = pd.DataFrame(w["gwl"].T.astype("float64"), index=pd.DatetimeIndex(w["months"])).interpolate(limit=3)
    ok = np.nonzero(W.notna().all().values)[0]; return W.iloc[:, ok], w["lat"][ok], w["lon"][ok], ok
def zscore(a, ref):                                                              # scaled with the point's own reference years only
    return ((a - np.nanmean(a[ref], 0)) / (np.nanstd(a[ref], 0) + 1e-9)).astype("float32")
def grid_inputs():
    """ERA5-Land weather and COST-G GRACE on the 0.1-degree land points. dict name -> (months x points), months, lat, lon"""
    d = np.load(P / "downscaled.npz"); la, lo = d["lat"], d["lon"]; m = (la > 47.1) & (la < 55.2) & (lo > 5.7) & (lo < 15.3) & d["ok"]; la, lo = la[m], lo[m]
    e = xr.open_mfdataset(sorted((R / "data/raw/era5l").glob("era5l_*.nc")), combine="by_coords").rename(valid_time="time").sortby("time")
    e = e.sel(latitude=xr.DataArray(la, dims="p"), longitude=xr.DataArray(lo, dims="p"), method="nearest").load(); t = pd.DatetimeIndex(e.time.values)
    v = lambda n: pd.DataFrame(e[n].transpose("time", "p").values.astype("float64"), index=t); day = np.asarray(t.days_in_month)[:, None]
    sm = v("swvl1") * 7 + v("swvl2") * 21 + v("swvl3") * 72 + v("swvl4") * 189; pr = v("tp") * 1000 * day; wb = pr + v("e") * 1000 * day
    F = {"p1": pr, "p3": pr.rolling(3).mean(), "soil": sm, "soil6": sm.rolling(6).mean(), "soil12": sm.rolling(12).mean(), "snow": v("sd").clip(upper=1) * 100, "t2m": v("t2m"), "runoff12": v("ro").rolling(12).mean()}
    F |= {f"wb{n}": wb.rolling(n).mean() for n in (3, 6, 12, 24, 36, 60)}
    gm = pd.DatetimeIndex(d["months"]); G = pd.DataFrame(d["tws_bil"][:, m], index=gm)
    G = G.reindex(t).interpolate(limit=2, limit_area="inside"); F["grace"] = G; F["grace12"] = G.rolling(12, min_periods=8).mean()
    near = lambda ax, q: np.abs(ax[:, None] - q).argmin(0); fill = lambda D: D.reindex(t).interpolate(limit=2, limit_area="inside")
    k = np.load(P / "li_kusche.npz"); F["lk"] = fill(pd.DataFrame(k["a"][:, near(k["lat"], la), near(k["lon"], lo)], index=pd.DatetimeIndex(k["months"])))
    q = np.load(P / "gldas.npz"); F["gldas"] = fill(pd.DataFrame(q["a"][:, 0][:, near(q["lat"], la), near(q["lon"], lo)], index=pd.DatetimeIndex(q["months"])))
    return {k: a.values.astype("float32") for k, a in F.items()}, t, la, lo
def neighbours(xy, pool_xy, Zp, k=8, dmin=0.5):
    """5 features per point from the wells of the pool: weighted mean, nearest value, spread, nearest distance, mean distance."""
    dist, nn = cKDTree(pool_xy).query(xy, k=min(k + 12, len(pool_xy))); T = Zp.shape[0]; n = len(xy); out = np.empty((T, n, 5), "float32")
    far = np.where(dist < dmin, np.inf, dist); o = np.argsort(far, 1)[:, :k]; dd = np.take_along_axis(far, o, 1); j = np.take_along_axis(nn, o, 1)
    dd = np.where(np.isfinite(dd), dd, 1e6); w = 1 / dd; w /= w.sum(1, keepdims=True); V = Zp[:, j]                                     # months x points x k
    m = (V * w).sum(-1); out[..., 0] = m; out[..., 1] = V[..., 0]; out[..., 2] = np.sqrt((w * (V - m[..., None]) ** 2).sum(-1)); out[..., 3] = dd[:, 0]; out[..., 4] = dd.mean(1); return out
def season(months, n): return [np.repeat(f(2 * np.pi * np.asarray(months.month) / 12)[:, None], n, 1).astype("float32") for f in (np.sin, np.cos)]
def r(a, b): a = a - a.mean(0); b = b - b.mean(0); return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
def deseason(a, months):
    a = np.array(a, "float64"); m = np.asarray(months.month)
    for i in range(1, 13): a[m == i] -= a[m == i].mean(0)
    return a
CAP = 3.0                                                                        # one odd well (one rises by 32 standard deviations) must not colour a region
SAT = ("grace", "grace12", "lk", "gldas")
def krige(xy, pool_xy, V, L, nug, k=16, dmin=0.0, chunk=4000):
    """Simple kriging (mean 0, sill 1, exponential covariance, nugget share nug) from the k nearest pool points at >= dmin km.
    V: months x pool. Returns estimate (months x points) and kriging variance (points)."""
    est = np.empty((V.shape[0], len(xy)), "float32"); var = np.empty(len(xy)); tree = cKDTree(pool_xy)
    for c in range(0, len(xy), chunk):
        q = xy[c:c + chunk]; kk = min(len(pool_xy), k)
        while True:                                                              # widen the search until k points lie beyond dmin
            dist, nn = tree.query(q, k=kk); far = np.where(dist < dmin, np.inf, dist)
            if (np.isfinite(far).sum(1) >= k).all() or kk == len(pool_xy): break
            kk = min(len(pool_xy), kk * 2)
        o = np.argsort(far, 1)[:, :k]; dd = np.take_along_axis(far, o, 1); j = np.take_along_axis(nn, o, 1); g = pool_xy[j]
        D = np.sqrt(((g[:, :, None] - g[:, None]) ** 2).sum(-1)); A = (1 - nug) * np.exp(-D / L) + nug * np.eye(k); b = np.where(np.isfinite(dd), (1 - nug) * np.exp(-dd / L), 0)
        w = np.linalg.solve(A, b[..., None])[..., 0]; est[:, c:c + chunk] = (V[:, j] * w).sum(-1); var[c:c + chunk] = 1 - (w * b).sum(1)
    return est, var
