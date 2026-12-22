"""Test published products at the same wells: Li & Kusche (2026), 0.25 deg downscaled JPL mascons, and the
groundwater storage of GLDAS-2.2 (0.25 deg land surface model that assimilates GRACE).
The fair reference is the same product averaged back to coarse boxes (1 deg and 3 deg, about the mascon size), so
only the added detail differs, not the GRACE solution. Same wells and same months for every product.
Run: ./run.sh scripts/06_published_product.py <path to JPL_mascon_downscaled-v2.0.nc>"""
import sys, json, warnings, numpy as np, pandas as pd, xarray as xr
from pathlib import Path
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]; P = R / "data/proc"; SUB = P / "li_kusche.npz"
if not SUB.exists():
    v = xr.open_dataset(sys.argv[1]).JPL_EWH_downscaled.sel(lat=slice(58, 43), lon=slice(1, 21)).load().transpose("time", "lat", "lon")
    t = v.time.values.astype("float64"); y = np.floor(t + 1e-4).astype(int); m = np.floor((t - y) * 12 + 1e-3).astype(int) + 1
    np.savez_compressed(SUB, a=v.values, lat=v.lat.values, lon=v.lon.values, t=t, months=np.array([f"{i}-{j:02d}-01" for i, j in zip(y, m)], "datetime64[ns]"))
k = np.load(SUB); km = pd.DatetimeIndex(k["months"]); A = k["a"]; la, lo = k["lat"], k["lon"]
print("months", len(km), km[0].date(), km[-1].date(), "duplicates", int(km.duplicated().sum()), "| first times", k["t"][:4].round(3))
G = np.load(P / "gldas.npz"); gb = list(G["bands"]); gmo = pd.DatetimeIndex(G["months"]); GW = G["a"][:, gb.index("GWS_tavg")]
def box(n, A=A):                                                                    # mean of the land cells in an n x n box
    ok = np.isfinite(A); s = uniform_filter(np.where(ok, A, 0).astype("float64"), (0, n, n)) ; c = uniform_filter(ok.astype("float64"), (0, n, n))
    return s / np.where(c > 1e-6, c, np.nan)
d = np.load(P / "downscaled.npz"); w = np.load(P / "wells_monthly.npz", allow_pickle=True)
gm, wm = pd.DatetimeIndex(d["months"]), pd.DatetimeIndex(w["months"])
km_u = km[~km.duplicated(keep=False)]; both = gm[gm.isin(wm) & gm.isin(km_u) & gm.isin(gmo)]
gi, wi, ki = gm.get_indexer(both), wm.get_indexer(both), np.array([np.nonzero(km == b)[0][0] for b in both])
from scipy.spatial import cKDTree
dist, pt = cKDTree(np.c_[d["lat"], d["lon"]]).query(np.c_[w["lat"], w["lon"]])
iy = np.abs(la[:, None] - w["lat"]).argmin(0); ix = np.abs(lo[:, None] - w["lon"]).argmin(0)
gy = np.abs(G["lat"][:, None] - w["lat"]).argmin(0); gx = np.abs(G["lon"][:, None] - w["lon"]).argmin(0); qi = gmo.get_indexer(both)
prods = {"lk_025": A[:, iy, ix][ki], "lk_1deg": box(5)[:, iy, ix][ki], "lk_3deg": box(13)[:, iy, ix][ki],
         "costg_1deg": d["tws_raw"][gi][:, pt], "own_01": d["tws_down"][gi][:, pt], "era5_soil": d["sm_fine"][gi][:, pt],
         "gldas_gws": GW[qi][:, gy, gx], "gldas_gws_1deg": box(5, GW)[qi][:, gy, gx], "gldas_gws_3deg": box(13, GW)[qi][:, gy, gx],
         "gldas_tws": G["a"][:, gb.index("TWS_tavg")][qi][:, gy, gx], "own_gws": d["gws_down"][gi][:, pt]}
use = (dist < 0.08) & d["ok"][pt] & np.all([np.isfinite(a).all(0) for a in prods.values()], 0)
W = w["gwl"][:, wi].T; mo, yr = both.month.values, both.year.values; ids = np.nonzero(use)[0]
W = W[:, ids].astype("float64"); prods = {n: a[:, ids].astype("float64") for n, a in prods.items()}; lat, lon = w["lat"][ids], w["lon"][ids]
print("wells", len(ids), "months in common", len(both))
def deseason(a):
    o = a.copy()
    for i in range(1, 13): o[mo == i] -= np.nanmean(a[mo == i], 0)
    return o
ys = [y for y in np.unique(yr) if (yr == y).sum() >= 9]
def annual(a): return np.stack([np.nanmean(a[yr == y], 0) for y in ys])
def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b); a = np.where(m, a, np.nan); b = np.where(m, b, np.nan)
    a, b = a - np.nanmean(a, 0), b - np.nanmean(b, 0); r = np.nansum(a * b, 0) / np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0))
    return np.where(m.sum(0) >= 0.6 * len(a), r, np.nan)
def blocks(deg): return (np.floor(lat / deg) * 1000 + np.floor(lon / deg)).astype(int)
def ci(x, blk, n=1000):                                                        # block bootstrap of the median
    m = np.isfinite(x); x, blk = x[m], blk[m]; u = np.unique(blk); g = [x[blk == b] for b in u]; rng = np.random.default_rng(0)
    return [round(float(q), 3) for q in np.percentile([np.median(np.concatenate([g[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(n)], [2.5, 97.5])]
b1, b3 = blocks(1), blocks(3); rep = {"wells": len(ids), "months": len(both), "annual_years": len(ys), "blocks_3deg": len(np.unique(b3))}; S = {}
for vn, f in (("monthly", lambda a: a), ("no_season", deseason), ("annual", annual)):
    wv = f(W); rep[vn] = {}
    for n, a in prods.items(): S[vn, n] = corr(wv, f(a)); rep[vn][n] = round(float(np.nanmedian(S[vn, n])), 3)
    for a, b in (("lk_025", "lk_1deg"), ("lk_025", "lk_3deg"), ("lk_025", "costg_1deg"), ("lk_025", "era5_soil"), ("own_01", "costg_1deg"),
                 ("gldas_gws", "gldas_gws_1deg"), ("gldas_gws", "gldas_gws_3deg"), ("gldas_gws", "costg_1deg"), ("gldas_gws", "lk_025"), ("gldas_gws", "era5_soil")):
        g = S[vn, a] - S[vn, b]
        rep[vn][f"{a}_minus_{b}"] = dict(median=round(float(np.nanmedian(g)), 3), ci95=ci(g, b3), better=round(float((g[np.isfinite(g)] > 0).mean()), 3))
wv = deseason(W); wv = (wv - np.nanmean(wv, 0)) / np.nanstd(wv, 0)                # local test: deviation from the block's mean
for deg, blk in ((1, b1), (3, b3)):
    for n in ("lk_025", "own_01", "era5_soil", "gldas_gws"):
        pv = deseason(prods[n]); pv = (pv - pv.mean(0)) / pv.std(0); r = np.full(len(ids), np.nan)
        for b in np.unique(blk):
            s = np.nonzero(blk == b)[0]
            if len(s) >= 5 and len(np.unique(pv[0, s])) > 1:
                r[s] = corr(wv[:, s] - np.nanmean(wv[:, s], 1, keepdims=True), pv[:, s] - pv[:, s].mean(1, keepdims=True))
        rep.setdefault(f"within_{deg}deg", {})[n] = dict(median=round(float(np.nanmedian(r)), 3), ci95=ci(r, b3))
tt = (both - both[0]).days.values / 3652.5
def trend(a):
    m = np.isfinite(a); t = np.where(m, tt[:, None], np.nan); t = t - np.nanmean(t, 0); return np.nansum(t * np.where(m, a, 0), 0) / np.nansum(t * t, 0)
wt = trend(W); rep["trend_spearman"] = {n: round(float(spearmanr(wt, trend(a)).correlation), 3) for n, a in prods.items()}
rep["trend_cm_dec"] = {n: [round(float(np.median(trend(prods[n])[(lat >= a) & (lat < b)])), 1) for a, b in ((47, 48.5), (48.5, 50.5), (50.5, 52.5), (52.5, 56))] for n in ("gldas_gws", "costg_1deg", "lk_025")}
rep["lk_vs_costg_r"] = round(float(np.median(corr(prods["lk_1deg"], prods["costg_1deg"]))), 3)
np.savez_compressed(P / "published_scores.npz", lat=lat, lon=lon, **{f"{a}__{b}": v for (a, b), v in S.items()})
json.dump(rep, open(P / "published_product.json", "w"), indent=1)
for a, b in rep.items(): print(a, b)
