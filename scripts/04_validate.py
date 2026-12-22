"""Check every product against the 3,207 wells (2002-2022). The wells are never used in training.
Products at the well's 0.1-degree point:
  raw    GRACE groundwater storage of the 1-degree cell (no downscaling)
  bil    GRACE bilinearly interpolated to 0.1 deg (smooth, no new information)
  model  the ERA5-Land model alone (no GRACE residual)
  down   the downscaled product (model + GRACE residual)
  sm     ERA5-Land soil water anomaly alone (no GRACE at all)
Scores per well: Pearson r of monthly series, r of anomalies from the monthly mean (no seasonal cycle),
and r of annual means. Plus the sub-cell test: within one 1-degree cell, does the product rank which wells
deviate from the cell's average?  Run: ./run.sh scripts/04_validate.py"""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
R = Path(__file__).resolve().parents[1]; P = R / "data/proc"
d = np.load(P / "downscaled.npz"); w = np.load(P / "wells_monthly.npz", allow_pickle=True)
gm = pd.DatetimeIndex(d["months"]); wm = pd.DatetimeIndex(w["months"])
both = gm[gm.isin(wm)]; gi, wi = gm.get_indexer(both), wm.get_indexer(both)
from scipy.spatial import cKDTree
tree = cKDTree(np.c_[d["lat"], d["lon"]]); dist, pt = tree.query(np.c_[w["lat"], w["lon"]])
use = (dist < 0.08) & d["ok"][pt]
W = w["gwl"][:, wi].T                                                                    # months x wells
prods = {k: d[f"gws_{k}"][gi][:, pt] for k in ("raw", "bil", "model", "down")}
prods["sm"] = d["sm_fine"][gi][:, pt]
for k in ("raw", "bil", "down"): prods["tws_" + k] = d[f"tws_{k}"][gi][:, pt]
prods["store"] = d["store_fine"][gi][:, pt]
mo = both.month.values; yr = both.year.values
def deseason(a):
    out = a.copy()
    for m in range(1, 13): s = mo == m; out[s] = a[s] - np.nanmean(a[s], 0)
    return out
def annual(a):
    ys = np.unique(yr); out = np.full((len(ys), a.shape[1]), np.nan)
    for i, y in enumerate(ys):
        s = yr == y; n = np.isfinite(a[s]).sum(0); out[i] = np.where(n >= 9, np.nanmean(a[s], 0), np.nan)
    return out
def corr(a, b, minn):
    m = np.isfinite(a) & np.isfinite(b); n = m.sum(0)
    a = np.where(m, a, np.nan); b = np.where(m, b, np.nan)
    a = a - np.nanmean(a, 0); b = b - np.nanmean(b, 0)
    r = np.nansum(a * b, 0) / np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0))
    return np.where(n >= minn, r, np.nan)
views = {"monthly": (lambda a: a, 120), "no_season": (deseason, 120), "annual": (annual, 12)}
S = {}; rep = {"n_wells": int(use.sum()), "n_months": len(both)}
for vn, (f, minn) in views.items():
    wv = f(W)
    for k, a in prods.items():
        r = corr(wv, f(a), minn); r[~use] = np.nan; S[(vn, k)] = r
    rep[vn] = {k: round(float(np.nanmedian(S[(vn, k)])), 3) for k in prods}
    for base in ("raw", "bil"):
        a, b = S[(vn, "down")], S[(vn, base)]; m = np.isfinite(a) & np.isfinite(b)
        rep[vn][f"down_better_than_{base}_share"] = round(float((a[m] > b[m]).mean()), 3)
        rep[vn][f"median_gain_vs_{base}"] = round(float(np.median(a[m] - b[m])), 3)
        rep[vn][f"wilcoxon_p_vs_{base}"] = float(f"{wilcoxon(a[m], b[m]).pvalue:.2g}")
    # cell-block bootstrap of the median gain vs bilinear (wells in one 1-degree cell move together)
    cellid = (np.floor(w["lat"]) * 100 + np.floor(w["lon"])).astype(int)
    a, b = S[(vn, "down")], S[(vn, "bil")]; m = np.isfinite(a) & np.isfinite(b); g = a[m] - b[m]; cid = cellid[m]
    uc = np.unique(cid); idx = {c: np.nonzero(cid == c)[0] for c in uc}; rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        pick = rng.choice(uc, len(uc)); bs.append(np.median(np.concatenate([g[idx[c]] for c in pick])))
    rep[vn]["gain_vs_bil_95ci"] = [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])]
# ---- sub-cell test: deviations of each well from its cell mean (no seasonal cycle) ----
cellid = (np.floor(w["lat"]) * 100 + np.floor(w["lon"])).astype(int)
wv = deseason(W); sub = {k: [] for k in prods}; ncell = 0
for c in np.unique(cellid[use]):
    s = np.nonzero((cellid == c) & use)[0]
    if len(s) < 5: continue
    ncell += 1
    z = (wv[:, s] - np.nanmean(wv[:, s], 0)) / np.nanstd(wv[:, s], 0)                  # standardised wells
    dz = z - np.nanmean(z, 1, keepdims=True)                                           # deviation from cell mean
    for k, a in prods.items():
        pa = deseason(a)[:, s]; pz = (pa - np.nanmean(pa, 0)) / (np.nanstd(pa, 0) + 1e-9)
        dp = pz - np.nanmean(pz, 1, keepdims=True)
        sub[k].extend(corr(dz, dp, 120).tolist())
rep["subcell"] = {"cells": ncell, **{k: round(float(np.nanmedian(v)), 3) for k, v in sub.items() if k != "raw"}}
rep["subcell"]["down_positive_share"] = round(float(np.nanmean(np.array(sub["down"]) > 0)), 3)
# ---- by state (no seasonal cycle) ----
st = w["state"]; rows = []
for s in np.unique(st):
    m = (st == s) & use
    rows.append(dict(state=s, wells=int(m.sum()), **{k: round(float(np.nanmedian(S[("no_season", k)][m])), 3) for k in prods}))
rep["by_state"] = rows
np.savez_compressed(P / "well_scores.npz", **{f"{a}__{b}": v for (a, b), v in S.items()}, lon=w["lon"], lat=w["lat"], use=use)
json.dump(rep, open(P / "validation.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "by_state"}, indent=1))
# ---- trend pattern: do wells that fall faster sit where the product falls faster? (2003-2022, linear trends) ----
t = (both - both[0]).days.values / 365.25; sel = (both >= "2003-01-01")
def trend(a):
    a = a[sel]; tt = t[sel][:, None]; m = np.isfinite(a); n = m.sum(0)
    tm = np.nansum(np.where(m, tt, 0), 0) / np.maximum(n, 1); am = np.nanmean(a, 0)
    b = np.nansum(np.where(m, (tt - tm) * (a - am), 0), 0) / np.nansum(np.where(m, (tt - tm) ** 2, 0), 0)
    return np.where(n >= 120, b, np.nan)
from scipy.stats import spearmanr
wt = trend(W); tr = {}
for k, a in prods.items():
    pt_ = trend(a); m = use & np.isfinite(wt) & np.isfinite(pt_)
    rho_all = spearmanr(wt[m], pt_[m]).correlation
    dw = wt - pd.Series(wt).groupby(cellid).transform("mean").values; dp = pt_ - pd.Series(pt_).groupby(cellid).transform("mean").values
    many = pd.Series(cellid).map(pd.Series(cellid[m]).value_counts()).fillna(0).values >= 5
    mm = m & many; rho_in = spearmanr(dw[mm], dp[mm]).correlation
    mn = m & (w["lat"] > 50.5)                                                   # far from the Alps (glacier-loss leakage)
    tr[k] = dict(all=round(float(rho_all), 3), within_cell=round(float(rho_in), 3), north_of_50_5=round(float(spearmanr(wt[mn], pt_[mn]).correlation), 3))
rep["trend_pattern_spearman"] = tr
json.dump(rep, open(P / "validation.json", "w"), indent=1); print("trend pattern", json.dumps(tr))
# ---- the same comparison for total water storage (the downscaled product itself) ----
cellid = (np.floor(w["lat"]) * 100 + np.floor(w["lon"])).astype(int); rng = np.random.default_rng(1)
for vn in views:
    for base in ("tws_raw", "tws_bil"):
        a, b = S[(vn, "tws_down")], S[(vn, base)]; m = np.isfinite(a) & np.isfinite(b); g = a[m] - b[m]; cid = cellid[m]
        uc = np.unique(cid); idx = {c: np.nonzero(cid == c)[0] for c in uc}
        bs = [np.median(np.concatenate([g[idx[c]] for c in rng.choice(uc, len(uc))])) for _ in range(1000)]
        rep[vn][f"tws_down_vs_{base}"] = dict(better_share=round(float((g > 0).mean()), 3), median_gain=round(float(np.median(g)), 3),
                                               ci95=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])])
json.dump(rep, open(P / "validation.json", "w"), indent=1)
print({vn: {k: rep[vn][k] for k in rep[vn] if k.startswith("tws_down_vs")} for vn in views})
