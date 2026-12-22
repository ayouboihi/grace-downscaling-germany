"""Downscale GRACE TWS anomalies from 1 deg to 0.1 deg with ERA5-Land.

1. ERA5-Land features on the 0.1 deg grid (anomalies from each point's 2003-2022 mean).
2. The same features averaged to the 1-degree GRACE cells; a model learns GRACE TWS from them.
   The model settings are fixed in advance (never tuned on the wells used later for validation).
3. The model is applied on the 0.1 deg grid; the residual GRACE - model (per 1-degree cell) is added back
   by bilinear interpolation, then a small offset per cell makes the fine field average exactly to GRACE.
4. Groundwater storage GWS = TWS - soil water (0-289 cm) - snow, all from ERA5-Land at the same scale.
Run: ./run.sh scripts/03_downscale.py"""
import json, numpy as np, pandas as pd, xarray as xr
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
R = Path(__file__).resolve().parents[1]; P = R / "data/proc"
BASE = ("2003-01", "2022-12")

# ---------- ERA5-Land on the fine grid ----------
e = xr.open_mfdataset(sorted((R / "data/raw/era5l").glob("era5l_*.nc")), combine="by_coords").rename(valid_time="time").load()
e = e.sortby("time"); months = pd.DatetimeIndex(e.time.values)
lat, lon = e.latitude.values, e.longitude.values
land = np.isfinite(e.swvl1.isel(time=0).values) & (lat[:, None] < 57) & (lon[None, :] < 20)
iy, ix = np.nonzero(land); N = len(iy); print("land points", N, "months", len(months), months[0].date(), months[-1].date())
def v(name): return e[name].values[:, iy, ix].astype("float32")            # time x points
sm = (v("swvl1") * 7 + v("swvl2") * 21 + v("swvl3") * 72 + v("swvl4") * 189)   # cm of water, 0-289 cm
swe = v("sd") * 100; dpm = months.days_in_month.values[:, None]
tp, ev, ro, pev = (v(k) * 1000 * dpm for k in ("tp", "e", "ro", "pev"))         # mm per month (daily mean x days)
t2m = v("t2m") - 273.15
bmask = (months >= BASE[0]) & (months <= pd.Timestamp(BASE[1]) + pd.offsets.MonthEnd())
def anom(a): return a - a[bmask].mean(0)
def lag(a, k): out = np.empty_like(a); out[k:] = a[:-k]; out[:k] = a[0]; return out
def csum(a, k):
    c = np.cumsum(a, 0, dtype="float64"); out = c.copy(); out[k:] = c[k:] - c[:-k]; return out.astype("float32")
pe = tp + ev                                                                       # precipitation minus evaporation
F = {"sm": anom(sm), "swe": anom(swe), "sm_l1": anom(lag(sm, 1)), "sm_l3": anom(lag(sm, 3)), "sm_l6": anom(lag(sm, 6)),
     "tp": anom(tp), "et": anom(ev), "pet": anom(pev), "ro": anom(ro), "t2m": anom(t2m),
     "pe3": anom(csum(pe, 3)), "pe6": anom(csum(pe, 6)), "pe12": anom(csum(pe, 12)), "pe24": anom(csum(pe, 24)), "pe48": anom(csum(pe, 48)),
     "ro12": anom(csum(ro, 12))}
names = list(F) + ["msin", "mcos"]
mo = months.month.values; msin, mcos = np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)

# ---------- GRACE and the 1-degree cells ----------
g = xr.open_dataset(P / "grace.nc"); glat, glon = g.lat.values, g.lon.values          # descending lat
gm = pd.DatetimeIndex(g.time.values); keep = gm.isin(months); g = g.isel(time=np.nonzero(keep)[0]); gm = gm[keep]
ti = months.get_indexer(gm)                                                            # GRACE month -> ERA5 index
cy = np.floor(lat[iy]) + 0.5; cx = np.floor(lon[ix]) + 0.5
ok = np.isin(cy, glat) & np.isin(cx, glon)
cell = np.full(N, -1); cell[ok] = np.searchsorted(-glat, -cy[ok]) * len(glon) + np.searchsorted(glon, cx[ok])
C = len(glat) * len(glon); cnt = np.bincount(cell[ok], minlength=C)
landfrac = cnt / 100.0
def agg(a):                                                                            # time x points -> time x cells
    out = np.zeros((a.shape[0], C), "float64")
    for t in range(a.shape[0]): out[t] = np.bincount(cell[ok], a[t, ok], minlength=C)
    return out / np.maximum(cnt, 1)
tws = g.tws.values.reshape(len(gm), C)
gb = (gm >= BASE[0]) & (gm <= pd.Timestamp(BASE[1]) + pd.offsets.MonthEnd())
tws = tws - np.nanmean(tws[gb], 0)
train_cells = np.nonzero((landfrac >= 0.5) & np.isfinite(tws).all(0))[0]
print("GRACE months", len(gm), "| training cells", len(train_cells))

Xc = np.stack([agg(F[k])[ti][:, train_cells] for k in F] +
              [np.repeat(msin[ti][:, None], len(train_cells), 1), np.repeat(mcos[ti][:, None], len(train_cells), 1)], -1)
yc = tws[:, train_cells]; Tn, Cn, Fn = Xc.shape
X2, y2 = Xc.reshape(-1, Fn), yc.reshape(-1)
np.savez_compressed(P / "coarse.npz", X=Xc.astype("float32"), y=yc, lat=glat[train_cells // len(glon)], lon=glon[train_cells % len(glon)])
tt = np.repeat(np.arange(Tn), Cn); cc = np.tile(train_cells, Tn)
def hgb(): return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)

# ---------- checks at the GRACE scale ----------
rep = {}
te = gm[tt] >= "2019-01-01"                                                           # unseen years
for nm, mk in (("hgb", hgb), ("linear", LinearRegression)):
    m = mk().fit(X2[~te], y2[~te]); rep[f"{nm}_r2_test_2019on"] = round(r2_score(y2[te], m.predict(X2[te])), 3)
cx_c = glon[train_cells % len(glon)]; blocks = np.digitize(cx_c, [6, 10, 14])          # 4 west-east blocks
pred = np.empty_like(y2)
for b in range(4):
    tr = blocks[np.searchsorted(train_cells, cc)] != b
    pred[~tr] = hgb().fit(X2[tr], y2[tr]).predict(X2[~tr])
rep["hgb_r2_spatial_blocks"] = round(r2_score(y2, pred), 3)
rep["sm_swe_only_r2"] = round(r2_score(y2, LinearRegression().fit(X2[:, :2], y2).predict(X2[:, :2])), 3)
print(rep)

# ---------- apply on the fine grid ----------
model = hgb().fit(X2, y2)
fine = np.empty((len(gm), N), "float32")
for j, t in enumerate(ti):
    Xf = np.stack([F[k][t] for k in F] + [np.full(N, msin[t]), np.full(N, mcos[t])], -1)
    fine[j] = model.predict(Xf)
res = tws - agg(fine)                                                                 # per cell, per month
res = np.where(np.isfinite(res), res, 0).reshape(len(gm), len(glat), len(glon))
pts = np.c_[lat[iy], lon[ix]]
def interp(field):                                                                    # cells -> fine points, bilinear
    f = RegularGridInterpolator((glat[::-1], glon), field[::-1], bounds_error=False, fill_value=None)
    return f(pts).astype("float32")
down = fine + np.stack([interp(res[j]) for j in range(len(gm))])
rep["mass_error_before_offset_cm"] = round(float(np.nanmean(np.abs(agg(down)[:, train_cells] - tws[:, train_cells]))), 3)
off = tws - agg(down); off = np.where(np.isfinite(off), off, 0)                       # exact mass offset per cell and month
down[:, ok] += off[:, cell[ok]].astype("float32")
twsc = np.where(np.isfinite(tws), tws, 0).reshape(len(gm), len(glat), len(glon))
bil = np.stack([interp(twsc[j]) for j in range(len(gm))])                              # plain interpolation of GRACE
store_f = (F["sm"] + F["swe"])[ti]
store_c = agg(F["sm"] + F["swe"])[ti]
store_c_pts = store_c[:, np.where(ok, cell, 0)]
store_bil = np.stack([interp(store_c[j].reshape(len(glat), len(glon))) for j in range(len(gm))])
raw_pts = tws[:, np.where(ok, cell, 0)]
out = dict(months=gm.values, lat=lat[iy], lon=lon[ix], ok=ok,
           tws_down=down, gws_down=down - store_f, tws_model=fine, gws_model=fine - store_f,
           tws_bil=bil, gws_bil=bil - store_bil, tws_raw=raw_pts.astype("float32"), gws_raw=(raw_pts - store_c_pts).astype("float32"),
           store_fine=store_f, sm_fine=F["sm"][ti])
np.savez_compressed(P / "downscaled.npz", **out)
mass = np.nanmean(np.abs(agg(down)[:, train_cells] - tws[:, train_cells]))
rep["mass_error_cm"] = round(float(mass), 5)
imp = dict(zip(names, np.round(np.corrcoef(np.c_[X2, y2].T)[-1, :-1], 3)))
rep["corr_with_grace"] = imp
json.dump(rep, open(P / "downscale_report.json", "w"), indent=1); print("mass error", rep["mass_error_cm"], "cm"); print("saved")
