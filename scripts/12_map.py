"""Monthly groundwater maps for Germany at 0.1 degree, Feb 2003 - Dec 2022: base model + kriged well residuals.
Uncertainty is measured, not assumed: test error against kriging variance, from wells predicted without their neighbours within d km.
Run: ./run.sh scripts/12_map.py"""
import json, base64, geopandas as gpd
from gw import *
q = np.load(P / "base_satellites.npz"); par = json.load(open(P / "kriging.json"))["params"]["satellites"]; tr, mt, Z = q["tr"], pd.DatetimeIndex(q["months"]), q["Z"]; te = ~tr; xy = KM(q["lat"], q["lon"])
F, t, gla, glo = grid_inputs(); ti = t.get_indexer(mt); ref = np.asarray((t >= "2003") & (t <= TRAIN_END)); ks = [k for k in F if k not in SAT] + list(SAT)
de = gpd.read_file("C:/Users/mon pc/Desktop/groundwater-drought-germany/data/processed/de_states.geojson").to_crs(4326); pts = gpd.GeoSeries(gpd.points_from_xy(glo, gla), crs=4326); inside = np.nonzero(pts.within(de.buffer(0).union_all()).values)[0]
_, pt = cKDTree(KM(gla, glo)).query(xy); Zf = {k: zscore(F[k], ref)[ti] for k in ks}; S = season(mt, len(gla)); full = lambda c: np.stack([Zf[k][:, c] for k in ks] + [s[:, c] for s in S], -1)
X = full(pt)[tr].reshape(-1, len(ks) + 2); y = Z[tr].ravel(); s = np.random.default_rng(1).choice(len(y), 150000, replace=False); m = model().fit(X[s], y[s])
G = full(inside); base = m.predict(G.reshape(-1, G.shape[-1])).reshape(len(mt), -1); gxy = KM(gla[inside], glo[inside]); e, var = krige(gxy, xy, np.clip(Z - q["p"], -CAP, CAP), *par); out = base + e
# measured error for each level of kriging variance
V, E = [], []
for d in (0.5, 5, 10, 20, 40, 80):
    k, v = krige(xy, xy, np.clip((Z - q["p"])[te], -CAP, CAP), *par, dmin=d); p = q["p"][te] + k; V.append(v); E.append(((p - Z[te]) ** 2).mean(0)); rr = r(p, Z[te]); print(f"buffer {d} km: rmse {np.sqrt(E[-1].mean()):.2f} sigma, median r {np.nanmedian(rr):.3f}, sign right {(np.sign(p) == np.sign(Z[te])).mean():.0%}")
V, E = np.concatenate(V), np.concatenate(E); edge = np.quantile(V, np.linspace(0, 1, 9)); mid = [V[(V >= a) & (V <= b)].mean() for a, b in zip(edge[:-1], edge[1:])]; er = [np.sqrt(np.median(E[(V >= a) & (V <= b)])) for a, b in zip(edge[:-1], edge[1:])]
u = np.interp(var, mid, np.maximum.accumulate(er)); nd = cKDTree(xy).query(gxy)[0]; print("error bins", np.round(mid, 2), np.round(er, 2)); print("map pixels", len(inside), "median distance to a well", nd.mean().round(1), "km; within 10 km", (nd < 10).mean().round(2), "within 25 km", (nd < 25).mean().round(2))
assert np.isfinite(out).all(); b64 = lambda a: base64.b64encode(a.tobytes()).decode(); D = R / "docs/data"; D.mkdir(parents=True, exist_ok=True)
json.dump(dict(months=[str(x)[:7] for x in mt], lat=[round(float(x), 2) for x in gla[inside]], lon=[round(float(x), 2) for x in glo[inside]], v=b64(np.clip(np.round(out * 40), -127, 127).astype("int8")), scale=40,
     err=b64(np.clip(np.round(u * 100), 0, 255).astype("uint8")), dist=b64(np.clip(np.round(nd), 0, 255).astype("uint8"))), open(D / "groundwater.json", "w"), separators=(",", ":"))
gpd.GeoDataFrame(geometry=de.simplify(.01), crs=4326).to_file(D / "states.geojson", driver="GeoJSON", COORDINATE_PRECISION=3)
np.savez_compressed(P / "maps.npz", out=out.astype("float32"), base=base.astype("float32"), months=mt.values, lat=gla[inside], lon=glo[inside], err=u, dist=nd)
for a in ("2003-08", "2011-01", "2018-10", "2019-09", "2022-09"): print(a, "mean", out[mt == a + "-01"].mean().round(2), "share below -1:", (out[mt == a + "-01"] < -1).mean().round(2))
print((D / "groundwater.json").stat().st_size // 1024, "KB")
