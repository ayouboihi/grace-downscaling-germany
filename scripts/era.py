"""ERA5-Land months 2001-2026 with the wrong summed variables of Sept 2022 to Feb 2024 replaced (see 01b_era5land_fix.py)."""
import numpy as np, xarray as xr
from pathlib import Path
RAW = Path(__file__).resolve().parents[1] / "data/raw"
def load(fix=True):
    e = xr.open_mfdataset(sorted((RAW / "era5l").glob("era5l_*.nc")), combine="by_coords").rename(valid_time="time").sortby("time")
    if not fix: return e
    f = correct().sel(time=slice("2022-09", "2024-02")); assert f.sizes["time"] == 18, "run 01b_era5land_fix.py first"
    e = e[[v for v in e.data_vars]].load(); i = e.indexes["time"].get_indexer(f.indexes["time"]); assert (i >= 0).all()
    for v in f.data_vars: a = e[v].values.copy(); a[i] = f[v].values; e[v] = (e[v].dims, a, e[v].attrs)
    return e
def correct():
    f = xr.concat([xr.open_dataset(p)[["tp", "e", "ro", "pev"]].drop_vars(["number", "expver"], errors="ignore") for p in sorted((RAW / "era5l_fix").glob("fix_*.nc"))], "valid_time").rename(valid_time="time").sortby("time")
    f = f.assign_coords(time=f.indexes["time"].to_period("M").to_timestamp()); assert f.indexes["time"].is_unique; return f.transpose("time", "latitude", "longitude")
if __name__ == "__main__":                                                          # check: good months must agree, bad months must not
    f, e = correct(), load(False); w = np.cos(np.deg2rad(e.latitude))
    assert np.allclose(f.latitude, e.latitude) and np.allclose(f.longitude, e.longitude)
    for t in f.time.values:
        o = [f"{v} {float(e[v].sel(time=t).weighted(w).mean()) / float(f[v].sel(time=t).weighted(w).mean()):.2f} (r {np.corrcoef(*(np.stack([e[v].sel(time=t).values.ravel(), f[v].sel(time=t).values.ravel()])[:, np.isfinite(f[v].sel(time=t).values.ravel())]))[0, 1]:.3f})" for v in f.data_vars]
        print(str(t)[:7], "file / correct:", " ".join(o))
    d = f.time.dt.days_in_month; g = f.tp.sel(latitude=slice(54.8, 47.6), longitude=slice(6.5, 14)) * 1000 * d; print("box around Germany, rain 2023:", round(float(g.sel(time="2023").sum("time", min_count=12).weighted(w).mean())), "mm")
