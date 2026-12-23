"""GRACE (1 deg, Central Europe) and monthly well levels (GEMS-GER, 3,207 wells) from the groundwater project.
Run: ./run.sh scripts/02_inputs.py"""
import numpy as np, pandas as pd, xarray as xr
from pathlib import Path
R = Path(__file__).resolve().parents[1]; G = Path(__file__).resolve().parents[2] / Path("groundwater-drought-germany/data")
ds = xr.open_dataset(G / "raw/GRAVIS-3_COSTG_0200_TWS_GRID_GFZ_0001.nc")
print("tws units:", ds.tws.attrs.get("units"), "| leakage units:", ds.leakage.attrs.get("units"))
g = ds[["tws", "std_tws", "leakage"]].sel(lat=slice(56.5, 44.5), lon=slice(2.5, 19.5)).load()
g["time"] = g.time.dt.floor("D").values.astype("datetime64[M]").astype("datetime64[ns]")      # month start
g = g.groupby("time").mean()                                                                    # rare double months
g.to_netcdf(R / "data/proc/grace.nc"); print("grace", dict(g.sizes), str(g.time.values[0])[:7], str(g.time.values[-1])[:7])
w = np.load(G / "processed/wells.npz", allow_pickle=True); st = pd.read_csv(G / "processed/static.csv")
assert (st.MW_ID.values == w["ids"]).all()
lv = np.where(w["flag"], w["gwl"], np.nan)                                       # observed weeks only
df = pd.DataFrame(lv.T, index=pd.DatetimeIndex(w["dates"]))
m = df.resample("MS").mean().where(df.notna().resample("MS").sum() >= 2)          # >= 2 observed weeks per month
m = m.loc["2002-01":"2022-12"]
np.savez_compressed(R / "data/proc/wells_monthly.npz", gwl=m.values.T.astype("float32"), months=m.index.values,
                    ids=w["ids"], lon=st.lon.values, lat=st.lat.values, state=st.state.values.astype(str))
print("wells", m.shape[1], "months", m.shape[0], "obs share", round(float(np.isfinite(m.values).mean()), 3))
