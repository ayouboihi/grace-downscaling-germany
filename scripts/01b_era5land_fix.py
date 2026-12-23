"""Correct values for the months in which the ERA5-Land monthly means are wrong (Sept 2022 to Feb 2024, summed variables only; known ECMWF issue).
As ECMWF advises: product "monthly averaged reanalysis by hour of day", 00:00, which holds the total of the day before. Aug 2022 and Mar 2024 are loaded only to check.
https://forum.ecmwf.int/t/issue-affecting-era5-land-monthly-averaged-reanalysis-for-the-period-september-2022-to-february-2024/2370
Run: ./run.sh scripts/01b_era5land_fix.py"""
import cdsapi
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "data/raw/era5l_fix"; OUT.mkdir(parents=True, exist_ok=True)
for y, months in ((2022, range(8, 13)), (2023, range(1, 13)), (2024, range(1, 4))):
    f = OUT / f"fix_{y}.nc"
    if f.exists(): print(y, "cached"); continue
    cdsapi.Client(quiet=True).retrieve("reanalysis-era5-land-monthly-means", {
        "product_type": ["monthly_averaged_reanalysis_by_hour_of_day"], "variable": ["total_precipitation", "total_evaporation", "runoff", "potential_evaporation"],
        "year": [str(y)], "month": [f"{m:02d}" for m in months], "time": ["00:00"], "area": [57, 2, 44, 20], "data_format": "netcdf", "download_format": "unarchived"}, str(f) + ".part")
    Path(str(f) + ".part").rename(f); print(y, f"ok {f.stat().st_size/1e6:.1f} MB", flush=True)
