"""Download ERA5-Land monthly means (0.1 deg) for Central Europe, 2002-2026, one file per year.
Needs a CDS key in ~/.cdsapirc. Run: ./run.sh scripts/01_era5land.py [first_year last_year]"""
import sys, cdsapi
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
OUT = Path(__file__).resolve().parents[1] / "data/raw/era5l"
VARS = ["total_precipitation", "2m_temperature", "total_evaporation", "runoff", "snow_depth_water_equivalent",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3",
        "volumetric_soil_water_layer_4", "potential_evaporation"]
AREA = [57, 2, 44, 20]           # N, W, S, E  (Central Europe, wider than Germany so the 1-degree model sees more variety)
def get(y):
    f = OUT / f"era5l_{y}.nc"
    if f.exists() and f.stat().st_size > 1e6: return f"{y} cached"
    months = [f"{m:02d}" for m in range(1, 13)] if y < 2026 else [f"{m:02d}" for m in range(1, 12)]
    cdsapi.Client(quiet=True).retrieve("reanalysis-era5-land-monthly-means", {
        "product_type": ["monthly_averaged_reanalysis"], "variable": VARS, "year": [str(y)], "month": months,
        "time": ["00:00"], "area": AREA, "data_format": "netcdf", "download_format": "unarchived"}, str(f) + ".part")
    Path(str(f) + ".part").rename(f); return f"{y} ok {f.stat().st_size/1e6:.0f} MB"
a = sys.argv[1:] or ["2001", "2026"]
import time
for y in range(int(a[0]), int(a[1]) + 1):          # the CDS allows few queued jobs: one request at a time
    for tries in range(5):
        try: print(get(y), flush=True); break
        except Exception as ex: print(y, "retry", tries, str(ex)[-120:], flush=True); time.sleep(60)
