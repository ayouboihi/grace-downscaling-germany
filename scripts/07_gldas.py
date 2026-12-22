"""GLDAS-2.2 groundwater storage (CLSM with GRACE assimilation, 0.25 deg) for Central Europe, monthly means,
from Google Earth Engine. Run: ./run.sh scripts/07_gldas.py <earth-engine-project-id>"""
import sys, ee, io, requests, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P = Path(__file__).resolve().parents[1] / "data/proc"; ee.Initialize(project=sys.argv[1])
BANDS = ["GWS_tavg", "TWS_tavg", "SoilMoist_P_tavg", "SWE_tavg"]
LON0, LAT1, NX, NY = 2.0, 57.0, 72, 52                                      # 0.25-degree grid, upper left corner
col = ee.ImageCollection("NASA/GLDAS/V022/CLSM/G025/DA1D").select(BANDS)
months = [f"{y}-{m:02d}" for y in range(2003, 2023) for m in range(1, 13) if (y, m) > (2003, 1)]
def get(ym):
    a = ee.Date(ym + "-01"); im = col.filterDate(a, a.advance(1, "month")).mean().unmask(-9999).toFloat()
    raw = ee.data.computePixels({"expression": im, "fileFormat": "NPY", "grid": {"dimensions": {"width": NX, "height": NY}, "crsCode": "EPSG:4326",
          "affineTransform": {"scaleX": .25, "shearX": 0, "translateX": LON0, "shearY": 0, "scaleY": -.25, "translateY": LAT1}}})
    z = np.load(io.BytesIO(raw)); return np.stack([z[b] for b in BANDS])
with ThreadPoolExecutor(8) as p: A = np.stack(list(p.map(get, months))).astype("float32")
A[A < -9000] = np.nan; A /= 10                                              # mm -> cm
np.savez_compressed(P / "gldas.npz", a=A, bands=BANDS, months=np.array([m + "-01" for m in months], "datetime64[ns]"),
                    lat=LAT1 - .125 - .25 * np.arange(NY), lon=LON0 + .125 + .25 * np.arange(NX))
print(A.shape, "land share", np.isfinite(A[0, 0]).mean().round(2), "medians cm", np.nanmedian(A, (0, 2, 3)).round(1))
