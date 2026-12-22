"""Figures for the well-supervised part. Run: ./run.sh scripts/14_figures_wells.py"""
import json, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = R / "data/proc"; F = R / "figures"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"; S1, S2, S3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.dpi": 150})
def clean(ax, g="y"): ax.grid(axis=g, color=GRID, lw=.8); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]; ax.tick_params(length=0)
# 5: what each input adds
J = json.load(open(P / "supervised.json")); rows = [("grace alone", "GRACE alone"), ("lk alone", "Li & Kusche alone"), ("local weather", "Model: local weather"), ("local weather + aquifer", "Model: + aquifer, soil, terrain"), ("+ GRACE", "Model: + GRACE"), ("+ all satellites + ERA5", "Model: + all satellites, ERA5-Land")]
fig, A = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True); y = np.arange(len(rows))[::-1]
for ax, k, t in zip(A, ("r", "within_1deg"), ("Match with unseen wells", "Differences inside a 1° cell")):
    v = [J[a][k] for a, _ in rows]; ax.barh(y, v, .55, color=["#b9bec7"] * 2 + [S1] * 4); [ax.text(max(x, 0) + .012, q, f"{abs(x) if abs(x) < .006 else x:.2f}".replace("0.01", "0.00"), va="center", fontsize=9) for x, q in zip(v, y)]
    clean(ax, "x"); ax.set_title(t, loc="left", fontsize=10); ax.set_xlabel("median correlation"); ax.set_xlim(0, .9 if k == "r" else .4)
A[0].set_yticks(y, [b for _, b in rows]); fig.suptitle("Learning from wells makes the downscaling work", x=.02, ha="left", fontsize=11.5); fig.tight_layout(); fig.savefig(F / "f5_supervised_gain.png"); plt.close()
# 6: skill against area size
J = json.load(open(P / "scale.json")); L = ["single well", "0.5 deg", "1 deg", "2 deg", "3 deg", "Germany"]; T = ["one well", "0.5°\n~45 km", "1°\n~90 km", "2°\n~180 km", "3°\n~270 km", "Germany"]
fig, ax = plt.subplots(figsize=(8.2, 4))
for k, lab, c in (("model, weather + satellites", "model, weather + satellites", S1), ("Li & Kusche", "Li & Kusche 0.25°", S2), ("GRACE (COST-G)", "GRACE 1° (COST-G)", S3)):
    v = [J[l][k][0] for l in L]; ax.plot(range(6), v, "-o", color=c, lw=2, ms=7, mec="white", label=lab)
ax.set_xticks(range(6), T); ax.set_ylim(.55, 1); clean(ax); ax.set_ylabel("median correlation, 2013–2022"); ax.set_xlabel("area over which wells and product are averaged"); ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.suptitle("The larger the area, the better satellites track groundwater", x=.02, ha="left", fontsize=11.5); fig.tight_layout(); fig.savefig(F / "f6_skill_by_scale.png"); plt.close()
# 7: maps
Z = np.load(P / "maps.npz"); m = pd.DatetimeIndex(Z["months"]); de = gpd.read_file(R / "docs/data/states.geojson"); la, lo = Z["lat"], Z["lon"]
cm = LinearSegmentedColormap.from_list("d", ["#a32024", "#ec7a72", "#f1f1f1", "#7fb2ee", "#1b5cad"]); fig, A = plt.subplots(1, 4, figsize=(10, 3.9))
gy, gx = np.round(np.arange(la.min(), la.max() + .05, .1), 1), np.round(np.arange(lo.min(), lo.max() + .05, .1), 1); iy, ix = np.round((la - gy[0]) * 10).astype(int), np.round((lo - gx[0]) * 10).astype(int)
for ax, d in zip(A, ("2003-08", "2011-01", "2019-09", "2022-09")):
    g = np.full((len(gy), len(gx)), np.nan); g[iy, ix] = Z["out"][m == d + "-01"][0]; im = ax.pcolormesh(gx, gy, g, cmap=cm, vmin=-2.5, vmax=2.5, shading="nearest"); de.boundary.plot(ax=ax, color="white", lw=.5); ax.set_aspect(1.6); ax.axis("off"); ax.set_title(pd.Timestamp(d).strftime("%B %Y"), fontsize=10)
fig.suptitle("Groundwater level compared with 2003–2012", x=.02, ha="left", fontsize=11.5); fig.subplots_adjust(left=.01, right=.99, top=.86, bottom=.2, wspace=.03)
cb = fig.colorbar(im, cax=fig.add_axes([.35, .15, .3, .03]), orientation="horizontal"); cb.outline.set_visible(False); cb.set_label("standard deviations (red: lower than usual)", color=INK2, fontsize=9); fig.savefig(F / "f7_maps.png"); plt.close(); print("ok")
