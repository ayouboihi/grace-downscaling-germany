"""Figures for the README. Run: ./run.sh scripts/05_figures.py"""
import json, numpy as np, pandas as pd, geopandas as gpd, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = R / "data/proc"; F = R / "figures"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"; S1, S2, S3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.dpi": 150})
V = json.load(open(P / "validation.json"))
# ---- 1: median correlation with wells ----
rows = [("tws_raw", "GRACE, 1° cell (no downscaling)"), ("tws_bil", "GRACE, smoothly interpolated"),
        ("tws_down", "GRACE, downscaled to 0.1°"), ("sm", "ERA5-Land soil water only (no GRACE)"),
        ("down", "Groundwater = downscaled − soil − snow")]
views = [("monthly", "monthly", S1), ("no_season", "without seasonal cycle", S2), ("annual", "annual means", S3)]
fig, ax = plt.subplots(figsize=(8.2, 3.9)); y = np.arange(len(rows))[::-1]
for j, (vk, lab, c) in enumerate(views):
    x = [V[vk][k] for k, _ in rows]
    ax.scatter(x, y + (1 - j) * 0.22, s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3, label=lab)
ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y, [r[1] for r in rows]); ax.set_xlim(-0.45, 0.8)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]
ax.tick_params(axis="y", length=0); ax.set_xlabel("median correlation with the well levels (3,204 wells, 2002–2022)")
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.suptitle("Downscaled GRACE matches the wells no better than the 1° cell", x=0.02, ha="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(F / "f1_correlation_with_wells.png"); plt.close()
# ---- 2: trend maps ----
d = np.load(P / "downscaled.npz"); w = np.load(P / "wells_monthly.npz", allow_pickle=True)
de = gpd.read_file("C:/Users/mon pc/Desktop/groundwater-drought-germany/data/processed/de_states.geojson").to_crs(4326)
g = xr.open_dataset(P / "grace.nc").tws.sel(time=slice("2003-01", "2022-12"))
tt = ((g.time - g.time[0]).dt.days / 3652.5).values
def slope(a, t):
    m = np.isfinite(a); t = np.where(m, t[:, None], np.nan); a = np.where(m, a, np.nan)
    tm, am = np.nanmean(t, 0), np.nanmean(a, 0)
    return np.nansum((t - tm) * (a - am), 0) / np.nansum((t - tm) ** 2, 0), m.sum(0)
gs, _ = slope(g.values.reshape(len(tt), -1), tt); gs = gs.reshape(g.shape[1:])
wm = pd.DatetimeIndex(w["months"]); s = (wm >= "2003-01-01"); wt = ((wm[s] - wm[s][0]).days / 3652.5).values
ws, n = slope(w["gwl"][:, s].T, wt); ws = np.where(n >= 120, ws * 100, np.nan)                     # cm per decade
cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f4a3a3", "#efefef", "#84b9f3", "#1b64be"])
fig, axs = plt.subplots(1, 2, figsize=(9.4, 5.6))
lim = 8; norm = TwoSlopeNorm(0, -lim, lim)
im = axs[0].pcolormesh(g.lon, g.lat, gs, cmap=cmap, norm=norm, shading="nearest")
axs[0].set_title("GRACE water storage trend, 1° cells\n(cm water per decade)", fontsize=10, loc="left")
lim2 = 30; o = np.argsort(np.abs(np.nan_to_num(ws)))
sc = axs[1].scatter(w["lon"][o], w["lat"][o], c=ws[o], s=7, cmap=cmap, norm=TwoSlopeNorm(0, -lim2, lim2), linewidths=0)
axs[1].set_title("Well level trend, 3,207 wells\n(cm per decade)", fontsize=10, loc="left")
for a, m_, lab in ((axs[0], im, "cm water / decade"), (axs[1], sc, "cm / decade")):
    de.boundary.plot(ax=a, color=INK2, lw=0.5); a.set_xlim(5.6, 15.3); a.set_ylim(47.2, 55.2); a.set_aspect(1 / np.cos(np.radians(51)))
    a.set_xticks([]); a.set_yticks([]); [a.spines[k].set_visible(False) for k in a.spines]
    cb = fig.colorbar(m_, ax=a, orientation="horizontal", fraction=0.04, pad=0.03, extend="both"); cb.outline.set_visible(False); cb.set_label(lab, color=INK2)
fig.suptitle("2003–2022: GRACE loses most water towards the Alps; the wells show no such south-north gradient", x=0.02, ha="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(F / "f2_trends_grace_vs_wells.png"); plt.close()
# ---- 3: gain per well ----
sc_ = np.load(P / "well_scores.npz"); a, b = sc_["no_season__tws_down"], sc_["no_season__tws_bil"]; m = np.isfinite(a) & np.isfinite(b); gain = a[m] - b[m]
fig, ax = plt.subplots(figsize=(7.4, 3.3))
ax.hist(gain, bins=np.arange(-0.15, 0.151, 0.01), color=S1, edgecolor="white", linewidth=1)
ax.axvline(0, color=INK, lw=1); ax.axvline(np.median(gain), color=INK2, lw=1, ls="--")
ax.set_xlim(-0.15, 0.15); ax.text(-0.145, ax.get_ylim()[1] * 0.9, f"median change {np.median(gain):+.3f}", ha="left", color=INK2, fontsize=9)
ax.set_xlabel("change in correlation with the well, downscaled minus interpolated GRACE (no seasonal cycle)"); ax.set_ylabel("wells")
[ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title(f"Better at {np.mean(gain > 0) * 100:.0f} % of wells, worse at {np.mean(gain < 0) * 100:.0f} %", loc="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(F / "f3_gain_per_well.png"); plt.close(); print("figures ok")
# ---- 4: does the added detail help? both products (needs 06_published_product.py) ----
Q = json.load(open(P / "published_product.json"))["no_season"]
rows = [("own_01_minus_costg_1deg", "This project, 0.1°\nminus the 1° GRACE cell"), ("lk_025_minus_lk_1deg", "Li & Kusche, 0.25°\nminus its own 1° average"),
        ("lk_025_minus_lk_3deg", "Li & Kusche, 0.25°\nminus its own 3° average"),
        ("gldas_gws_minus_gldas_gws_1deg", "GLDAS-2.2 groundwater, 0.25°\nminus its own 1° average"), ("gldas_gws_minus_gldas_gws_3deg", "GLDAS-2.2 groundwater, 0.25°\nminus its own 3° average")]
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for i, (k, lab) in enumerate(rows):
    q = Q[k]; ax.plot(q["ci95"], [-i, -i], color=S1, lw=2, solid_capstyle="round"); ax.scatter(q["median"], -i, s=60, color=S1, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(0.031, -i, f"{q['median'] + 0.0:+.3f}   better at {q['better'] * 100:.0f} % of wells", va="center", color=INK, fontsize=9)
ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks([-i for i in range(len(rows))], [r[1] for r in rows]); ax.set_xlim(-0.03, 0.062); ax.set_ylim(-len(rows) + 0.5, 0.5)
ax.set_xticks([-0.02, 0, 0.02]); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
[ax.spines[s].set_visible(False) for s in ("top", "right", "left")]; ax.set_xlabel("median change in correlation with the wells, no seasonal cycle (line: 95 % interval)")
fig.suptitle("The added detail barely changes the match with the wells", x=0.02, ha="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(F / "f4_added_detail.png"); plt.close(); print("f4 ok")
