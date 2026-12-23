"""Scores of the final models on unseen regions and years, with block-bootstrap intervals, and figure 8. Run: ./run.sh scripts/18_final_scores.py"""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gw import *
b = np.load(P / "m_base.npz"); ok = b["ok"]; o = b["y"][:, ok]; blk = b["blk"][ok]; la, lo = b["lat"][ok], b["lon"][ok]; mt = pd.DatetimeIndex(b["months"]); rng = np.random.default_rng(0)
S = {n: [np.load(f) for f in sorted(P.glob(f"lstm_{n}_*.npy"))] for n in ("nosat", "sat", "don")}; print({k: len(v) for k, v in S.items()})
F, t, gla, glo = grid_inputs(); ref = np.asarray((t >= "2003") & (t <= TRAIN_END)); _, pt = cKDTree(KM(gla, glo)).query(KM(la, lo)); G = zscore(F["grace"], ref)[t.get_indexer(mt)][:, pt]
M = {"GRACE": G, "boosted trees": b["p"][:, ok], "boosted trees + distant wells": np.load(P / "m_donors.npz")["p"][:, ok], "LSTM, no satellites": np.mean(S["nosat"], 0), "LSTM": np.mean(S["sat"], 0), "LSTM + distant wells": np.mean(S["don"], 0)}
c1 = (np.floor(la) * 1000 + np.floor(lo)).astype(int); c3 = (np.floor(la / 3) * 1000 + np.floor(lo / 3)).astype(int); rep = {}; R_ = {}
def sub(p):
    q = np.full(len(la), np.nan)
    for u in np.unique(c1):
        s = np.nonzero(c1 == u)[0]
        if len(s) >= 5: q[s] = r(p[:, s] - p[:, s].mean(1, keepdims=True), o[:, s] - o[:, s].mean(1, keepdims=True))
    return q
def area(p, c, n): u = [x for x in np.unique(c) if (c == x).sum() >= n]; m = lambda a: np.stack([np.nanmean(a[:, c == x], 1) for x in u], 1); return float(np.median(r(m(p), m(o))))
def ci(d):
    k = np.isfinite(d); g = [d[k & (blk == u)] for u in np.unique(blk)]; s = [np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(1000)]; return [round(float(x), 3) for x in (np.median(d[k]), *np.percentile(s, [2.5, 97.5]), (d[k] > 0).mean())]
for n, p in M.items():
    f = np.isfinite(p).all(0); a = np.where(f, r(np.where(f, p, 0), o), np.nan); R_[n] = a; nse = 1 - ((p - o) ** 2).sum(0) / ((o - o.mean(0)) ** 2).sum(0)
    rep[n] = dict(r=round(float(np.nanmedian(a)), 3), no_season=round(float(np.nanmedian(r(deseason(p, mt), deseason(o, mt)))), 3), over08=round(float((a > .8).mean()), 2), nse=round(float(np.nanmedian(nse)), 2), inside_1deg=round(float(np.nanmedian(sub(p))), 2), area_1deg=round(area(p, c1, 10), 2), area_3deg=round(area(p, c3, 30), 2), germany=round(float(np.corrcoef(np.nanmean(p, 1), o.mean(1))[0, 1]), 2)); print(n, rep[n])
for a, c in (("LSTM", "GRACE"), ("LSTM", "boosted trees"), ("LSTM", "LSTM, no satellites"), ("LSTM + distant wells", "LSTM"), ("LSTM + distant wells", "GRACE")): rep[f"{a} minus {c}"] = ci(R_[a] - R_[c]); print(a, "minus", c, rep[f"{a} minus {c}"])
print("single seeds", {k: [round(float(np.median(r(x, o))), 3) for x in v] for k, v in S.items()}); rep["seeds"] = {k: [round(float(np.median(r(x, o))), 3) for x in v] for k, v in S.items()}
C = json.load(open(P / "continue_main.json")); json.dump(rep, open(P / "final.json", "w"), indent=1)
INK2, GRID = "#6b6b6b", "#e6e6e6"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#1f1f1f", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.dpi": 150})
rows = [("GRACE alone", rep["GRACE"]["r"], "#b9bec7"), ("boosted trees", rep["boosted trees"]["r"], "#257de0"), ("LSTM", rep["LSTM"]["r"], "#257de0"), ("LSTM + distant wells", rep["LSTM + distant wells"]["r"], "#257de0"), (None, 0, ""), ("weather + satellites", C["weather + satellites"]["r"], "#f47230"), ("+ wells from 20 km", C["+ wells >= 20 km"]["r"], "#f47230"), ("+ wells from 0.5 km", C["+ wells >= 0.5 km"]["r"], "#f47230")]
fig, ax = plt.subplots(figsize=(8.4, 4.3)); y = np.arange(len(rows))[::-1]
for q, (n, v, c) in zip(y, rows):
    if n: ax.barh(q, v, .58, color=c); ax.text(v + .01, q, f"{v:.2f}", va="center", fontsize=9)
ax.set_yticks([q for q, x in zip(y, rows) if x[0]], [x[0] for x in rows if x[0]]); ax.text(0, 7.45, "Place without its own well history", fontsize=9.5, color=INK2); ax.text(0, 2.55, "Well measured until 2012, then continued by the model", fontsize=9.5, color=INK2)
ax.set_xlim(0, 1.02); ax.set_ylim(-.5, 7.9); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]; ax.tick_params(length=0); ax.set_xlabel("median correlation with the wells, 2013–2022 (never used in training)")
fig.suptitle("What is known about a place decides how good the estimate is", x=.02, ha="left", fontsize=11.5); fig.tight_layout(); fig.savefig(R / "figures/f8_two_uses.png"); plt.close()
