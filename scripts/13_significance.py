"""Are the gains real? Block bootstrap (2 x 2 degree blocks of wells) for the main comparisons, and the sub-cell test for the map model.
Run: ./run.sh scripts/13_significance.py"""
import json
from gw import *
rng = np.random.default_rng(0)
def boot(d, b, n=2000):
    k = np.isfinite(d); d, b = d[k], b[k]; g = [d[b == u] for u in np.unique(b)]; s = [np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(n)]
    return [round(float(np.median(d)), 3)] + np.percentile(s, [2.5, 97.5]).round(3).tolist() + [round(float((d > 0).mean()), 2)]
def sub(p, o, c, nmin=5):
    out = np.full(p.shape[1], np.nan)
    for u in np.unique(c):
        s = np.nonzero(c == u)[0]
        if len(s) >= nmin: out[s] = r(p[:, s] - p[:, s].mean(1, keepdims=True), o[:, s] - o[:, s].mean(1, keepdims=True))
    return out
S = np.load(P / "supervised_scores.npz"); ok = S["ok"]; b = S["blk"][ok]; rep = {}; best = "+ all satellites + ERA5"
for a, c in ((best, "grace alone"), (best, "lk alone"), (best, "local weather + aquifer"), ("+ GRACE", "local weather + aquifer"), ("local weather + aquifer", "local weather")): rep[f"{a} minus {c}"] = boot(S[a] - S[c] if S[a].shape == b.shape else S[a][ok] - S[c][ok], b)
for n in ("grace alone", "lk alone", "local weather", "local weather + aquifer", best): rep[f"sub-cell r, {n}"] = boot(S[n + "|sub"][ok], b)
q = np.load(P / "base_satellites.npz"); w = np.load(P / "base_weather.npz"); te = ~q["tr"]; o = q["Z"][te]; c1 = (np.floor(q["lat"]) * 1000 + np.floor(q["lon"])).astype(int); bb = q["blk"]
rep["map base: satellites minus weather only"] = boot(r(q["p"][te], o) - r(w["p"][te], o), bb); K = np.load(P / "krige_cv.npz")
rep["map base sub-cell r"] = boot(sub(q["p"][te], o, c1), bb)
for d in ("0.5", "5", "10", "20"): rep[f"map with wells >= {d} km, sub-cell r"] = boot(sub(K["d" + d], o, c1), bb)
xy = KM(q["lat"], q["lon"]); par = json.load(open(P / "kriging.json"))["params"]["kriging"]
for d in (0.5, 5, 10, 20, 40, 80): rep[f"map minus plain kriging, wells >= {d} km"] = boot(r(K[f"d{d}"], o) - r(krige(xy, xy, np.clip(o, -CAP, CAP), *par, dmin=d)[0], o), bb)
for k, v in rep.items(): print(k, v)
json.dump(rep, open(P / "significance.json", "w"), indent=1)
