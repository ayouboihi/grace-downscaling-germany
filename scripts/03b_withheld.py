"""Can the model guess GRACE where GRACE is hidden, better than plain interpolation can?
Hidden cells are left out of both the training and the residual correction (idea: Khadiri et al. 2026).
  single  one 1-degree cell hidden, its neighbours known (9 folds, hidden cells are never adjacent)
  block   a whole 3 x 3 degree block hidden (about one GRACE footprint)
Compared: inverse-distance interpolation of GRACE | model alone | model + interpolated residual.
Run: ./run.sh scripts/03b_withheld.py"""
import json, time, numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
P = Path(__file__).resolve().parents[1] / "data/proc"; z = np.load(P / "coarse.npz"); X, y, lat, lon = z["X"], z["y"], z["lat"], z["lon"]
T, C, K = X.shape; i, j = np.floor(lat).astype(int), np.floor(lon).astype(int)
bi, bj = (i - 44) // 3, (j - 2) // 3
folds = {"single": (i % 3) * 3 + j % 3, "block": (bi % 3) * 3 + bj % 3}
def idw(field, tr, te, k=8):
    dd = np.hypot(lat[te][:, None] - lat[tr], (lon[te][:, None] - lon[tr]) * np.cos(np.radians(50.5))); nn = np.argsort(dd, 1)[:, :k]
    w = 1 / np.take_along_axis(dd, nn, 1) ** 2; w /= w.sum(1, keepdims=True); return (field[:, tr][:, nn] * w).sum(-1)
de = (lat > 47) & (lat < 55) & (lon > 6) & (lon < 15); rep = {}
for name, f in folds.items():
    out = {k: np.full((T, C), np.nan) for k in ("interpolation", "model", "model_residual")}; t0 = time.time()
    for b in np.unique(f):
        te, tr = np.nonzero(f == b)[0], np.nonzero(f != b)[0]
        m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        m.fit(X[:, tr].reshape(-1, K), y[:, tr].ravel()); p = m.predict(X.reshape(-1, K)).reshape(T, C)
        out["interpolation"][:, te] = idw(y, tr, te); out["model"][:, te] = p[:, te]; out["model_residual"][:, te] = p[:, te] + idw(y - p, tr, te)
    rep[name] = {}
    for k, o in out.items():
        e = o - y; r2 = lambda s: 1 - (e[:, s] ** 2).sum() / ((y[:, s] - y[:, s].mean()) ** 2).sum()
        rep[name][k] = dict(r2_all=round(float(r2(np.ones(C, bool))), 3), r2_germany=round(float(r2(de)), 3), rmse_germany_cm=round(float(np.sqrt((e[:, de] ** 2).mean())), 2))
    print(name, round(time.time() - t0), "s", json.dumps(rep[name]), flush=True)
rep["cells"] = C; rep["cells_germany"] = int(de.sum()); json.dump(rep, open(P / "withheld.json", "w"), indent=1)
