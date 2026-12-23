"""A second use: continue a well whose measurements stop in 2012. The well's own history (to 2012) teaches how it follows weather,
satellites and other wells; 2013-2022 is predicted without its own values. Ridge regression per well, penalty chosen inside the training years.
Run: ./run.sh scripts/17_continue_wells.py main|nosat"""
import json
src = (__import__("pathlib").Path(__file__).parent / "08_supervised.py").read_text(encoding="utf-8"); exec(src[:src.index("sets = {")].replace("__file__", repr(__file__)))
from gw import KM; from concurrent.futures import ThreadPoolExecutor
te = ~tr; I = np.nonzero(ok)[0]; xy = KM(lat, lon)[I]; Yo = Y[:, I].astype("float64"); D, J = cKDTree(xy).query(xy, k=600); S1 = [a[:, I].astype("float64") for a in loc.values()] + [a[:, I].astype("float64") for a in season]; S2 = [a[:, I].astype("float64") for a in {**sat, **era}.values()]
Yc = np.clip(Yo, -4, 4); cv = np.array_split(np.nonzero(tr)[0], 5); lam = np.logspace(0, 4, 13)
def ridge(X):                                                                    # dual form, penalty by blocked cross-validation over training years
    i = np.nonzero(tr)[0]; m, s = X[i].mean(0), X[i].std(0) + 1e-9; X = (X - m) / s; K = X @ X[i].T; pos = {q: n for n, q in enumerate(i)}
    def go(y):
        err = np.zeros(len(lam))
        for h in cv:
            t_ = np.setdiff1d(i, h); a = [pos[q] for q in t_]; w, U = np.linalg.eigh(K[np.ix_(t_, a)]); c = U.T @ y[t_]
            err += [((K[np.ix_(h, a)] @ (U @ (c / (w + l))) - y[h]) ** 2).sum() for l in lam]
        return K[te] @ np.linalg.solve(K[i] + lam[err.argmin()] * np.eye(len(i)), y[i])
    return go
def run(kind, dmin):
    def one(n):
        F_ = []
        if "w" in kind: F_ += [a[:, n] for a in S1]
        if "s" in kind: F_ += [a[:, n] for a in S2]
        if "n" in kind: j = J[n][D[n] >= dmin][:40]; F_ += list(Yc[:, j].T)
        return ridge(np.stack(F_, 1))(Yo[:, n])
    with ThreadPoolExecutor(2) as ex: p = np.stack(list(ex.map(one, range(len(I)))), 1)
    a = r(p, Yo[te]); nse = 1 - ((p - Yo[te]) ** 2).sum(0) / ((Yo[te] - Yo[te].mean(0)) ** 2).sum(0); return p, dict(r=round(float(np.median(a)), 3), ns=round(float(np.median(r(des(p), des(Yo[te])))), 3), nse=round(float(np.median(nse)), 2), over09=round(float((a >= .9).mean()), 2), over095=round(float((a >= .95).mean()), 2))
rep = {}; keep = {}
def nearest(dmin):                                                               # simple reference: the best single other well of the training years
    out = np.empty((te.sum(), len(I)))
    for n in range(len(I)): j = J[n][D[n] >= dmin][:40]; k = ((Yc[tr][:, j] - Yc[tr][:, [n]]) ** 2).mean(0).argmin(); out[:, n] = Yo[te][:, j[k]]
    return out
import sys
part = sys.argv[1] if len(sys.argv) > 1 else "main"
V = dict(main=(("weather", "w", 0), ("weather + satellites", "ws", 0), ("+ wells >= 0.5 km", "wsn", .5), ("+ wells >= 5 km", "wsn", 5), ("+ wells >= 20 km", "wsn", 20)), nosat=(("no satellites, wells >= 0.5 km", "wn", .5), ("no satellites, wells >= 20 km", "wn", 20)))[part]
for lab, kind, dm in V: keep[lab], rep[lab] = run(kind, dm); print(lab, rep[lab], flush=True)
if part == "main":
    for dm in (.5, 20): a = r(nearest(dm), Yo[te]); rep[f"best single well >= {dm} km"] = dict(r=round(float(np.median(a)), 3), over09=round(float((a >= .9).mean()), 2)); print(dm, rep[f"best single well >= {dm} km"])
json.dump(rep, open(P / f"continue_{part}.json", "w"), indent=1); np.savez_compressed(P / f"continue_{part}.npz", y=Yo[te], I=I, months=both[te].values, lat=lat[I], lon=lon[I], blk=blk[I], names=np.array(list(keep)), **{str(i): v for i, v in enumerate(keep.values())})
