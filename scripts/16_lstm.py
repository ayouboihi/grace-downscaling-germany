"""Global LSTM with well attributes (as in Heudorfer et al. 2024, Ohmer & Liesch 2026), monthly, same split and folds as 08/15.
The network reads weather from 1996 on; satellites enter from 2003 (0 before). Loss only on training years and training blocks.
Variants: nosat (weather and attributes only), sat (+ satellites), don (+ wells of other regions in the same month, at least one 2-degree block away).
Run: ./run.sh scripts/16_lstm.py prep; then ENV=torchenv ./run.sh scripts/16_lstm.py nosat|sat|don <seed>"""
import sys, numpy as np; from pathlib import Path
P = Path(__file__).resolve().parents[1] / "data/proc"
if sys.argv[1] == "prep":
    import pandas as pd
    src = (Path(__file__).parent / "08_supervised.py").read_text(encoding="utf-8"); exec(src[:src.index("sets = {")].replace("__file__", repr(__file__)))
    t = pd.date_range("1996-01-01", "2022-12-01", freq="MS"); rf = np.asarray((t >= "2003") & (t < "2013")); zz = lambda a: ((a - np.nanmean(a[rf], 0)) / (np.nanstd(a[rf], 0) + 1e-9)).astype("float32")
    X = [zz(a.reindex(t).values) for a in (pr, et, sm, mon("HYRAS_tas"), wb.rolling(12, min_periods=6).mean(), wb.rolling(36, min_periods=12).mean())]; k_ = t.get_indexer(both)
    for a in list(sat.values()) + list(era.values()): q_ = np.zeros((len(t), N), "float32"); q_[k_] = a; X.append(q_)
    D = np.zeros((len(t), N), "float32"); D[k_] = 1; X.append(D); m_ = t.month.values; X += [np.repeat(f(2 * np.pi * m_ / 12)[:, None], N, 1).astype("float32") for f in (np.sin, np.cos)]
    S = []                                                                       # numeric attributes scaled, few-valued ones one-hot
    for c in stat.T:
        u = np.unique(c[np.isfinite(c)])
        if len(u) <= 12: S += [(c == v).astype("float32") for v in u]
        else: c = np.where(np.isfinite(c), c, np.nanmedian(c)); rk = pd.Series(c).rank(pct=True).values; S.append((rk * 2 - 1).astype("float32"))
    from gw import KM
    xy = KM(lat, lon); DN = np.zeros((5, len(t), N, 3), "float32")
    for b in range(5):
        for u in np.unique(blk[ok]):
            s_ = np.nonzero(ok & (blk == u))[0]; p_ = np.nonzero(ok & (fo != b) & (blk != u))[0]; d_, j = cKDTree(xy[p_]).query(xy[s_], k=60); w_ = 1 / (d_ + 20); w_ /= w_.sum(1, keepdims=True); v = np.clip(Y[:, p_][:, j], -3, 3)
            q_ = np.stack([(v * w_).sum(-1), v[:, :, :10].mean(-1), v.std(-1)], -1); DN[b][np.ix_(k_, s_)] = q_
    np.savez(P / "lstm_in.npz", DN=DN[:, :, ok], X=np.nan_to_num(np.stack(X, -1)[:, ok]), S=np.stack(S, 1)[ok], Y=Y[:, ok], k=k_, tr=tr, fo=fo[ok]); print("inputs", np.stack(X, -1).shape, len(S)); sys.exit()
import torch, time; torch.set_num_threads(2); var, sd = sys.argv[1], int(sys.argv[2]); torch.manual_seed(sd); z = np.load(P / "lstm_in.npz"); X, S, Y = (torch.tensor(z[k]) for k in ("X", "S", "Y")); k, tr, fo = z["k"], z["tr"], z["fo"]; X0 = X
if var == "nosat": X0 = X[..., [i for i in range(X.shape[-1]) if not 6 <= i <= 10]]     # columns 6-10: three satellites, ERA5-Land, data mask
if var == "don": DN = torch.tensor(z["DN"])
class Net(torch.nn.Module):
    def __init__(s, n, m, h=64): super().__init__(); s.e = torch.nn.Sequential(torch.nn.Linear(m, 16), torch.nn.Tanh(), torch.nn.Dropout(.3)); s.l = torch.nn.LSTM(n + 16, h); s.d = torch.nn.Dropout(.4); s.o = torch.nn.Linear(h, 1)
    def forward(s, x, a): return s.o(s.d(s.l(torch.cat([x, s.e(a)[None].expand(len(x), -1, -1)], -1))[0]))[..., 0]
p = np.zeros((int((~tr).sum()), X.shape[1]), "float32"); kt = torch.tensor(k[tr]); ke = torch.tensor(k[~tr]); t0 = time.time(); yt = torch.clamp(Y[torch.tensor(np.nonzero(tr)[0])], -4, 4); L = int(k[tr].max()) + 1
for f in range(5):
    X = torch.cat([X0, DN[f]], -1) if var == "don" else X0
    a = torch.tensor(np.nonzero(fo != f)[0]); e = np.nonzero(fo == f)[0]; net = Net(X.shape[-1], S.shape[1]); E = 12; op = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3); sc = torch.optim.lr_scheduler.OneCycleLR(op, 4e-3, total_steps=E * (len(a) // 128 + 1))
    for ep in range(E):
        net.train()
        for b in a[torch.randperm(len(a))].split(128): op.zero_grad(); l = ((net(X[:L, b], S[b])[kt] - yt[:, b]) ** 2).mean(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1); op.step(); sc.step()
    net.eval()
    with torch.no_grad(): p[:, e] = net(X[:, e], S[e])[ke].numpy()
    print(var, sd, "fold", f, "loss", round(float(l), 3), round(time.time() - t0), "s", flush=True)
np.save(P / f"lstm_{var}_{sd}.npy", p)
