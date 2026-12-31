"""Tüm modelleri eğitir, val/test/shift logitlerini results/preds/ altına yazar.

python src/train.py                 # hepsi (biten koşular atlanır)
python src/train.py --only cnn_T30  # tek yapılandırma
"""
import argparse, json, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from config import MODELS, RESULTS, SEEDS
from data import Windows, load, split_flights, tabular, window_ends
from models import TwoHead

RUNS = {  # ad: (kodlayıcı, pencere, fark kanalları, faz kaybı ağırlığı, arıza kaybı ağırlığı)
    "cnn_T30": ("cnn", 30, True, 1, 1), "gru_T30": ("gru", 30, True, 1, 1), "lstm_T30": ("lstm", 30, True, 1, 1),
    "cnn_T10": ("cnn", 10, True, 1, 1), "cnn_T60": ("cnn", 60, True, 1, 1),
    "cnn_T30_norel": ("cnn", 30, False, 1, 1),
    "cnn_T30_phaseonly": ("cnn", 30, True, 1, 0), "cnn_T30_failonly": ("cnn", 30, True, 0, 1)}
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def predict(model, W, ends):
    model.eval(); P, A = [], []
    with torch.no_grad():
        for e in torch.tensor(ends, device=DEV).split(4096):
            p, a = model(W.batch(e)); P.append(p.cpu()); A.append(a.cpu())
    return torch.cat(P).numpy(), torch.cat(A).numpy()


def train_one(name, seed, d, sh, epochs):
    enc, T, rel, wp, wa = RUNS[name]; torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = split_flights(int(d["flight"].max()) + 1)
    W = Windows(d, tr, T, DEV, rel).attach(d)
    e_tr = window_ends(d, tr, T, 10); e_va, e_te = window_ends(d, va, T), window_ends(d, te, T)
    yp, ya = (torch.tensor(d[k], device=DEV, dtype=torch.long) for k in ("phase", "fail"))
    net = TwoHead(enc, rel).to(DEV); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    bs = 256; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(e_tr) // bs + 1))
    best, state, t0 = 1e9, None, time.time()
    for ep in range(epochs):
        net.train(); jitter = np.random.randint(0, 10)       # her epoch pencereler kaydırılır
        e = e_tr - jitter; e = e[np.random.permutation(len(e))]
        e = e[d["flight"][e - T + 1] == d["flight"][e]]      # uçuş sınırını aşan pencere yok
        for b in torch.tensor(e, device=DEV).split(bs):
            p, a = net(W.batch(b)); loss = wp * F.cross_entropy(p, yp[b]) + wa * F.cross_entropy(a, ya[b])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        p, a = predict(net, W, e_va)
        vl = float(wp * F.cross_entropy(torch.tensor(p), yp[e_va].cpu()) + wa * F.cross_entropy(torch.tensor(a), ya[e_va].cpu()))
        if vl < best: best, state = vl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); MODELS.mkdir(exist_ok=True)
    torch.save(dict(state=state, stats=W.stats, run=RUNS[name]), MODELS / f"{name}_s{seed}.pt")
    out = {}
    for tag, ends in (("val", e_va), ("test", e_te)): out[tag + "_p"], out[tag + "_a"] = predict(net, W, ends)
    W.attach(sh); out["shift_p"], out["shift_a"] = predict(net, W, window_ends(sh, range(int(sh["flight"].max()) + 1), T))
    np.savez_compressed(RESULTS / "preds" / f"{name}_s{seed}.npz", **out)
    print(f"{name} s{seed}: val kaybı {best:.3f}, {time.time() - t0:.0f} sn ({DEV})", flush=True)


def train_trees(d, sh):
    tr, va, te = split_flights(int(d["flight"].max()) + 1); e = window_ends(d, tr, stride=10)
    X = tabular(d, e); out = {}; t0 = time.time()
    sets = dict(val=(d, window_ends(d, va)), test=(d, window_ends(d, te)), shift=(sh, window_ends(sh, range(int(sh["flight"].max()) + 1))))
    feats = {k: tabular(*v) for k, v in sets.items()}
    for key, suf in (("phase", "p"), ("fail", "a")):
        m = HistGradientBoostingClassifier(max_iter=120, learning_rate=.1, max_leaf_nodes=31, random_state=0).fit(X, d[key][e])
        for k, f in feats.items(): out[f"{k}_{suf}"] = np.log(np.clip(m.predict_proba(f), 1e-7, 1)).astype(np.float32)
    np.savez_compressed(RESULTS / "preds" / "gbt_s0.npz", **out); print(f"gbt: {time.time() - t0:.0f} sn", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only"); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True); d, sh = load("main"), load("shift")
    have = lambda n: (RESULTS / "preds" / f"{n}.npz").exists() and not a.force
    if a.only in (None, "gbt") and not have("gbt_s0"): train_trees(d, sh)
    for n in RUNS if a.only is None else [a.only] if a.only in RUNS else []:
        for s in SEEDS:
            if not have(f"{n}_s{s}"): train_one(n, s, d, sh, a.epochs)
