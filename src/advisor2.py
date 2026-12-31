"""Danışman v2. Her pilot hareketinin SONUCUNU (kayıp olasılığı, hız/irtifa hatası, süre) öğrenir, en iyi hareketi önerir.
Arıza adı modele verilmez.   python src/advisor2.py train"""
import json, pickle, sys
import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
from config import CHANNELS, DATA, MODELS, RESULTS
from models import CNN
from simulate import ACTIONS

A = len(ACTIONS); C = {c: i for i, c in enumerate(CHANNELS)}
W0 = dict(loss=100., speed=20., alt=20., minute=2.); EFFORT = np.array([0, 2, 2, 4, 8, 3.], np.float32)


def cost(y, w=W0): return w["loss"] * y[..., 0] + w["speed"] * y[..., 1] + w["alt"] * y[..., 2] + w["minute"] * y[..., 3] + EFFORT


def load(n): return dict(np.load(DATA / f"v2_{n}.npz"))


def mismatch(x):
    """Göstergedeki hız - yer hızından beklenen hız (rüzgâr dahil). Fizikten türetilmiş ek girdi, kural değil."""
    return x[..., C["cas_kt"]] - x[..., C["gs_kt"]] * np.sqrt(np.clip(1 - 6.8756e-6 * x[..., 0], .1, 1) ** 4.2559)


def chans(x, extra): return np.concatenate([x, mismatch(x)[..., None]], -1) if extra else x


def stats(x):
    f = x.reshape(-1, x.shape[-1]); d = (x - x[:, -1:]).reshape(-1, x.shape[-1]); return f.mean(0), f.std(0) + 1e-3, d.std(0) + 1e-3


def view(x, st, extra):
    x = chans(x, extra); mu, sd, rd = st
    return torch.tensor(np.concatenate([(x - mu) / sd, np.clip((x - x[:, -1:]) / rd, -8, 8)], -1), dtype=torch.float32)


class Net(nn.Module):
    def __init__(self, c):
        super().__init__(); self.enc = CNN(2 * c); self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(self.enc.out, 96), nn.ReLU(), nn.Dropout(.2), nn.Linear(96, A * 4))

    def forward(self, x): return self.head(self.enc(x)).view(-1, A, 4)


def lossf(o, y):
    t = y[..., 1:] * torch.tensor([1., 1., .1])
    return nn.functional.binary_cross_entropy_with_logits(o[..., 0], y[..., 0]) + 2 * nn.functional.smooth_l1_loss(o[..., 1:], t, beta=.1)


def outcomes(o):
    q = o.numpy().copy(); q[..., 0] = 1 / (1 + np.exp(-q[..., 0])); q[..., 1:3] = q[..., 1:3].clip(0, 1); q[..., 3] = (q[..., 3] * 10).clip(0); return q


def fit(x, y, xv, yv, st, extra, seed, epochs=60):
    torch.manual_seed(seed); z, zv, y, yv = view(x, st, extra), view(xv, st, extra), torch.tensor(y), torch.tensor(yv)
    n = Net(z.shape[-1] // 2); o = torch.optim.AdamW(n.parameters(), 1.5e-3, weight_decay=2e-2); best, keep, bad = 1e9, None, 0
    for ep in range(epochs):
        n.train()
        for b in torch.randperm(len(z)).split(64): l = lossf(n(z[b]), y[b]); o.zero_grad(); l.backward(); o.step()
        n.eval()
        with torch.no_grad(): v = float(lossf(n(zv), yv))
        if v < best: best, keep, bad = v, {k: t.clone() for k, t in n.state_dict().items()}, 0
        else: bad += 1
        if bad > 10: break
    n.load_state_dict(keep); return n.eval()


class Ens:
    def __init__(self, nets, st, extra): self.nets, self.st, self.extra = nets, st, extra
    def __call__(self, x):
        with torch.no_grad(): z = view(x, self.st, self.extra); return np.mean([outcomes(n(z)) for n in self.nets], 0)
    def save(self, name): torch.save(dict(state=[n.state_dict() for n in self.nets], st=self.st, extra=self.extra), MODELS / f"{name}.pt")
    @staticmethod
    def load(name):
        k = torch.load(MODELS / f"{name}.pt", weights_only=False); N = []
        for s in k["state"]: n = Net(len(CHANNELS) + k["extra"]); n.load_state_dict(s); N.append(n.eval())
        return Ens(N, k["st"], k["extra"])


def tab(x, extra):
    x = chans(x, extra); w = x[:, -30:]; return np.concatenate([w[:, -10:].mean(1), w.std(1), x[:, -10:].mean(1) - x[:, :10].mean(1)], 1)


class Boost:
    def __init__(self, x, y, extra):
        X = tab(x, extra); self.extra = extra; self.m = []
        for a in range(A):
            for k in range(4):
                t = y[:, a, k]
                self.m.append(float(t[0]) if (t == t[0]).all() else (HC(max_iter=150, learning_rate=.05, random_state=0).fit(X, t > .5) if k == 0 else HR(max_iter=200, learning_rate=.05, random_state=0).fit(X, t)))
    def __call__(self, x):
        X = tab(x, self.extra); q = [np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1] if hasattr(m, "classes_") else m.predict(X) for m in self.m]
        return np.stack(q, 1).reshape(len(X), A, 4)


def pick(q, m, w=W0):
    """m: tek eşik ya da hareket başına eşik. Beklenen kazancı kendi eşiğini aşan hareketlerden en ucuzu, yoksa "devam et"."""
    c = cost(q, w); ok = c[:, :1] - c > np.asarray(m, float); ok[:, 0] = True; c = np.where(ok, c, 1e9); c[:, 0] = np.where(ok[:, 1:].any(1), 1e9, c[:, 0]); return c.argmin(1)


def margin(q, fail, cap=.03):
    g = fail == 0; return float(next(m for m in np.arange(0, 100, .5) if (pick(q, m)[g] != 0).mean() <= cap))


def score(ch, d, w=W0):
    c = cost(d["y"], w); i = np.arange(len(c)); dead = d["y"][..., 0]; b = dead[:, 0] > 0; can = b & (dead.min(1) == 0); g = d["fail"] == 0
    return dict(n=len(c), cost=float(c[i, ch].mean()), best=float(c.min(1).mean()), cont=float(c[:, 0].mean()), near=float((c[i, ch] - c.min(1) <= 3).mean()),
                base_loss=int(b.sum()), avoidable=int(can.sum()), saved=int((can & (dead[i, ch] == 0)).sum()), harmed=int((~b & (dead[i, ch] > 0)).sum()), needless=float((ch[g] != 0).mean()))


def train():
    tr, va = load("train"), load("val"); assert not set(tr["seed"]) & set(va["seed"]); R = {}
    # ek sağlam pencereler: sağlam uçuşta hareketlerin ortalama (küçük) etkisi hedef alınır
    h = dict(np.load(DATA / "cl_train_healthy.npz")); r = np.random.default_rng(5); at = np.cumsum(h["len"]) - h["len"]
    k = np.concatenate([a + r.choice(n, min(n, 4), replace=False) for a, n in zip(at, h["len"])]); hy = tr["y"][tr["fail"] == 0].mean(0)
    X, Y = np.concatenate([tr["x"], h["w"][k]]), np.concatenate([tr["y"], np.repeat(hy[None], len(k), 0)]); print("eğitim penceresi", len(tr["x"]), "+", len(k))
    for name in ("cnn", "cnn_mis", "cnn_mis_shuffled", "boost_mis"):
        e = "_mis" in name; y = Y
        if "shuffled" in name: y = y[np.random.default_rng(1).permutation(len(y))]
        if name[0] == "b": f = Boost(X, y, e); (MODELS / f"v2_{name}.pkl").write_bytes(pickle.dumps(f))
        else: st = stats(chans(X, e)); f = Ens([fit(X, y, va["x"], va["y"], st, e, s) for s in range(3)], st, e); f.save("v2_" + name)
        q = f(va["x"]); m = margin(q, va["fail"]); R[name] = dict(margin=m, **score(pick(q, m), va)); print(name, {k: round(v, 3) for k, v in R[name].items()}, flush=True)
    json.dump(R, open(RESULTS / "v2_val.json", "w"), indent=1)


if __name__ == "__main__": train()
