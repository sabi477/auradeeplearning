"""Pencereleme ve UÇUŞ BAZLI bölme (aynı uçuşun pencereleri asla iki kümeye düşmez)."""
import numpy as np, torch
from config import DATA, STRIDE, WINDOW


def load(name): return dict(np.load(DATA / f"{name}.npz"))


def split_flights(n, seed=42):
    idx = np.random.default_rng(seed).permutation(n); a, b = int(.70 * n), int(.85 * n)
    return idx[:a], idx[a:b], idx[b:]


def window_ends(d, flights, T=WINDOW, stride=STRIDE, warm=60):
    """Pencerenin SON saniyesinin indeksi. warm: tüm T değerleri aynı test anlarını görsün diye."""
    start = np.r_[0, np.flatnonzero(np.diff(d["flight"])) + 1, len(d["flight"])]
    return np.concatenate([np.arange(start[f] + warm - 1, start[f + 1], stride) for f in flights])


class Windows:
    """İki görünüm verir: (1) z-skoru, (2) pencere sonuna göre fark (küçük eğilimler görünsün)."""
    def __init__(self, d, train_flights, T, device, relative=True):
        m = np.isin(d["flight"], train_flights); x = d["x"]
        mu, sd = x[m].mean(0), x[m].std(0) + 1e-6
        ends = window_ends(d, train_flights, T, 20)
        rd = (x[ends] - x[ends - T + 1]).std(0) + 1e-3
        self.stats = dict(mu=mu, sd=sd, rd=rd); self.T, self.dev, self.rel = T, device, relative

    def attach(self, d):
        self.x = torch.tensor(d["x"], device=self.dev)
        self.mu, self.sd, self.rd = (torch.tensor(self.stats[k], device=self.dev, dtype=torch.float32) for k in ("mu", "sd", "rd"))
        self.off = torch.arange(-self.T + 1, 1, device=self.dev); return self

    def batch(self, ends):
        w = self.x[ends[:, None] + self.off]                       # (B, T, C)
        z = (w - self.mu) / self.sd
        if self.rel: z = torch.cat([z, ((w - w[:, -1:]) / self.rd).clamp(-8, 8)], -1)
        return z


def tabular(d, ends, T=WINDOW):
    """Ağaç modeli için elle özellikler: son değer, ortalama, std, min, max, eğim."""
    out = []; tt = np.arange(T) - (T - 1) / 2; den = (tt ** 2).sum()
    for i in range(0, len(ends), 20000):
        w = d["x"][ends[i:i + 20000, None] + np.arange(-T + 1, 1)]
        out.append(np.concatenate([w[:, -1], w.mean(1), w.std(1), w.min(1), w.max(1),
                                   np.einsum("btc,t->bc", w, tt) / den], 1).astype(np.float32))
    return np.concatenate(out)
