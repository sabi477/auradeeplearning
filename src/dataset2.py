"""Karar verisi v2: dengeli arızalar, ayrık uçuşlar, değişen otopilot. Bkz. PROTOKOL.md
python src/dataset2.py train 1500"""
import sys, multiprocessing as mp
import numpy as np
from config import DATA, FAILURES
import simulate as S

BASE = dict(train=600000, val=700000, test=800000, shift=900000, trainh=630000, valh=730000, test3=840000, shift3=930000)
MODE = dict(shift=True, shift3=True, trainh="hard", valh="hard")
MIX = [0, 0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 0]          # 12'lik döngü: %25 sağlam, hız arızası 2 kat, diğerleri eşit
Y = ("dead", "bad_v", "bad_h", "minutes")


def failure(i): return FAILURES[MIX[i % len(MIX)]]


def scenario(j):
    name, i = j; seed = BASE[name] + i; react = float(np.random.default_rng(seed + 7).uniform(10, 240))
    r = S.fly(seed, MODE.get(name, False), "all", react, failure(i), True)
    if isinstance(r, tuple) or r[0][1]["sec"] < 60: return None          # karar anından önce bitti
    I = [q[1] for q in r]; f = FAILURES.index(I[0]["fail"])
    y = np.array([[float(q["dead"]), q["bad_v"], q["bad_h"], q["minutes"] * (f > 0)] for q in I], np.float32)
    return r[0][0][-60:], y, f, I[0]["phase"], seed, react


if __name__ == "__main__":
    import pickle
    name, n = sys.argv[1], int(sys.argv[2]); part = DATA / "parts"; part.mkdir(exist_ok=True); R = []      # 100'lük parçalar: kesilirse kaldığı yerden sürer
    with mp.get_context("spawn").Pool(mp.cpu_count(), S._quiet) as P:
        for k in range(0, n, 100):
            f = part / f"{name}_{k}.pkl"
            if not f.exists(): t = f.with_suffix(".tmp"); t.write_bytes(pickle.dumps(P.map(scenario, [(name, i) for i in range(k, min(k + 100, n))], chunksize=2))); t.rename(f)
            R += pickle.loads(f.read_bytes())
    ok = [r for r in R if r]; x, y, f, p, s, re = (np.array(v) for v in zip(*ok))
    np.savez_compressed(DATA / f"v2_{name}.npz", x=x, y=y, fail=f, phase=p, seed=s, react=re, asked=n); print(name, "kullanılan", len(ok), "/", n, flush=True)
