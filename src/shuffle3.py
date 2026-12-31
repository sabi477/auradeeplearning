"""7. ölçüt neden kaldı? Karıştırma kontrolünü farklı karıştırmalarla ve erken durdurma verisi de karıştırılarak tekrarlar. Modeli/eşiği değiştirmez."""
import json
import numpy as np
import v3
from advisor2 import Ens, chans, cost, fit, load, margin, pick, score, stats
from config import RESULTS
a, b, v, o = load("train"), load("trainh"), load("val"), load("test3"); last = b["seed"] >= 630850
hy = a["y"][a["fail"] == 0].mean(0); hb = b["y"][(b["fail"] == 0) & ~last].mean(0)
P = [(a["x"], a["y"]), (b["x"][~last], b["y"][~last]), v3.windows("train_healthy", hy), v3.windows("trainh_healthy", hb)]; X, Y = (np.concatenate(q) for q in zip(*P)); xv, yv = np.concatenate([v["x"], b["x"][last]]), np.concatenate([v["y"], b["y"][last]]); st = stats(chans(X, True)); R = {}
def report(n, g):
    m = margin(g(v["x"]), v["fail"]); q = g(o["x"]); ch = pick(q, m); c = cost(q); s = score(ch, o); w = o["fail"]
    R[n] = dict(s, margin=m, gain_healthy=float((c[:, 0] - c.min(1))[w == 0].mean()), gain_pitot=float((c[:, 0] - c.min(1))[w == 4].mean()), dead_continue_pitot=float(q[w == 4, 0, 0].mean()), dead_continue_healthy=float(q[w == 0, 0, 0].mean())); print(n, {k: round(z, 3) for k, z in R[n].items()}, flush=True)
report("gerçek (cnn_mis)", v3.model("cnn_mis")); report("karışık (protokoldeki)", Ens.load("v3_cnn_mis_shuffled"))
print("ortalama kayıp/hareket (eğitim)", Y[..., 0].mean(0).round(3))
for s in (2, 3, 4):
    r = np.random.default_rng(s); report(f"karışık {s} (val de karışık)", Ens([fit(X, Y[r.permutation(len(Y))], xv, yv[r.permutation(len(yv))], st, True, s)], st, True))
json.dump(R, open(RESULTS / "v3_shuffle.json", "w"), indent=1, ensure_ascii=False)
