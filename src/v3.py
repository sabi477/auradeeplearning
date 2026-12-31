"""v3: normal + sert hava ile eğitim, iki havada birden eşik seçimi, yeni kapalı test. Bkz. PROTOKOL.md
python src/v3.py train | select | final"""
import json, pickle, sys
import numpy as np
from config import DATA, FAILURES, MODELS, RESULTS
from advisor2 import W0, Boost, Ens, chans, cost, fit, load, margin, pick, score, stats
from evaluate2 import batches, ci, rule, run, silent, summary, total, trigger

NAMES = ("cnn", "cnn_mis", "boost_mis"); MIX = ("cnn_mis", "boost_mis")


def windows(name, y, per=4):
    h = silent(name); r = np.random.default_rng(5); k = np.concatenate([a + r.choice(n, min(n, per), replace=False) for a, n in zip(h["at"][:-1], h["len"])]); return h["w"][k], np.repeat(y[None], len(k), 0)


def train():
    a, b, v = load("train"), load("trainh"), load("val"); last = b["seed"] >= b["seed"].min() // 10000 * 10000 + 850       # sert havanın son 150 tohumu erken durdurma için
    assert not (set(a["seed"]) | set(b["seed"])) & set(v["seed"]); hy = a["y"][a["fail"] == 0].mean(0); hb = b["y"][(b["fail"] == 0) & ~last].mean(0)
    P = [(a["x"], a["y"]), (b["x"][~last], b["y"][~last]), windows("train_healthy", hy), windows("trainh_healthy", hb)]; X, Y = (np.concatenate(q) for q in zip(*P)); xv, yv = np.concatenate([v["x"], b["x"][last]]), np.concatenate([v["y"], b["y"][last]])
    print("eğitim", [len(p[0]) for p in P], "erken durdurma", len(xv), flush=True)
    m = Boost(X, Y, True); (MODELS / "v3_boost_mis.pkl").write_bytes(pickle.dumps(m)); print("boost", flush=True)
    for n, sh in (("cnn_mis", 0), ("cnn_mis_shuffled", 1)):
        y = Y[np.random.default_rng(1).permutation(len(Y))] if sh else Y; st = stats(chans(X, True)); Ens([fit(X, y, xv, yv, st, True, s) for s in range(1 if sh else 3)], st, True).save("v3_" + n); print(n, flush=True)


def model(n):
    if n == "mix": q = [model(k) for k in MIX]; return lambda x: sum(f(x) for f in q) / len(q)
    return pickle.loads((MODELS / f"v3_{n}.pkl").read_bytes()) if n[0] == "b" else Ens.load("v3_" + n)


NORM, HARD = ("val", "val_healthy"), ("valh", "valh_healthy")


def crit(d, g, k):
    """Sağlam her uçuşta, hareket tek başına olsaydı öneriyi tetikleyen en yüksek eşik."""
    out = []
    for i in np.where(d["fail"] == 0)[0]:
        q = g[d["at"][i]:d["at"][i + 1]]; out.append(np.min([q[j:len(q) - k + 1 + j] for j in range(k)], 0).max(0) if len(q) >= k else np.full(6, -1e3))
    return np.array(out)


def needless(D, hs): return sum(sum(h[i] is not None for i in np.where(d["fail"] == 0)[0]) for d, h in zip(D, hs)) / sum((d["fail"] == 0).sum() for d in D)


def choose(cands, capn, caph, tag):
    """cands: (ayar, d -> kontrol başına hareket, k). Sınırları aşanlar elenir, iki havadaki ortalama puanı en iyi olan seçilir."""
    N, H = [silent(n) for n in NORM], [silent(n) for n in HARD]; best = None
    for c, f, k in cands:
        hn, hh = [trigger(d, f(n), k) for d, n in zip(N, NORM)], [trigger(d, f(n), k) for d, n in zip(H, HARD)]; a, b = needless(N, hn), needless(H, hh)
        if a > capn or b > caph: continue
        s = summary(N[0], run("val", N[0], hn[0]), hn[0]); t = summary(H[0], run("valh", H[0], hh[0]), hh[0]); z = (s["cost"] + t["cost"]) / 2
        if best is None or z < best["z"]: best = dict(c, k=k, z=z, needless=[a, b], val=s, valh=t); print(tag, json.dumps(best), flush=True)
    return best


def select():
    R = {}
    for n in ("mix", "cnn_mis", "boost_mis"):
        f = model(n); Q = {p: batches(f, silent(p)["w"]) for p in NORM + HARD}; C = []
        for k in (1, 2, 3, 4):
            g = {p: (lambda c: c[:, :1] - c)(cost(q)) for p, q in Q.items()}; cn, ch = (np.concatenate([crit(silent(p), g[p], k) for p in S]) for S in (NORM, HARD))
            for sh in (.003, .006, .012, .02):
                m = np.maximum(np.maximum(np.quantile(cn, 1 - sh, 0), np.quantile(ch, 1 - 3 * sh, 0)), 0); m[0] = 0
                C.append((dict(m=m.tolist()), lambda p, m=m, Q=Q: pick(Q[p], m), k))
        R[n] = choose(C, .05, .12, n)
    W = {p: silent(p)["w"] for p in NORM + HARD}
    R["rule"] = choose([(dict(a=float(a), b=b, c=c), lambda p, a=a, b=b, c=c: rule(W[p], a, b, c), k) for k in (1, 3) for b in (5., 10.) for c in (300., 1e9) for a in np.arange(20, 100, 4.)], .05, .12, "kural")
    json.dump(R, open(RESULTS / "v3_select.json", "w"), indent=1)


def final():
    lock = RESULTS / "v3_final.json"; assert not lock.exists(), "test3 zaten açıldı"
    S = json.load(open(RESULTS / "v3_select.json")); R = dict(setting=S)
    main = min((n for n in S if n != "rule" and S[n]), key=lambda n: S[n]["z"]); R["main"] = main      # val'de en iyi olan; test buna göre seçilmez
    for part in ("test3", "shift3"):
        d = silent(part); t0 = total(d["y"], [None] * len(d["y"])); R[part] = {}; T = {}
        for n, c in S.items():
            if c is None: continue
            ch = rule(d["w"], c["a"], c["b"], c["c"]) if n == "rule" else pick(batches(model(n), d["w"]), c["m"]); h = trigger(d, ch, c["k"]); y = run(part, d, h); T[n] = total(y, h)
            R[part][n] = dict(summary(d, y, h), gain=ci(t0 - T[n]), by_failure={f: dict(n=int(w.sum()), lost=int(y[w, 0].sum()), base_lost=int(d["y"][w, 0].sum()), cost=float(T[n][w].mean()), cont=float(t0[w].mean()), advice=np.bincount([h[j][1] if h[j] else 0 for j in np.where(w)[0]], minlength=6).tolist()) for i, f in enumerate(FAILURES) for w in [d["fail"] == i]})
        if "rule" in T: R[part]["main_vs_rule"] = ci(T["rule"] - T[main])
    o, v = load("test3"), load("val"); f, g = model(main), Ens.load("v3_cnn_mis_shuffled"); q, m = f(o["x"]), S[main]["m"]; R["moment"] = score(pick(q, m), o); R["shuffled"] = score(pick(g(o["x"]), margin(g(v["x"]), v["fail"])), o)
    R["weights"] = {f"{k}x{u}": score(pick(q, m, W0 | {k: W0[k] * u}), o, W0 | {k: W0[k] * u}) for k in W0 for u in (.5, 2.)}
    json.dump(R, open(lock, "w"), indent=1); print("bitti")


if __name__ == "__main__": dict(train=train, select=select, final=final)[sys.argv[1]]()
