"""Uçuş boyu sınama. python src/evaluate2.py select <model>  (yalnızca val)  |  final (test + shift, BİR KEZ)"""
import json, pickle, sys
import numpy as np
from config import CHANNELS, DATA, FAILURES, MODELS, RESULTS
from advisor2 import Ens, Boost, cost, load, mismatch, pick, W0
from closedloop2 import outcome, pool, replay
from simulate import ACTIONS

C = {c: i for i, c in enumerate(CHANNELS)}


def silent(name):
    d = dict(np.load(DATA / f"cl_{name}.npz")); d["at"] = np.concatenate([[0], np.cumsum(d["len"])]); return d


def rule(w, a, b, c):
    """Elle yazılmış dikkatli pilot: hız çapraz kontrolü, motor devri farkı, depo farkı."""
    m = w[:, -20:].mean(1); mis = np.abs(mismatch(w[:, -20:]).mean(1)); o = np.zeros(len(w), int)
    o[np.abs(m[:, C["n1_l"]] - m[:, C["n1_r"]]) > b] = ACTIONS.index("land_soon"); o[np.abs(m[:, C["fuel_l_lb"]] - m[:, C["fuel_r_lb"]]) > c] = ACTIONS.index("land_soon"); o[mis > a] = ACTIONS.index("backup_speed"); return o


def trigger(d, ch, k):
    """Her uçuşta: aynı öneri k kez üst üste çıkınca verilen ilk öneri (kontrol sırası, hareket) ya da None."""
    out = []
    for s, e in zip(d["at"][:-1], d["at"][1:]):
        q = ch[s:e]; hit = None
        for t in range(k - 1, len(q)):
            if q[t] and (q[t - k + 1:t + 1] == q[t]).all(): hit = (t, int(q[t])); break
        out.append(hit)
    return out


def run(name, d, hits):
    """Öneri verilen uçuşları yeniden uçur (sonuçlar önbellekte)."""
    f = DATA / f"replay_{name}.pkl"; M = pickle.loads(f.read_bytes()) if f.exists() else {}
    J = [(name, i, *h) for i, h in enumerate(hits) if h and (i, *h) not in M]
    for j, r in zip(J, pool(replay, J) if J else []): M[j[1:]] = r
    f.write_bytes(pickle.dumps(M)); y = d["y"].copy(); w = [i for i, h in enumerate(hits) if h]
    if w: y[w] = outcome([M[(i, *hits[i])] for i in w])
    return y


def total(y, hits, w=W0): return cost(np.repeat(y[:, None], 6, 1), w)[np.arange(len(y)), [h[1] if h else 0 for h in hits]]


def summary(d, y, hits, w=W0):
    g = d["fail"] == 0; b = d["y"][:, 0] > 0; k = y[:, 0] > 0; t = total(y, hits, w); t0 = total(d["y"], [None] * len(y), w); h = np.array([x is not None for x in hits])
    return dict(n=len(y), base_loss=int(b.sum()), saved=int((b & ~k).sum()), saved_pct=float((b & ~k).sum() / b.sum()), harmed=int((~b & k).sum()), harmed_pct=float((~b & k).sum() / (~b).sum()),
                needless=float(h[g].mean()), needless_n=int(h[g].sum()), healthy=int(g.sum()), cost=float(t.mean()), cont=float(t0.mean()))


def ci(x, B=5000):
    r = np.random.default_rng(0); m = x[r.integers(0, len(x), (B, len(x)))].mean(1); return [float(x.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


def batches(f, w): return np.concatenate([f(w[i:i + 4096]) for i in range(0, len(w), 4096)])


def needless(d, hits): g = np.where(d["fail"] == 0)[0]; return np.mean([hits[i] is not None for i in g])


CAP = .05      # val'de izin verilen gereksiz öneri; test sınırı %10


def model(name):
    """cnn, cnn_mis (derin ağ) | boost_mis (ağaçlar) | mix (derin ağ + ağaç ortalaması)"""
    if name == "mix": a, b = model("cnn"), model("boost_mis"); return lambda x: (a(x) + b(x)) / 2
    f = MODELS / f"v2_{name}.pkl"
    return pickle.loads(f.read_bytes()) if name[0] == "b" else Ens.load("v2_" + name)


def healthy(): return silent("val"), silent("val_healthy")


def fa(D, chs, k):
    n = [(d["fail"] == 0) for d in D]; h = [trigger(d, c, k) for d, c in zip(D, chs)]
    return sum(sum(x is not None for x, g in zip(H, G) if g) for H, G in zip(h, n)) / sum(int(g.sum()) for g in n)


def select(name):
    """Her hareketin eşiği, sağlam val uçuşlarında (125 + 300) toplam gereksiz öneri CAP'i aşmayacak şekilde seçilir."""
    f = model(name); D = healthy(); Q = [batches(f, d["w"]) for d in D]; d, q = D[0], Q[0]; best = None
    for k in (1, 2, 3, 5):
        for share in (.004, .008, .012, .016, .024):
            m = np.zeros(6)
            for a in range(1, 6):
                lo = np.full(6, 1e6); m[a] = 1e6
                for v in np.arange(0, 100, 1.):
                    lo[a] = v
                    if fa(D, [pick(x, lo) for x in Q], k) <= share: m[a] = v; break
            r = fa(D, [pick(x, m) for x in Q], k)
            if r > CAP: continue
            h = trigger(d, pick(q, m), k); s = summary(d, run("val", d, h), h); print(name, k, share, m.tolist(), "gereksiz", round(r, 3), {a: round(b, 3) for a, b in s.items()}, flush=True)
            if best is None or s["cost"] < best["val"]["cost"]: best = dict(k=k, m=m.tolist(), needless_425=r, val=s)
    return best


def select_rule():
    """Kural da aynı gereksiz öneri sınırıyla, aynı uçuşlarda ayarlanır."""
    D = healthy(); d = D[0]; best = None
    for k in (1, 3, 5):
        for b in (3., 6., 10., 1e9):
            for c in (300., 600., 1e9):
                for a in np.arange(10, 60, 2.):
                    r = fa(D, [rule(x["w"], a, b, c) for x in D], k)
                    if r <= CAP:
                        h = trigger(d, rule(d["w"], a, b, c), k); s = summary(d, run("val", d, h), h)
                        if best is None or s["cost"] < best["val"]["cost"]: best = dict(a=float(a), b=b, c=c, k=k, needless_425=r, val=s)
                        break
    print("kural", best, flush=True); return best


if __name__ == "__main__" and sys.argv[1] == "select":
    R = dict(rule=select_rule(), **{n: select(n) for n in sys.argv[2:]}); json.dump(R, open(RESULTS / "v2_select.json", "w"), indent=1)


def final(name):
    """Test ve shift BİR KEZ açılır. Eşikler v2_select.json'dan okunur, burada hiçbir şey ayarlanmaz."""
    lock = RESULTS / f"v2_final_{name}.json"; assert not lock.exists(), "Test zaten açıldı; yeniden ayar için yeni test seti gerekir."
    S = json.load(open(RESULTS / "v2_select.json")); c, r = S[name], S["rule"]; f = model(name); R = dict(model=name, setting=c, rule_setting=r)
    for part in ("test", "shift"):
        d = silent(part); h = trigger(d, pick(batches(f, d["w"]), c["m"]), c["k"]); y = run(part, d, h)
        hr = trigger(d, rule(d["w"], r["a"], r["b"], r["c"]), r["k"]); yr = run(part, d, hr); t0 = total(d["y"], [None] * len(y))
        R[part] = dict(model=summary(d, y, h), rule=summary(d, yr, hr), gain_vs_continue=ci(t0 - total(y, h)), gain_vs_rule=ci(total(yr, hr) - total(y, h)), by_failure={})
        for i, n in enumerate(FAILURES):
            w = d["fail"] == i; g = lambda t: float(t[w].mean())
            R[part]["by_failure"][n] = dict(n=int(w.sum()), cont=g(t0), model=g(total(y, h)), rule=g(total(yr, hr)), advice=np.bincount([h[j][1] if h[j] else 0 for j in np.where(w)[0]], minlength=6).tolist(), rule_advice=np.bincount([hr[j][1] if hr[j] else 0 for j in np.where(w)[0]], minlength=6).tolist())
        o = load(part); q = f(o["x"]); sh = Ens.load("v2_cnn_mis_shuffled")(o["x"]); from advisor2 import margin, score
        qv = load("val"); ms = margin(Ens.load("v2_cnn_mis_shuffled")(qv["x"]), qv["fail"])
        R[part]["moment"] = score(pick(q, c["m"]), o); R[part]["shuffled"] = score(pick(sh, ms), o)
        R[part]["weights"] = {f"{k}x{u}": score(pick(q, c["m"], W0 | {k: W0[k] * u}), o, W0 | {k: W0[k] * u}) for k in W0 for u in (.5, 2.)}
    json.dump(R, open(lock, "w"), indent=1); print(name, "bitti", flush=True)


if __name__ == "__main__" and sys.argv[1] == "final": [final(n) for n in sys.argv[2:]]
