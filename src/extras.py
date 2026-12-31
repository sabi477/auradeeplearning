"""Proje önerisinde söz verilen ek ölçümler: random forest, LSTM, evre geçiş gecikmesi, gürültüye dayanıklılık -> results/extras.json
Önce: python src/train.py --only lstm_T30"""
import json
import numpy as np, torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from config import MODELS, NOISE, PHASES, RESULTS, ROOT, SEEDS
from data import Windows, load, split_flights, tabular, window_ends
from evaluate import fit_T, onset_stats, softmax, ece
from models import TwoHead

d, sh = load("main"), load("shift"); tr, va, te = split_flights(int(d["flight"].max()) + 1); R = {}
E = dict(val=window_ends(d, va), test=window_ends(d, te), shift=window_ends(sh, range(int(sh["flight"].max()) + 1))); S = dict(val=d, test=d, shift=sh)
f1 = lambda y, p: float(f1_score(y, p, average="macro"))


def nets(name):
    out = []
    for s in SEEDS:
        ck = torch.load(MODELS / f"{name}_s{s}.pt", weights_only=False); n = TwoHead(ck["run"][0]); n.load_state_dict(ck["state"]); n.eval()
        W = Windows.__new__(Windows); W.stats, W.T, W.dev, W.rel = ck["stats"], ck["run"][1], "cpu", ck["run"][2]; out.append((n, W))
    return out


def prob(N, dd, ends):
    """Her tohum için (evre, arıza) olasılıkları."""
    out = []
    for n, W in N:
        W.attach(dd); P = [[], []]
        with torch.no_grad():
            for e in torch.tensor(ends).split(4096):
                for q, o in zip(P, n(W.batch(e))): q.append(softmax(o.numpy()))
        out.append([np.concatenate(q) for q in P])
    return out


# 1) random forest ve LSTM, ana tablodaki ölçülerle
e = window_ends(d, tr, stride=10); X = tabular(d, e); F = {k: tabular(S[k], E[k]) for k in E}; rf = {}; T = {}
for h, key in (("p", "phase"), ("a", "fail")):
    m = RandomForestClassifier(200, min_samples_leaf=2, n_jobs=-1, random_state=0).fit(X, d[key][e])
    for k in E: rf[k, h] = np.log(np.clip(m.predict_proba(F[k]), 1e-4, 1))
    T[h] = fit_T(rf["val", h], d[key][E["val"]].astype(int))
y = {k: S[k]["fail"][E[k]].astype(int) for k in E}
R["random_forest"] = dict(phase_f1=f1(d["phase"][E["test"]], rf["test", "p"].argmax(1)), fail_f1=f1(y["test"], rf["test", "a"].argmax(1)), ece=float(ece(softmax(rf["test", "a"] / T["a"]), y["test"])), shift_fail_f1=f1(y["shift"], rf["shift", "a"].argmax(1)),
                          onset={k: onset_stats(rf["test", "a"].argmax(1), y["test"], E["test"], d["flight"])[k] for k in ("median_delay", "false_alarms_per_hour")}); print(R, flush=True)
L = [dict(np.load(RESULTS / "preds" / f"lstm_T30_s{s}.npz")) for s in SEEDS]; o = [onset_stats(l["test_a"].argmax(1), y["test"], E["test"], d["flight"]) for l in L]
m3 = lambda f: [float(np.mean(v := [f(l) for l in L])), float(np.std(v))]
R["lstm"] = dict(phase_f1=m3(lambda l: f1(d["phase"][E["test"]], l["test_p"].argmax(1))), fail_f1=m3(lambda l: f1(y["test"], l["test_a"].argmax(1))), ece=m3(lambda l: float(ece(softmax(l["test_a"] / fit_T(l["val_a"], y["val"])), y["test"]))),
                 shift_fail_f1=m3(lambda l: f1(y["shift"], l["shift_a"].argmax(1))), onset={k: float(np.mean([q[k] for q in o])) for k in ("median_delay", "false_alarms_per_hour")}); print(R["lstm"], flush=True)

# 2) evre geçiş gecikmesi: 1 sn adımla, yeni evrenin art arda 2 saniye doğru tahmin edildiği ilk an
N = nets("cnn_T30"); e1 = window_ends(d, te, stride=1); P = np.mean([p[0] for p in prob(N, d, e1)], 0).argmax(1); t, fl = d["phase"][e1], d["flight"][e1]
ch = np.flatnonzero((np.diff(t) != 0) & (np.diff(fl) == 0)) + 1; D = {}
for i, c in enumerate(ch):
    end = next((j for j in ch[i + 1:i + 2] if fl[j] == fl[c]), np.flatnonzero(fl == fl[c])[-1] + 1); hit = np.flatnonzero((P[c:end - 1] == t[c]) & (P[c + 1:end] == t[c]))
    D.setdefault(PHASES[t[c]], []).append(float(hit[0]) if len(hit) else None)
al = [v for q in D.values() for v in q]; ok = [v for v in al if v is not None]
R["transition_delay_s"] = dict(n=len(al), missed=al.count(None), median=float(np.median(ok or [np.nan])), p90=float(np.percentile(ok or [np.nan], 90)), per_phase={k: dict(n=len(q), missed=q.count(None), median=float(np.median([v for v in q if v is not None] or [np.nan]))) for k, q in D.items()}); print(R["transition_delay_s"], flush=True)

# 3) gürültü: kayıtlara ek gürültü katılır, toplam gürültü k kat olur. Modeller yeniden eğitilmez.
g = HistGradientBoostingClassifier(max_iter=120, learning_rate=.1, max_leaf_nodes=31, random_state=0).fit(X, d["fail"][e]); R["noise"] = {}
for k in (1, 1.5, 2, 3):
    x = d["x"] + np.random.default_rng(0).normal(size=d["x"].shape).astype(np.float32) * np.array(NOISE, np.float32) * np.sqrt(k * k - 1); dd = dict(d, x=x.astype(np.float32)); q = prob(N, dd, E["test"])
    R["noise"][str(k)] = dict(cnn_fail_f1=[float(np.mean(v := [f1(y["test"], p[1].argmax(1)) for p in q])), float(np.std(v))], cnn_phase_f1=float(np.mean([f1(d["phase"][E["test"]], p[0].argmax(1)) for p in q])), ens_fail_f1=f1(y["test"], np.mean([p[1] for p in q], 0).argmax(1)),
                              gbt_fail_f1=f1(y["test"], g.predict(tabular(dd, E["test"])))); print(k, R["noise"][str(k)], flush=True)
json.dump(R, open(RESULTS / "extras.json", "w"), indent=1)

# rapor tabloları: ana tabloya iki satır, ayrıca gürültü tablosu
def row(n, r): v = lambda z: z[0] if isinstance(z, list) else z; return f"{n} & {v(r['phase_f1']):.3f} & {v(r['fail_f1']):.3f} & {v(r['ece']):.3f} & {v(r['shift_fail_f1']):.3f} & {r['onset']['median_delay']:.0f} & {r['onset']['false_alarms_per_hour']:.2f} \\\\"
f = ROOT / "report" / "tab_main.tex"; t = [q for q in f.read_text().splitlines() if not q.startswith(("Random forest", "LSTM"))]
t.insert(1, row("Random forest", R["random_forest"])); t.insert(next(i for i, q in enumerate(t) if q.startswith("GRU")) + 1, row("LSTM", R["lstm"])); f.write_text("\n".join(t) + "\n")
(ROOT / "report" / "tab_noise.tex").write_text("".join(f"{n} & " + " & ".join(f"{(z[0] if isinstance(z := R['noise'][k][q], list) else z):.3f}" for k in R["noise"]) + " \\\\\n" for n, q in (("1D-CNN", "cnn_fail_f1"), ("Gradient boosting", "gbt_fail_f1"))))
