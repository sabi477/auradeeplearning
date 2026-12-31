"""Kayıtlı logitlerden tüm metrikleri, tabloları (LaTeX) ve şekilleri üretir. Yeniden eğitim yapmaz.

Sıcaklık (temperature) yalnızca DOĞRULAMA kümesinde ayarlanır; test kümesine hiç bakılmaz.
"""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from config import CHANNELS, DATA, FAILURES, FIGS, PHASES, RESULTS, SEEDS, STRIDE
from data import load, split_flights, window_ends

C = {c: i for i, c in enumerate(CHANNELS)}


def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def nll(p, y): return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
def brier(p, y): q = p.copy(); q[np.arange(len(y)), y] -= 1; return float((q ** 2).sum(1).mean())


def ece(p, y, bins=15):
    c, ok = p.max(1), p.argmax(1) == y; b = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum(abs(ok[b == i].mean() - c[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def fit_T(logits, y):
    return float(np.exp(minimize_scalar(lambda t: nll(softmax(logits / np.exp(t)), y), bounds=(-2, 3), method="bounded").x))


def rules(x):
    """Eşik kuralı baseline'ı (anlık değerler). BİZİM tanımımız: AURA'nın gerçek kurallarıyla değiştirilebilir."""
    g = lambda c: x[:, C[c]]
    ra, vs, gs = g("radalt_ft"), g("vs_fpm"), g("gs_kt"); ph = np.full(len(x), PHASES.index("cruise"))
    def put(m, n): ph[m] = PHASES.index(n)
    put(vs > 500, "climb"); put(vs < -500, "descent"); put((ra < 1500) & (vs > 300), "initial_climb")
    put((ra < 2450) & (vs < 0), "approach"); put((ra < 50) & (vs <= 300), "landing")
    put((ra < 15) & (g("throttle") > .6), "takeoff"); put((ra < 15) & (gs < 35) & (g("throttle") < .6), "taxi")
    fa = np.zeros(len(x), int); dn = np.abs(g("n1_l") - g("n1_r")); air = ra > 100
    def pf(m, n): fa[m & air] = FAILURES.index(n)
    pf(np.abs(g("fuel_l_lb") - g("fuel_r_lb")) > 1000, "fuel_leak"); pf(np.abs(g("rud_cmd")) > .08, "rudder_runaway")
    pf((dn > 4), "thrust_loss"); pf((np.minimum(g("n1_l"), g("n1_r")) < 20), "engine_out")
    pf((g("cas_kt") < 110) | (g("cas_kt") > 320), "pitot_block")
    return ph, fa


def onset_stats(pred, y, ends, flight):
    """Uçuş düzeyi: gecikme (doğru arıza sınıfı art arda 2 pencere) ve arıza öncesi/arızasız yanlış alarm."""
    delays, missed, fa_fl, n_fl, nom_h, fa_ev = {}, {}, 0, 0, 0., 0
    for f in np.unique(flight[ends]):
        m = flight[ends] == f; pr, yy, e = pred[m], y[m], ends[m]; n_fl += 1
        nom = yy == 0; k = np.where(nom, pr, 0) > 0; k2 = k[1:] & k[:-1] & (pr[1:] == pr[:-1])
        fa_fl += k2.any(); nom_h += nom.sum() * STRIDE / 3600; fa_ev += int((k2 & ~np.r_[False, k2[:-1]]).sum())
        if (yy > 0).any():
            c = yy.max(); h = (pr == c) & (yy == c); h2 = np.flatnonzero(h[1:] & h[:-1]); on = e[np.argmax(yy > 0)]
            if len(h2): delays.setdefault(int(c), []).append(float(e[h2[0] + 1] - on))
            else: missed[int(c)] = missed.get(int(c), 0) + 1
    alld = sum(delays.values(), []); nm = sum(missed.values())
    return dict(median_delay=float((np.median(alld) if len(alld) else np.nan)), p90_delay=float((np.percentile(alld, 90) if len(alld) else np.nan)), detected=len(alld), missed=nm,
                per_class={FAILURES[c]: dict(median=float(np.median(delays.get(c, [np.nan]))), n=len(delays.get(c, [])), missed=missed.get(c, 0))
                           for c in range(1, len(FAILURES))}, false_alarms_per_hour=fa_ev / nom_h, flights_with_false_alarm=fa_fl / n_fl)


def main():
    d, sh = load("main"), load("shift"); tr, va, te = split_flights(int(d["flight"].max()) + 1)
    E = dict(val=window_ends(d, va), test=window_ends(d, te), shift=window_ends(sh, range(int(sh["flight"].max()) + 1)))
    src = dict(val=d, test=d, shift=sh)
    Y = {k: dict(p=src[k]["phase"][E[k]].astype(int), a=src[k]["fail"][E[k]].astype(int)) for k in E}
    R = {"data": {}, "models": {}}
    for n, fl in (("train", tr), ("val", va), ("test", te)):
        m = np.isin(d["flight"], fl); R["data"][n] = dict(flights=len(fl), hours=float(m.sum() / 3600), windows=int(len(window_ends(d, fl, stride=10 if n == "train" else STRIDE))), fail_frac=float((d["fail"][m] > 0).mean()))
    R["data"]["shift"] = dict(flights=int(sh["flight"].max()) + 1, hours=len(sh["x"]) / 3600, windows=len(E["shift"]), fail_frac=float((sh["fail"] > 0).mean()))

    def score(p, y, extra=None):
        yh = p.argmax(1); return dict(acc=accuracy_score(y, yh), f1=f1_score(y, yh, average="macro"), ece=ece(p, y), nll=nll(p, y), brier=brier(p, y))
    for k in ("test", "shift"):
        ph, fa = rules(src[k]["x"][E[k]])
        R["models"].setdefault("rules", {})[k] = dict(
            p=dict(acc=accuracy_score(Y[k]["p"], ph), f1=f1_score(Y[k]["p"], ph, average="macro")),
            a=dict(acc=accuracy_score(Y[k]["a"], fa), f1=f1_score(Y[k]["a"], fa, average="macro")),
            onset=onset_stats(fa, Y[k]["a"], E[k], src[k]["flight"]))
    names = sorted({f.stem.rsplit("_s", 1)[0] for f in (RESULTS / "preds").glob("*.npz")}); keep = {}
    for n in names:
        fs = sorted((RESULTS / "preds").glob(f"{n}_s*.npz")); L = [dict(np.load(f)) for f in fs]; M = R["models"][n] = {}
        for h in "pa":
            Ts = [fit_T(l[f"val_{h}"], Y["val"][h]) for l in L]; M[f"T_{h}"] = Ts
            for k in ("test", "shift"):
                raw = [score(softmax(l[f"{k}_{h}"]), Y[k][h]) for l in L]; cal = [score(softmax(l[f"{k}_{h}"] / t), Y[k][h]) for l, t in zip(L, Ts)]
                for tag, S in (("raw", raw), ("cal", cal)):
                    M.setdefault(k, {}).setdefault(tag, {})[h] = {m: [float(np.mean([s[m] for s in S])), float(np.std([s[m] for s in S]))] for m in S[0]}
                keep[n, k, h] = softmax(L[0][f"{k}_{h}"]), softmax(L[0][f"{k}_{h}"] / Ts[0])
            if len(L) > 1:                                                   # topluluk + sıcaklık
                avg = {k: np.log(np.mean([softmax(l[f"{k}_{h}"]) for l in L], 0) + 1e-12) for k in ("val", "test", "shift")}
                T = fit_T(avg["val"], Y["val"][h]); M[f"Tens_{h}"] = T
                for k in ("test", "shift"):
                    M[k].setdefault("ens", {})[h] = score(softmax(avg[k]), Y[k][h]); M[k].setdefault("ens_cal", {})[h] = score(softmax(avg[k] / T), Y[k][h])
                    keep[n + "_ens", k, h] = softmax(avg[k]), softmax(avg[k] / T)
        for k in ("test", "shift"):
            os_ = [onset_stats(l[f"{k}_a"].argmax(1), Y[k]["a"], E[k], src[k]["flight"]) for l in L]
            M[k]["onset"] = os_[0]; M[k]["onset_mean"] = {m: float(np.mean([o[m] for o in os_])) for m in ("median_delay", "p90_delay", "detected", "missed", "false_alarms_per_hour", "flights_with_false_alarm")}
    best = "cnn_T30_ens"
    P, y = keep[best, "test", "a"][1], Y["test"]["a"]
    R["models"]["cnn_T30"]["ens_onset"] = onset_stats(P.argmax(1), y, E["test"], d["flight"])
    R["models"]["cnn_T30"]["ens_onset_shift"] = onset_stats(keep[best, "shift", "a"][1].argmax(1), Y["shift"]["a"], E["shift"], sh["flight"])
    pr = precision_recall_fscore_support(y, P.argmax(1), labels=range(len(FAILURES)), zero_division=0)
    R["per_class"] = {FAILURES[i]: dict(precision=float(pr[0][i]), recall=float(pr[1][i]), f1=float(pr[2][i]), support=int(pr[3][i])) for i in range(len(FAILURES))}
    pp = keep[best, "test", "p"][1]; fp = f1_score(Y["test"]["p"], pp.argmax(1), average=None); R["per_phase_f1"] = dict(zip(PHASES, map(float, fp)))
    cov = {}
    for k in ("test", "shift"):
        q = keep[best, k, "a"][1]; o = np.argsort(-q.max(1)); ok = (q.argmax(1) == Y[k]["a"])[o]; cov[k] = np.cumsum(ok) / np.arange(1, len(ok) + 1)
        R.setdefault("gating", {})[k] = {str(t): dict(coverage=float((q.max(1) >= t).mean()), acc=float((q.argmax(1) == Y[k]["a"])[q.max(1) >= t].mean())) for t in (.5, .7, .8, .9)}
    # arıza yaşına göre duyarlılık
    age = np.zeros(len(d["fail"])); s = 0
    fl_ = d["flight"]; on = np.r_[True, (np.diff(d["fail"]) != 0) | (np.diff(fl_) != 0)]; st = np.maximum.accumulate(np.where(on, np.arange(len(on)), 0)); age = np.arange(len(on)) - st
    A = age[E["test"]]; bins = [0, 15, 30, 60, 120, 300, 5000]
    R["recall_by_age"] = {FAILURES[c]: [float((P.argmax(1) == c)[(y == c) & (A >= a) & (A < b)].mean()) if ((y == c) & (A >= a) & (A < b)).any() else None for a, b in zip(bins, bins[1:])] for c in range(1, len(FAILURES))}
    json.dump(R, open(RESULTS / "metrics.json", "w"), indent=1)
    figures(R, keep, Y, cov, best, d); tables(R); numbers(R); summary(R)


def figures(R, keep, Y, cov, best, d):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True); blue, org, gr = "#2a6fbb", "#d9722b", "#8a8f98"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
    lab = [f.replace("_", " ") for f in FAILURES]
    cm = confusion_matrix(Y["test"]["a"], keep[best, "test", "a"][1].argmax(1), labels=range(len(FAILURES)), normalize="true")
    fig, ax = plt.subplots(figsize=(3.5, 3.1)); ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j] >= .005: ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.3, color="white" if cm[i, j] > .55 else "#222")
    ax.set_xticks(range(len(lab)), lab, rotation=45, ha="right", fontsize=7); ax.set_yticks(range(len(lab)), lab, fontsize=7); ax.set_xlabel("Predicted"); ax.set_ylabel("True"); fig.savefig(FIGS / "confusion.pdf"); fig.savefig(FIGS / "confusion.png", dpi=200); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    for ax, k, t in zip(axs, ("test", "shift"), ("Test", "Unseen weather")):
        ax.plot([0, 1], [0, 1], c=gr, lw=.8, ls="--")
        for i, (nm, c) in enumerate((("raw", org), ("scaled", blue))):
            p = keep["cnn_T30", k, "a"][i]; cf, ok = p.max(1), p.argmax(1) == Y[k]["a"]; b = np.minimum((cf * 10).astype(int), 9); u = [j for j in range(10) if (b == j).sum() >= 30]
            ax.plot([cf[b == j].mean() for j in u], [ok[b == j].mean() for j in u], "o-", ms=2.8, lw=1.2, c=c, label=nm)
        ax.set_title(t, fontsize=8); ax.set_xlabel("Confidence"); ax.set_xlim(.2, 1); ax.set_ylim(.2, 1)
    axs[0].set_ylabel("Accuracy"); axs[0].legend(frameon=False, fontsize=7); fig.savefig(FIGS / "reliability.pdf"); fig.savefig(FIGS / "reliability.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    for k, c, l in (("test", blue, "test"), ("shift", org, "unseen weather")): ax.plot(np.linspace(0, 1, len(cov[k]))[50:], cov[k][50:], c=c, label=l)
    ax.set_xlabel("Coverage (share of windows where the model speaks)"); ax.set_ylabel("Accuracy"); ax.legend(frameon=False); fig.savefig(FIGS / "coverage.pdf"); fig.savefig(FIGS / "coverage.png", dpi=200); plt.close(fig)
    # örnek uçuş
    f = next(i for i in range(int(d["flight"].max()) + 1) if d["fail"][d["flight"] == i].max() == FAILURES.index("altimeter_drift") and d["completed"][i])
    m = d["flight"] == f; fig, axs = plt.subplots(2, 1, figsize=(3.5, 2.4), sharex=True)
    axs[0].plot(d["x"][m, 0], c=blue, lw=1); axs[0].set_ylabel("Altitude (ft)"); axs[1].step(range(m.sum()), d["phase"][m], c=blue, lw=1); axs[1].set_yticks(range(8), [p.replace("_", " ") for p in PHASES], fontsize=6)
    o = np.argmax(d["fail"][m] > 0)
    for a in axs: a.axvline(o, c=org, lw=1)
    axs[0].text(o, axs[0].get_ylim()[1], " altimeter drift starts", color=org, fontsize=6.5, va="top"); axs[1].set_xlabel("Time (s)"); fig.savefig(FIGS / "flight.pdf"); fig.savefig(FIGS / "flight.png", dpi=200); plt.close(fig)


def tables(R):
    M = R["models"]; pm = lambda v, n=3: f"{v[0]:.{n}f}\\,$\\pm$\\,{v[1]:.{n}f}"; one = lambda v, n=3: f"{v[0]:.{n}f}"
    rows = []; r = M["rules"]; rows.append(f"Threshold rules & {r['test']['p']['f1']:.3f} & {r['test']['a']['f1']:.3f} & -- & {r['shift']['a']['f1']:.3f} & {r['test']['onset']['median_delay']:.0f} & {r['test']['onset']['false_alarms_per_hour']:.2f} \\\\")
    for n, l in (("gbt", "Gradient boosting"), ("cnn_T30", "1D-CNN"), ("gru_T30", "GRU")):
        g, o = M[n]["test"]["cal"], M[n]["test"]["onset_mean"]
        rows.append(f"{l} & {one(g['p']['f1'])} & {one(g['a']['f1'])} & {one(g['a']['ece'])} & {one(M[n]['shift']['cal']['a']['f1'])} & {o['median_delay']:.0f} & {o['false_alarms_per_hour']:.2f} \\\\")
    e, h = M["cnn_T30"]["test"]["ens_cal"], M["cnn_T30"]["shift"]["ens_cal"]; rows.append(f"1D-CNN ensemble & {e['p']['f1']:.3f} & {e['a']['f1']:.3f} & {e['a']['ece']:.3f} & {h['a']['f1']:.3f} & {M['cnn_T30']['ens_onset']['median_delay']:.0f} & {M['cnn_T30']['ens_onset']['false_alarms_per_hour']:.2f} \\\\")
    T = FIGS.parent; (T / "tab_main.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for n, l in (("cnn_T10", "$T=10$\\,s"), ("cnn_T30", "$T=30$\\,s (default)"), ("cnn_T60", "$T=60$\\,s"), ("cnn_T30_norel", "no difference view"), ("cnn_T30_phaseonly", "phase head only"), ("cnn_T30_failonly", "failure head only")):
        g = M[n]["test"]["cal"]; rows.append(f"{l} & {'--' if n.endswith('failonly') else pm(g['p']['f1'])} & {'--' if n.endswith('phaseonly') else pm(g['a']['f1'])} \\\\")
    (T / "tab_abl.tex").write_text("\n".join(rows) + "\n"); rows = []
    for tag, l in (("raw", "none"), ("cal", "temperature"), ("ens", "ensemble"), ("ens_cal", "ensemble + temp.")):
        c = [M["cnn_T30"][k][tag]["a"][m] for k in ("test", "shift") for m in ("f1", "ece", "nll")]; rows.append(l + " & " + " & ".join(f"{(v[0] if isinstance(v, list) else v):.3f}" for v in c) + " \\\\")
    (T / "tab_cal.tex").write_text("\n".join(rows) + "\n")


def numbers(R):
    """Rapor metnindeki sayılar: \\newcommand olarak yazılır, elle kopyalama hatası olmaz."""
    M = R["models"]; c = M["cnn_T30"]; D = R["data"]; pc = R["per_class"]; G = R["gating"]; w = {}
    for k, n in (("train", "Tr"), ("val", "Va"), ("test", "Te"), ("shift", "Sh")):
        w[n + "Fl"], w[n + "H"], w[n + "W"], w[n + "Fr"] = D[k]["flights"], f"{D[k]['hours']:.0f}", f"{D[k]['windows']:,}".replace(",", "{,}"), f"{100 * D[k]['fail_frac']:.0f}"
    w.update(CnnF=f"{c['test']['cal']['a']['f1'][0]:.3f}", CnnP=f"{c['test']['cal']['p']['f1'][0]:.3f}", GbtF=f"{M['gbt']['test']['cal']['a']['f1'][0]:.3f}", RuleF=f"{M['rules']['test']['a']['f1']:.3f}", RuleP=f"{M['rules']['test']['p']['f1']:.3f}",
             EnsSh=f"{c['shift']['ens_cal']['a']['f1']:.3f}", CnnSh=f"{c['shift']['cal']['a']['f1'][0]:.3f}", GbtSh=f"{M['gbt']['shift']['cal']['a']['f1'][0]:.3f}", PhSh=f"{c['shift']['cal']['p']['f1'][0]:.3f}",
             EceRaw=f"{c['test']['raw']['a']['ece'][0]:.3f}", EceCal=f"{c['test']['cal']['a']['ece'][0]:.3f}", EceShRaw=f"{c['shift']['raw']['a']['ece'][0]:.3f}", EceShCal=f"{c['shift']['cal']['a']['ece'][0]:.3f}", EceShEns=f"{c['shift']['ens']['a']['ece']:.3f}",
             DriftRec=f"{pc['altimeter_drift']['recall']:.2f}", DriftF=f"{pc['altimeter_drift']['f1']:.2f}", ThrRec=f"{pc['thrust_loss']['recall']:.2f}",
             FaSh=f"{c['ens_onset_shift']['false_alarms_per_hour']:.0f}", FaShGbt=f"{M['gbt']['shift']['onset_mean']['false_alarms_per_hour']:.0f}", FaCnn=f"{c['test']['onset_mean']['false_alarms_per_hour']:.2f}", FaGbt=f"{M['gbt']['test']['onset_mean']['false_alarms_per_hour']:.2f}",
             Delay=f"{c['ens_onset']['median_delay']:.0f}", DelayNine=f"{c['ens_onset']['p90_delay']:.0f}", LeakDelay=f"{c['ens_onset']['per_class']['fuel_leak']['median']:.0f}", DriftDelay=f"{c['ens_onset']['per_class']['altimeter_drift']['median']:.0f}",
             CovTe=f"{100 * G['test']['0.8']['coverage']:.0f}", AccTe=f"{100 * G['test']['0.8']['acc']:.1f}", CovSh=f"{100 * G['shift']['0.8']['coverage']:.0f}", AccSh=f"{100 * G['shift']['0.8']['acc']:.1f}",
             AllTe=f"{100 * c['test']['ens_cal']['a']['acc']:.1f}", AllSh=f"{100 * c['shift']['ens_cal']['a']['acc']:.1f}", TempA=f"{np.mean(c['T_a']):.2f}")
    (FIGS.parent / "numbers.tex").write_text("".join(f"\\newcommand{{\\N{k}}}{{{v}}}\n" for k, v in w.items()))


def summary(R):
    M = R["models"]; print(f"{'model':20s} {'faz F1':>8s} {'arıza F1':>9s} {'ECE ham':>8s} {'ECE kal':>8s} {'gecikme':>8s} {'YA/saat':>8s} | shift arıza F1")
    for n, m in M.items():
        t = m["test"]
        if n.endswith("only"): continue                      # tek başlıklı ablasyonlar tab_abl.tex içinde
        if n == "rules": print(f"{n:20s} {t['p']['f1']:8.3f} {t['a']['f1']:9.3f} {'-':>8s} {'-':>8s} {t['onset']['median_delay']:8.0f} {t['onset']['false_alarms_per_hour']:8.2f} | {m['shift']['a']['f1']:.3f}")
        else: print(f"{n:20s} {t['cal']['p']['f1'][0]:8.3f} {t['cal']['a']['f1'][0]:9.3f} {t['raw']['a']['ece'][0]:8.3f} {t['cal']['a']['ece'][0]:8.3f} {t['onset_mean']['median_delay']:8.0f} {t['onset_mean']['false_alarms_per_hour']:8.2f} | {m['shift']['cal']['a']['f1'][0]:.3f}")


if __name__ == "__main__": main()
