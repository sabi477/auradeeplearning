"""Test uçuşlarını eğitilmiş modelle oynatan tek dosyalık demo üretir: demo/demo.html (internet gerekmez)."""
import json
import numpy as np, torch
from config import CHANNELS, FAILURES, MODELS, PHASES, ROOT, SEEDS
from data import Windows, load, split_flights
from evaluate import fit_T, softmax
from models import TwoHead
from config import RESULTS
from data import window_ends

SHOW = ["alt_ft", "radalt_ft", "cas_kt", "gs_kt", "throttle", "n1_l", "n1_r", "fuel_l_lb", "fuel_r_lb", "elev_cmd", "rud_cmd"]
THRESH = 0.80   # güven bunun altındaysa model konuşmaz, kural tabanlı moda düşülür


def main():
    d = load("main"); _, va, te = split_flights(int(d["flight"].max()) + 1); nets = []
    for s in SEEDS:
        ck = torch.load(MODELS / f"cnn_T30_s{s}.pt", weights_only=False); net = TwoHead("cnn"); net.load_state_dict(ck["state"]); net.eval()
        W = Windows.__new__(Windows); W.stats, W.T, W.dev, W.rel = ck["stats"], 30, "cpu", True; W.attach(d); nets.append((net, W))
    ev = window_ends(d, va); T = {}                      # topluluk sıcaklığı, doğrulama kümesinden
    for h, k in (("p", "phase"), ("a", "fail")):
        L = np.log(np.mean([softmax(np.load(RESULTS / "preds" / f"cnn_T30_s{s}.npz")[f"val_{h}"]) for s in SEEDS], 0) + 1e-12); T[h] = fit_T(L, d[k][ev].astype(int))
    pick, used = [], set()
    for f in te:                                         # her sınıftan ilk test uçuşu (seçme yok)
        c = int(d["fail"][d["flight"] == f].max())
        if c not in used: used.add(c); pick.append((c, f))
    out = []
    for c, f in sorted(pick):
        idx = np.flatnonzero(d["flight"] == f); ends = torch.tensor(idx[29:])
        with torch.no_grad(): o = [n(W.batch(ends)) for n, W in nets]
        P, A = (softmax(np.log(np.mean([softmax(x[i].numpy()) for x in o], 0) + 1e-12) / T[h]) for i, h in ((0, "p"), (1, "a")))
        out.append(dict(name=FAILURES[c], flight=int(f), t0=29, x={k: np.round(d["x"][idx[29:], CHANNELS.index(k)].astype(float), 3 if "cmd" in k or k == "throttle" else 0).tolist() for k in SHOW},
                        phase=d["phase"][idx[29:]].tolist(), fail=d["fail"][idx[29:]].tolist(), pp=P.argmax(1).tolist(), pc=np.round(P.max(1).astype(float), 2).tolist(), P=np.round(A.astype(float), 2).tolist()))
    (ROOT / "demo").mkdir(exist_ok=True)
    data = json.dumps(dict(flights=out, phases=PHASES, fails=FAILURES, thr=THRESH, show=SHOW))
    for src, dst in (("demo_template.html", "demo.html"), ("demo_template_en.html", "demo_en.html")):
        html = (ROOT / "src" / src).read_text(encoding="utf8").replace("__DATA__", data)
        (ROOT / "demo" / dst).write_text(html, encoding="utf8"); print(f"demo/{dst} yazıldı:", len(html) // 1024, "KB")


if __name__ == "__main__": main()
