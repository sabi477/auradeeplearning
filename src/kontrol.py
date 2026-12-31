"""Hızlı kontrol (birkaç dakika): eğitilmiş modelleri yükler, raporun yeniden hesaplanabilir sayılarını karşılaştırır.
python src/kontrol.py"""
import json, sys
import numpy as np, torch
import simulate as S
import v3
from advisor2 import load, pick, score
from config import FAILURES, MODELS, RESULTS, SEEDS
from data import Windows
from models import TwoHead


def recognise(x):
    """Bir uçuşun her saniyesi için arıza olasılıkları (3 ağın ortalaması)."""
    P = []; ends = torch.arange(29, len(x))
    for s in SEEDS:
        ck = torch.load(MODELS / f"cnn_T30_s{s}.pt", weights_only=False); net = TwoHead("cnn"); net.load_state_dict(ck["state"]); net.eval()
        W = Windows.__new__(Windows); W.stats, W.T, W.dev, W.rel = ck["stats"], 30, "cpu", True; W.attach(dict(x=x.astype(np.float32)))
        with torch.no_grad(): P.append(torch.softmax(net(W.batch(ends))[1], -1).numpy())
    return np.mean(P, 0)


if __name__ == "__main__":
    R = json.load(open(RESULTS / "v3_final.json")); o = load("test3"); q = score(pick(v3.model("mix")(o["x"]), R["setting"]["mix"]["m"]), o); ok = True
    print("1) Öneri modeli, 438 karar anı (kayıtlı test verisi)")
    for k in ("base_loss", "saved", "harmed", "needless", "cost"):
        same = abs(q[k] - R["moment"][k]) < 1e-2; ok &= same; print(f"   {k:10s} kayıtlı {R['moment'][k]:8.3f}  şimdi {q[k]:8.3f}  {'TAMAM' if same else 'FARKLI'}")
    print("2) Tanıma modeli, arıza başına bir yeni uçuş (örnektir, rapordaki ölçüm değildir)")
    for i, f in enumerate(FAILURES):
        x, _, y, _ = S.fly(2000000 + i, fail=f); p = recognise(x); c, m = p.argmax(1), p.max(1); on = np.flatnonzero(y[29:]); says = (c != 0) & (m >= .8)
        if i == 0: print(f"   {f:19s} yanlış uyarı: {int(says.sum())} saniye"); continue
        if not len(on): print(f"   {f:19s} arıza uçuş bitmeden başlamadı"); continue
        hit = np.flatnonzero((c[on[0]:] == i) & (m[on[0]:] >= .8)); print(f"   {f:19s} " + (f"{hit[0]} saniye sonra tanındı" if len(hit) else "tanınmadı"))
    print("SONUÇ:", "kayıtlı sayılarla aynı" if ok else "fark var, kütüphane sürümlerine bakın"); sys.exit(not ok)
