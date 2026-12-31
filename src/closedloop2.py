"""Danışman bütün uçuş boyunca 10 sn'de bir çalışır. Önce sessiz ('devam et') uçuş; ilk öneriden sonrası yeniden uçurulur.
python src/closedloop2.py silent val 500        # sessiz uçuşları kaydet"""
import sys, multiprocessing as mp
import numpy as np
from config import DATA, FAILURES, SEEDS
import simulate as S
from dataset2 import BASE, MODE, failure

KEYS = ("dead", "bad_v", "bad_h", "minutes")


def silent(j):
    name, i = j; W = []
    info = S.fly(BASE[name] + i, MODE.get(name, False), None, None, failure(i), True, lambda w: W.append(w))[3]
    return np.array(W, np.float32), info


def replay(j):
    """k. kontrolde a hareketi verilir."""
    name, i, k, a = j; n = [0]
    def pol(w):
        n[0] += 1; return S.ACTIONS[a] if n[0] == k + 1 else None
    return S.fly(BASE[name] + i, MODE.get(name, False), None, None, failure(i), True, pol)[3]


def pool(f, jobs):
    with mp.get_context("spawn").Pool(mp.cpu_count(), S._quiet) as P: return P.map(f, jobs, chunksize=2)


def outcome(infos):
    f = np.array([i["fail"] != "nominal" for i in infos]); y = np.array([[float(i[k]) for k in KEYS] for i in infos], np.float32); y[:, 3] *= f; return y


def save(tag, name, idx):
    R = pool(silent, [(name, i) for i in idx]); y = outcome([r[1] for r in R]); L = [len(r[0]) for r in R]
    np.savez_compressed(DATA / f"cl_{tag}.npz", w=np.concatenate([r[0] for r in R if len(r[0])]), len=L, y=y, fail=[FAILURES.index(r[1]["fail"]) for r in R], idx=list(idx), t_fail=[r[1]["t_fail"] if r[1]["t_fail"] is not None else -1. for r in R])
    print(tag, len(R), "kayıp", int(y[:, 0].sum()), flush=True)


if __name__ == "__main__":
    name, n = sys.argv[2], int(sys.argv[3])
    if sys.argv[1] == "silent": save(name, name, range(n))
    else: save(name + "_healthy", name, [i for i in range(20000, 80000) if failure(i) == "nominal"][:n])      # ek sağlam uçuşlar, aynı setin tohum aralığından
