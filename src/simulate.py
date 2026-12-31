"""JSBSim (Boeing 737 modeli) ile etiketli uçuş telemetrisi üretir.

Her uçuş: taxi -> takeoff -> initial_climb -> climb -> cruise -> descent -> approach -> landing.
Faz etiketi görev betiğinden, arıza etiketi arıza enjektöründen gelir (elle etiketleme yok).
Otopilot GERÇEK değeri değil, SENSÖR değerini okur; pitot/altimetre arızası uçuşu da etkiler.

Kullanım:  python src/simulate.py --flights 600 --shift-flights 120 --workers 4
"""
import argparse, math, multiprocessing as mp
import numpy as np
from config import CHANNELS, DATA, FAILURES, MODELS, NOISE, PHASES, RESULTS

HZ, CTRL = 60, 6                 # FDM 60 Hz, kontrolcü 10 Hz
P0, A0 = 2116.22, 661.47         # deniz seviyesi basıncı (psf), ses hızı (kt)
P = {n: i for i, n in enumerate(PHASES)}
clip = lambda x, a, b: a if x < a else b if x > b else x


def qc_from_cas(v):  return P0 * ((1 + 0.2 * (v / A0) ** 2) ** 3.5 - 1)
def cas_from_qc(q):  return A0 * math.sqrt(5 * ((max(q, 0) / P0 + 1) ** (2 / 7) - 1))


def draw_params(rng, shifted):
    """Uçuş koşulları. shifted=True: eğitimde hiç görülmeyen sert hava ve daha gürültülü sensör."""
    hard = shifted == "hard"                        # eğitimde kullanılan sert hava (v3)
    wind = rng.uniform(20, 55) if hard else rng.uniform(35, 55) if shifted else rng.uniform(0, 25)
    fail = FAILURES[rng.integers(1, len(FAILURES))] if rng.random() < 0.8 else "nominal"
    return dict(
        wind=wind, wdir=rng.uniform(0, 2 * math.pi),
        turb=rng.uniform(1.5, 4.5) if hard else rng.uniform(2.5, 4.5) if shifted else rng.uniform(0, 2.0),
        noise=1.25 if hard else 1.5 if shifted else 1.0, dT=rng.uniform(-20, 20),
        fuel_w=rng.uniform(4000, 10000), fuel_c=rng.uniform(0, 6000),
        cruise=round(rng.uniform(9000, 20000), -2), cruise_t=rng.uniform(150, 420),
        climb_v=rng.uniform(245, 275), cruise_v=rng.uniform(255, 290), app_v=rng.uniform(142, 155),
        climb_vs=rng.uniform(1700, 2500), desc_vs=rng.uniform(1300, 2200),
        step_up=rng.random() < 0.4, step_dn=rng.random() < 0.4,
        step_frac=rng.uniform(0.35, 0.7), step_t=rng.uniform(40, 120), taxi_t=rng.uniform(40, 100),
        fail=fail,
        fail_phase=int(rng.choice([P["initial_climb"], P["climb"], P["cruise"], P["descent"], P["approach"]],
                                  p=[.1, .25, .3, .25, .1])),
        fail_delay=rng.uniform(5, 120), side=int(rng.integers(0, 2)), sev=rng.uniform(0, 1),
        sign=float(rng.choice([-1, 1])))


# Pilot hareketleri (decide.py). Hangisinin iyi olduğu burada YAZMAZ; sonuçtan öğrenilir.
ACTIONS = ["continue", "backup_speed", "backup_altitude", "lower_altitude", "land_soon", "gentle"]


def draw_autopilot(seed, shifted):
    """Otopilot kazançları uçuştan uçuşa değişir ki model tek bir otopilotun tepkisini ezberlemesin."""
    r = np.random.default_rng(seed + 31); side = lambda lo, a, b, hi: float(r.uniform(*((lo, a) if r.random() < .5 else (b, hi)))) if shifted is True else float(r.uniform(a, b))
    return dict(thr=side(.45, .65, 1.4, 1.7), pitch=side(.75, .85, 1.15, 1.3), prot=side(.2, .5, 1.3, 1.6))


def fly(seed, shifted=False, action=None, react=None, fail=None, vary=False, policy=None):
    """action verilirse karar anından (arıza + react sn) sonra o pilot hareketi uygulanır ve sonuç ölçülür.
    action="all": karar anında süreç çatallanır, her hareket aynı durumdan devam eder. policy: 10 sn'de bir çağrılan danışman."""
    import jsbsim
    rng = np.random.default_rng(seed)
    p = draw_params(rng, shifted)
    if fail: p["fail"] = fail
    G = draw_autopilot(seed, shifted) if vary else dict(thr=1., pitch=1., prot=1.)
    nrng = np.random.default_rng(seed + 11); live = []; t_adv = None; t_ref = None; pipe = None
    f = jsbsim.FGFDMExec(None); f.set_debug_level(0)
    f.load_model("737"); f.set_dt(1 / HZ)
    f["ic/h-agl-ft"], f["ic/vc-kts"], f["ic/theta-deg"] = 4.5, 0, 0
    f["atmosphere/delta-T"] = p["dT"]
    f["gear/gear-cmd-norm"] = f["gear/gear-pos-norm"] = 1
    f["fcs/flap-cmd-norm"] = 0.25
    f["propulsion/tank[0]/contents-lbs"] = f["propulsion/tank[1]/contents-lbs"] = p["fuel_w"]
    f["propulsion/tank[2]/contents-lbs"] = p["fuel_c"]
    f.run_ic(); f["propulsion/set-running"] = -1
    f["atmosphere/randomseed"] = int(seed) % 100000
    f["atmosphere/turb-type"] = 3
    f["atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps"] = 8 * p["turb"]
    f["atmosphere/turbulence/milspec/severity"] = p["turb"]

    dt = CTRL / HZ
    phase, t_phase, t, t_fail = P["taxi"], 0.0, 0.0, None
    th_i = thr_i = el_i = rud_i = 0.0; thr = 0.0
    e_f = a_f = r_f = 0.0; pt_frozen = None; drift = 0.0; ice = 0.0
    stepped = 0.0; flare_done = False; vs_cmd = 0.0; rows, ph, fl = [], [], []
    hdg0 = f["attitude/psi-rad"]; hdg_t = hdg0
    turn_at = rng.uniform(60, 200)
    n = 0; t_dec = None; t_nom = None; out = dict(n=0, bad_v=0, bad_h=0); est = None
    act = "continue"; dead = False
    while t < 3000:
        for _ in range(CTRL): f.run()
        n += 1; t += dt; t_phase += dt
        # --- gerçek durum ---
        agl = f["position/h-agl-ft"] - 4; alt = f["position/h-sl-ft"]
        cas = max(f["velocities/vc-kts"], 0); vs = f["velocities/h-dot-fps"] * 60
        th, phi = f["attitude/theta-rad"], f["attitude/phi-rad"]
        psi, q, pr, r = f["attitude/psi-rad"], f["velocities/q-rad_sec"], f["velocities/p-rad_sec"], f["velocities/r-rad_sec"]
        ps = f["atmosphere/P-psf"]
        if not math.isfinite(alt) or abs(phi) > 1.2 or abs(th) > 0.6 or (agl > 200 and cas < 95) \
                or (P["climb"] <= phase <= P["descent"] and agl < 100) \
                or vs < -7000 or (phase == P["landing"] and t_phase > 90):
            dead = True; break                           # kontrol kaybı: kayıt burada biter
        # --- arıza ---
        if t_fail is None and p["fail"] != "nominal" and (phase > p["fail_phase"] or
                (phase == p["fail_phase"] and t_phase > p["fail_delay"])) and phase < P["landing"]:
            t_fail = t
        F = p["fail"] if t_fail is not None else "nominal"; s = p["sev"]; age = t - t_fail if t_fail is not None else 0
        s_cas, s_alt = cas, alt
        if F == "pitot_block":                           # toplam basınç donar, statik değişmeye devam eder
            if pt_frozen is None: pt_frozen = qc_from_cas(cas) + ps
            s_cas = cas_from_qc(pt_frozen - ps)
        elif F == "altimeter_drift":
            drift += p["sign"] * (2 + 6 * s) * dt; drift = clip(drift, -1500, 1500); s_alt = alt + drift
        elif F == "fuel_leak":
            k = f"propulsion/tank[{p['side']}]/contents-lbs"
            f[k] = max(f[k] - (1.5 + 5 * s) * dt, 0)
        elif F == "icing":                               # sürükleme artışı + taşıma kaybı (hız freni aero terimleriyle)
            ice = min(age / 90, 1) * (0.25 + 0.6 * s); f["fcs/speedbrake-cmd-norm"] = ice
        elif F == "engine_out":
            f["propulsion/active_engine"] = p["side"]; f["propulsion/cutoff_cmd"] = 1
            f["propulsion/active_engine"] = -1
        # --- karar anı ve pilot hareketi ---
        if action is not None and t_dec is None:
            if p["fail"] == "nominal" and t_nom is None and (phase > p["fail_phase"] or (phase == p["fail_phase"] and t_phase > p["fail_delay"])): t_nom = t
            t0 = t_fail if t_fail is not None else t_nom
            if t0 is not None and t - t0 >= react and P["initial_climb"] <= phase < P["landing"]:
                t_dec = t; act = action; dec = dict(sec=len(rows), phase=phase)
                if action == "all":
                    import os, pickle
                    got = []
                    for a_ in ACTIONS:
                        rd, wr = os.pipe(); pid = os.fork()
                        if pid == 0: os.close(rd); act, pipe = a_, wr; break
                        os.close(wr)
                        with os.fdopen(rd, "rb") as h: got.append(pickle.loads(h.read()))
                        os.waitpid(pid, 0)
                    if pipe is None: return got
                if act == "lower_altitude" and phase in (P["climb"], P["cruise"]): p["cruise"] = max(6000, round(alt - 5000, -2)); phase = P["cruise"]; t_phase = 0.0
                if act == "land_soon" and phase in (P["climb"], P["cruise"]): phase, t_phase, p["step_dn"] = P["descent"], 0.0, False
        if policy is not None:
            if t_ref is None:
                if p["fail"] == "nominal" and t_nom is None and (phase > p["fail_phase"] or (phase == p["fail_phase"] and t_phase > p["fail_delay"])): t_nom = t
                t_ref = t_fail if t_fail is not None else t_nom
            if t_adv is None and n % (10 * HZ // CTRL) == 0 and len(live) >= 60 and P["initial_climb"] <= phase < P["landing"]:
                got = policy(np.asarray(live[-60:], np.float32))
                if got and got != "continue":
                    t_adv = t; act = got; adv_phase = phase
                    if act == "lower_altitude" and phase in (P["climb"], P["cruise"]): p["cruise"] = max(6000, round(alt - 5000, -2)); phase = P["cruise"]; t_phase = 0.0
                    if act == "land_soon" and phase in (P["climb"], P["cruise"]): phase, t_phase, p["step_dn"] = P["descent"], 0.0, False
        if act == "backup_speed":                        # yer hızı + irtifadan kestirim; rüzgârı bilmez
            v = f["velocities/vg-fps"] / 1.688 * math.sqrt(max(1 - 6.8756e-6 * s_alt, .1) ** 4.2559)
            est = v if est is None else est + .1 * (v - est); s_cas = est
        elif act == "backup_altitude": s_alt = alt + 40 * math.sin(t / 40)      # GPS irtifası, küçük hata
        # --- görev mantığı (faz geçişleri) ---
        def go(new):
            nonlocal phase, t_phase
            phase, t_phase = P[new], 0.0
        name = PHASES[phase]
        lvl = lambda target, vmax: clip((target - s_alt) * 6, -vmax, vmax)
        flap, gear, v_tgt, brk, spoil = 0.0, 0.0, p["climb_v"], 0.0, 0.0
        ground = False
        if name == "taxi":
            ground, flap, gear, v_tgt = True, .25, 1, 0
            if t_phase > p["taxi_t"]: go("takeoff")
        elif name == "takeoff":
            ground, flap, gear, vs_cmd = agl < 3, .25, 1, 1800
            if agl > 35: go("initial_climb"); th_i = th
        elif name == "initial_climb":
            flap = .25 if s_cas < 200 else (.125 if s_cas < 215 else 0); v_tgt, vs_cmd = 220, 1900
            if agl > 1500: go("climb")
        elif name == "climb":
            vs_cmd = p["climb_vs"] * (1 - 0.35 * clip(alt / 20000, 0, 1))
            if p["step_up"] and stepped < p["step_t"] and s_alt > p["cruise"] * p["step_frac"]:
                vs_cmd = lvl(p["cruise"] * p["step_frac"] + 150, 800); stepped += dt
            elif s_alt > p["cruise"] - 1500: vs_cmd = lvl(p["cruise"], vs_cmd)
            if abs(s_alt - p["cruise"]) < 200: go("cruise")
            elif t_phase > 900: p["cruise"] = round(s_alt, -2)   # tırmanamıyor: bulunduğu irtifada düz uçuş
        elif name == "cruise":
            v_tgt, vs_cmd = p["cruise_v"], lvl(p["cruise"], 1000)
            if t_phase > p["cruise_t"]: go("descent"); stepped = 0.0
        elif name == "descent":
            vs_cmd = -p["desc_vs"]; v_tgt = 250 if s_alt > 5000 else 210
            mid = 3000 + (p["cruise"] - 3000) * p["step_frac"]
            if p["step_dn"] and stepped < p["step_t"] and s_alt < mid:
                vs_cmd = lvl(mid - 150, 800); stepped += dt
            elif s_alt < 4000: vs_cmd = max(vs_cmd, -1000)
            if agl < 2500: go("approach")
        elif name == "approach":
            gear = 1.0 if agl < 2000 else 0.0
            flap = .25 if agl > 2000 else .5 if agl > 1500 else .75
            v_tgt = 180 if agl > 2000 else 165 if agl > 1500 else p["app_v"]
            vs_cmd = -max(f["velocities/vg-fps"], 180) * 60 * math.tan(math.radians(3))
            if agl < 50: go("landing")
        elif name == "landing":
            flap, gear, v_tgt = .75, 1.0, p["app_v"]
            if agl > 3 and not flare_done: vs_cmd = -clip(agl * 12, 120, 700)
            else:
                flare_done = ground = True; brk = .35; spoil = 1.0; vs_cmd = 0
                if f["velocities/vg-fps"] < 45: break
        if act == "gentle" and name in ("climb", "cruise", "descent"): vs_cmd *= .6
        if (t_dec if policy is None else t_ref) is not None and P["climb"] <= phase <= P["approach"]:                # sonuç, GERÇEK değerlerle ölçülür
            out["n"] += 1; out["bad_v"] += abs(cas - v_tgt) > 25; out["bad_h"] += abs(s_alt - alt) > 300
        # --- kontrolcü (sensör değerleriyle) ---
        if name == "taxi":
            thr = clip(0.10 + 0.02 * (15 - f["velocities/vg-fps"] / 1.688), 0, .4)
            brk = 0.1 if f["velocities/vg-fps"] > 32 else 0
        elif name == "takeoff" or (name == "initial_climb" and s_cas < 210): thr = 0.95; thr_i = 0.7
        elif name == "landing" and (flare_done or agl < 25): thr = max(thr - .25 * dt, 0)
        else:
            err = v_tgt - s_cas; thr_i = clip(thr_i + G["thr"] * err * .0012 * dt, 0, 1)
            thr = clip(thr_i + G["thr"] * .02 * err, 0, 1)
        if name not in ("taxi", "takeoff", "landing") and s_cas < v_tgt - 12:   # hız koruması
            vs_cmd = min(vs_cmd, max(vs_cmd - G["prot"] * 120 * (v_tgt - 12 - s_cas), -900))
        if ground:
            el = 0.0
            if name == "takeoff" and s_cas > 138: el = clip(3.0 * (th - .15) + 1.5 * q, -.9, .3)
            if name == "takeoff": el_i = 0.0; th_i = 0.14
        else:
            verr = clip(vs_cmd - vs, -1200, 1200)
            th_i = clip(th_i + G["pitch"] * verr * 1.6e-5 * dt, -.12, .24)
            th_cmd = clip(th_i + G["pitch"] * verr * 2.5e-5, -.15, .27)
            e = th - th_cmd; el_i = clip(el_i + 1.0 * e * dt, -.7, .7)
            el = clip(2.5 * e + 2.0 * q + el_i, -1, 1)
        if name in ("climb", "cruise", "descent") and t_phase > turn_at:
            hdg_t = hdg_t + rng.uniform(-1.2, 1.2); turn_at = t_phase + rng.uniform(100, 250)
        if t_phase < .2: turn_at = rng.uniform(20, 150)
        herr = (hdg_t - psi + math.pi) % (2 * math.pi) - math.pi
        if name in ("approach", "landing", "initial_climb"): herr = clip(herr, -.15, .15)
        phi_cmd = 0 if ground or agl < 60 else clip(1.2 * herr, *((-.2, .2) if act == "gentle" else (-.42, .42)))
        ail = clip(1.6 * (phi_cmd - phi) - 1.0 * pr, -1, 1)
        ny = f["accelerations/a-pilot-y-ft_sec2"] / 32.174
        if ground:
            rud_i = 0; steer = clip(2.5 * herr - 2.0 * r, -.5, .5); f["fcs/steer-cmd-norm"] = steer
            rud = clip(-1.5 * herr + 1.5 * r, -.6, .6)
        else:                                              # yavaş yan ivme trimi
            rud_i = clip(rud_i + .25 * ny * dt, -.6, .6); rud = rud_i
        # --- eyleyiciler (loglanmaz; loglanan komuttur) ---
        gain, tau = (1 - (.35 + .35 * s), .25 + .5 * s) if F == "hydraulic_degraded" else (1.0, .08)
        a = dt / (tau + dt)
        e_f += a * (gain * el - e_f); a_f += a * (gain * ail - a_f); r_f += a * (gain * rud - r_f)
        bias = p["sign"] * (.10 + .20 * s) * min(age / 3, 1) if F == "rudder_runaway" else 0.0
        f["fcs/elevator-cmd-norm"], f["fcs/aileron-cmd-norm"], f["fcs/rudder-cmd-norm"] = e_f, a_f, clip(r_f + bias, -1, 1)
        tl = tr = thr
        if F == "thrust_loss":
            cut = 1 - (.12 + .4 * s) * min(age / 10, 1)
            tl, tr = (thr * cut, thr) if p["side"] == 0 else (thr, thr * cut)
        f["fcs/throttle-cmd-norm[0]"], f["fcs/throttle-cmd-norm[1]"] = tl, tr
        f["fcs/flap-cmd-norm"], f["gear/gear-cmd-norm"] = flap, gear
        f["fcs/left-brake-cmd-norm"] = f["fcs/right-brake-cmd-norm"] = brk; f["fcs/spoiler-cmd-norm"] = spoil
        w = p["wind"] * 1.688 * (.4 + .6 * clip(alt / 10000, 0, 1)) * clip(agl / 100, .3, 1)
        f["atmosphere/wind-north-fps"], f["atmosphere/wind-east-fps"] = w * math.cos(p["wdir"]), w * math.sin(p["wdir"])
        # --- 1 Hz kayıt ---
        if n % (HZ // CTRL) == 0:
            rows.append([s_alt, min(agl, 2500), s_cas, f["velocities/vg-fps"] / 1.688, vs,
                         math.degrees(th), math.degrees(phi), f["accelerations/a-pilot-x-ft_sec2"] / 32.174, ny,
                         -f["accelerations/a-pilot-z-ft_sec2"] / 32.174, thr,
                         f["propulsion/engine[0]/n1"], f["propulsion/engine[1]/n1"],
                         f["propulsion/engine[0]/fuel-flow-rate-pps"] * 3600, f["propulsion/engine[1]/fuel-flow-rate-pps"] * 3600,
                         f["propulsion/tank[0]/contents-lbs"], f["propulsion/tank[1]/contents-lbs"], f["propulsion/tank[2]/contents-lbs"],
                         f["fcs/flap-pos-norm"], f["gear/gear-pos-norm"], el, ail, rud])
            if policy is not None: live.append(np.asarray(rows[-1]) + nrng.normal(size=len(NOISE)) * NOISE * p["noise"])
            ph.append(phase); fl.append(FAILURES.index(F))
    x = np.asarray(rows, np.float32)
    x += rng.normal(size=x.shape).astype(np.float32) * np.float32(NOISE) * p["noise"]
    done = PHASES[phase] == "landing" and flare_done
    info = dict(seed=seed, fail=p["fail"], completed=done, secs=len(rows))
    if t_dec is not None:
        fuel = sum(f[f"propulsion/tank[{i}]/contents-lbs"] for i in range(3))
        info.update(dec, dead=not done, minutes=(t - t_dec) / 60, bad_v=out["bad_v"] / max(out["n"], 1), bad_h=out["bad_h"] / max(out["n"], 1), fuel=fuel, sev=p["sev"])
    if policy is not None:
        info.update(dead=not done, minutes=(t - t_ref) / 60 if t_ref is not None else 0., bad_v=out["bad_v"] / max(out["n"], 1), bad_h=out["bad_h"] / max(out["n"], 1),
                    advice=act, t_adv=t_adv, t_fail=t_fail, adv_phase=adv_phase if t_adv is not None else -1, sev=p["sev"])
    if pipe is not None:
        with os.fdopen(pipe, "wb") as h: h.write(pickle.dumps((x[:dec["sec"]], info)))
        os._exit(0)
    return x, np.asarray(ph, np.int8), np.asarray(fl, np.int8), info


def _quiet():                       # JSBSim'in zararsız soket mesajlarını sustur (hatalar yine ana sürece döner)
    import os
    n = os.open(os.devnull, os.O_WRONLY); os.dup2(n, 1); os.dup2(n, 2)


def _job(a): return fly(*a)


def build(name, seeds, shifted, workers):
    with mp.get_context("spawn").Pool(workers, _quiet) as pool:
        out = pool.map(_job, [(s, shifted) for s in seeds], chunksize=4)
    out = [o for o in out if len(o[0]) >= 120]
    L = [len(o[0]) for o in out]
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / f"{name}.npz", x=np.concatenate([o[0] for o in out]),
                        phase=np.concatenate([o[1] for o in out]), fail=np.concatenate([o[2] for o in out]),
                        flight=np.repeat(np.arange(len(out)), L), seed=np.array([o[3]["seed"] for o in out]),
                        completed=np.array([o[3]["completed"] for o in out]), channels=np.array(CHANNELS))
    print(f"{name}: {len(out)} uçuş, {sum(L)/3600:.1f} saat, inişi tamamlanan {np.mean([o[3]['completed'] for o in out]):.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", type=int, default=600)
    ap.add_argument("--shift-flights", type=int, default=120)
    ap.add_argument("--workers", type=int, default=max(mp.cpu_count() - 1, 1))
    a = ap.parse_args()
    import shutil
    shutil.rmtree(RESULTS / "preds", ignore_errors=True)                               # yeni veriyle eski tahminler karışmasın
    for old in [*MODELS.glob("cnn_T*"), *MODELS.glob("gru_T*"), *MODELS.glob("lstm_T*")]: old.unlink()             # öneri modeli (v3_*) korunur
    build("main", range(a.flights), False, a.workers)
    build("shift", range(100000, 100000 + a.shift_flights), True, a.workers)
