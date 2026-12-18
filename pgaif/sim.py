"""Python side of the PG-AIF benchmark: missions, intervention schedules, evidence map and the episode pool."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "libpgsim.so")
if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(os.path.join(HERE, "pgsim.c")):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", LIB, os.path.join(HERE, "pgsim.c"), "-lm"])
_lib = ctypes.CDLL(LIB)
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_lib.simulate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, _dp, _dp, ctypes.c_uint64, _ip, _dp, _dp, _dp, _dp,
                          _dp, _ip, _dp, _dp, _dp, _dp, _dp]
_lib.simulate.restype = ctypes.c_int
NOUT = 32

DT = 0.05
NSUB = 10
K_EP = 300
G0 = 9.81
M0 = 1.6
J0 = np.array([0.035, 0.035, 0.060])
P = np.array([M0, *J0, 1.25, 1.25, 1.8, 1.55, 1.55, 1.8, 7.0, 7.0, 4.0, 1.9, 1.9, 1.4, 5.5, 4.0, 1.4, 0.52, G0, 0.10, 0.20])
TAU_MAX = 1.4
MISSIONS = ["Straight", "Circle", "Spiral", "Waypoint", "Obstacle course"]
STATES = ["Nominal", "Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
FLAGS = {0: 0, 1: 1, 2: 2, 3: 4, 4: 8, 5: 16, 6: 32, 7: 1 | 4, 8: 2 | 16}
SEEDS = [20260918, 20260919, 20260920, 20260921, 20260922]
BG_OBS = np.array([[18, 13, 7.5], [31, -10, 8.0], [42, 11, 8.5], [52, -8, 7.8]], float)
TILE = 60.0
CHANNELS = ["e_p", "e_v", "e_a", "e_w", "d_min", "rho_coll", "v_close", "t_margin", "r_IG", "r_h", "r_innov",
            "sigma_sens", "u_effort", "r_cmd", "s_sat", "du"]
LOGCOL = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]
BLOCKS = {"D": [0, 1, 2, 3], "S": [4, 5, 6, 7], "C": [8, 9, 10, 11], "A": [12, 13, 14, 15]}


def reference(mission, t):
    t = np.asarray(t, float)
    z, o = np.zeros_like(t), np.ones_like(t)
    if mission == 0:
        p = np.stack([2 * t, 0.25 * t, 8 * o], 1); v = np.stack([2 * o, 0.25 * o, z], 1); a = np.stack([z, z, z], 1)
    elif mission == 1:
        w = 0.16
        p = np.stack([10 * np.sin(w * t), 10 * (1 - np.cos(w * t)), 8 * o], 1)
        v = np.stack([10 * w * np.cos(w * t), 10 * w * np.sin(w * t), z], 1)
        a = np.stack([-10 * w * w * np.sin(w * t), 10 * w * w * np.cos(w * t), z], 1)
    elif mission == 2:
        w = 0.22
        p = np.stack([7 * np.cos(w * t) - 7, 7 * np.sin(w * t), 6.5 + 0.16 * t], 1)
        v = np.stack([-7 * w * np.sin(w * t), 7 * w * np.cos(w * t), 0.16 * o], 1)
        a = np.stack([-7 * w * w * np.cos(w * t), -7 * w * w * np.sin(w * t), z], 1)
    elif mission == 3:
        p = np.stack([1.7 * t, 5 * np.sin(0.18 * t) + 1.2 * np.sin(0.47 * t), 8 + 1.2 * np.sin(0.11 * t)], 1)
        v = np.stack([1.7 * o, 5 * 0.18 * np.cos(0.18 * t) + 1.2 * 0.47 * np.cos(0.47 * t), 1.2 * 0.11 * np.cos(0.11 * t)], 1)
        a = np.stack([z, -5 * 0.18 ** 2 * np.sin(0.18 * t) - 1.2 * 0.47 ** 2 * np.sin(0.47 * t), -1.2 * 0.11 ** 2 * np.sin(0.11 * t)], 1)
    else:
        p = np.stack([1.75 * t, 6.2 * np.sin(0.23 * t), 7.5 + 0.8 * np.sin(0.31 * t)], 1)
        v = np.stack([1.75 * o, 6.2 * 0.23 * np.cos(0.23 * t), 0.8 * 0.31 * np.cos(0.31 * t)], 1)
        a = np.stack([z, -6.2 * 0.23 ** 2 * np.sin(0.23 * t), -0.8 * 0.31 ** 2 * np.sin(0.31 * t)], 1)
    return p, v, a


def unit(rng, horizontal=True):
    if horizontal:
        th = rng.uniform(0, 2 * np.pi); return np.array([np.cos(th), np.sin(th), 0.0])
    x = rng.normal(size=3); return x / np.linalg.norm(x)


def episode_constants(rng, pref0, vref0):
    x0 = np.r_[pref0 + rng.normal(0, [0.25, 0.25, 0.15]), vref0 + rng.normal(0, 0.08, 3),
               rng.normal(0, 0.015, 3), rng.normal(0, 0.02, 3)]
    return np.r_[x0, rng.uniform(0.045, 0.085), rng.uniform(0.035, 0.075), rng.uniform(0.018, 0.045),
                 rng.uniform(0.004, 0.012), rng.uniform(0.04, 0.09)]


def run(K, E, seed, flags, alpha, pobs, dw, dG, ds, jstar, dcom, pref, vref, aref):
    out = np.zeros((K, NOUT))
    c = lambda x: np.ascontiguousarray(x, dtype=np.float64).ravel()
    rc = _lib.simulate(K, NSUB, DT, P, c(E), int(seed) & 0xFFFFFFFFFFFFFFFF, np.ascontiguousarray(flags, np.int32),
                       c(alpha), c(pobs), c(dw), c(dG), c(ds), np.ascontiguousarray(jstar, np.int32), c(dcom),
                       c(pref), c(vref), c(aref), out.ravel())
    if rc != 0:
        raise RuntimeError(f"simulation diverged at frame {rc}")
    return out


def obstacle_distances(pos, extra=None):
    """Distance from each position (K,3) to the tiled background obstacles and an optional extra obstacle (K,3, NaN when absent)."""
    n0 = np.floor(pos[:, 0] / TILE)
    best = np.full(len(pos), np.inf)
    for dn in (-1, 0, 1):
        sh = (n0 + dn)[:, None] * TILE
        for ob in BG_OBS:
            c = np.stack([ob[0] + sh[:, 0], np.full(len(pos), ob[1]), np.full(len(pos), ob[2])], 1)
            best = np.minimum(best, np.linalg.norm(pos - c, axis=1))
    if extra is not None:
        d = np.linalg.norm(pos - extra, axis=1)
        best = np.where(np.isnan(d), best, np.minimum(best, np.nan_to_num(d, nan=np.inf)))
    return best


def evidence(out, pref, vref, aref, pobs_frame):
    """Sixteen raw evidence channels (before the log transform) and the raw sensor vector of the ablation."""
    K = len(out)
    pG, vG, aI, wg, hb = out[:, 0:3], out[:, 3:6], out[:, 6:9], out[:, 9:12], out[:, 12]
    ac, Tc, tc = out[:, 13:16], out[:, 16], out[:, 17:20]
    e = np.zeros((K, 16))
    e[:, 0] = np.linalg.norm(pG - pref, axis=1)
    e[:, 1] = np.linalg.norm(vG - vref, axis=1)
    e[:, 2] = np.linalg.norm(aI, axis=1)
    e[:, 3] = np.linalg.norm(wg, axis=1)
    d = obstacle_distances(pG, pobs_frame)
    pprev = np.vstack([pG[:1], pG[:-1]])
    dprev = obstacle_distances(pprev, pobs_frame)
    vc = np.maximum((dprev - d) / DT, 0.0); vc[0] = 0.0
    e[:, 4] = np.minimum(d, 30.0)
    e[:, 5] = np.exp(-np.minimum(d, 20.0) / 2.2) * (1 + 0.35 * vc)
    e[:, 6] = vc
    e[:, 7] = np.clip(d / (vc + 0.20), 0, 30)
    dv = np.vstack([vG[1:2] - vG[0:1], np.diff(vG, axis=0)]) / DT
    e[:, 8] = np.linalg.norm(dv - aI, axis=1)
    e[:, 9] = np.abs(hb - pG[:, 2])
    inn = np.vstack([np.zeros((1, 3)), pG[1:] - pG[:-1] - vG[:-1] * DT])
    inn[0] = inn[1]
    e[:, 10] = np.linalg.norm(inn, axis=1)
    da = np.vstack([aI[1:2] - aI[0:1], np.diff(aI, axis=0)])
    dg = np.vstack([wg[1:2] - wg[0:1], np.diff(wg, axis=0)])
    e[:, 11] = np.linalg.norm(da, axis=1) + 0.8 * np.linalg.norm(dg, axis=1)
    e[:, 12] = np.abs(Tc / (M0 * G0) - 1) + np.linalg.norm(tc, axis=1) / TAU_MAX
    e[:, 13] = np.linalg.norm(ac - aI, axis=1)
    e[:, 14] = (out[:, 20] + out[:, 21] + out[:, 22]) / 3
    u = np.column_stack([0.06 * Tc, tc])
    du = np.vstack([u[1:2] - u[0:1], np.diff(u, axis=0)]) / DT
    e[:, 15] = np.linalg.norm(du, axis=1)
    raw = np.column_stack([vG, aI, wg, Tc, tc])
    return e, raw


def transform(e):
    x = e.copy()
    x[..., LOGCOL] = np.log1p(np.maximum(x[..., LOGCOL], 0))
    return x


def make_episode(mission, state, seed, rep, K=K_EP):
    rng = np.random.default_rng([seed, mission, state, rep])
    t = np.arange(K) * DT
    pref, vref, aref = reference(mission, t)
    E = episode_constants(rng, pref[0], vref[0])
    alpha = rng.uniform(0.30, 0.95) if state else 0.0
    k_on = int(round(rng.uniform(0.26, 0.38) * K)); k_off = min(K, k_on + int(round(rng.uniform(0.28, 0.38) * K)))
    g = np.zeros(K, bool); g[k_on:k_off] = True
    flags = np.where(g, FLAGS[state], 0).astype(np.int32)
    dw, dG, ds, dc = unit(rng), unit(rng), unit(rng, False), unit(rng)[:2]
    jstar = rng.integers(0, 3)
    ups, side = rng.uniform(0.7, 1.6), rng.choice([-1.0, 1.0])
    km = int(k_on + 0.45 * (k_off - k_on))
    vh = vref[km].copy(); vh[2] = 0; vh /= np.linalg.norm(vh) + 1e-9
    dperp = side * np.array([-vh[1], vh[0], 0.0])
    po = pref[km] + ups * (0.65 + 0.55 * alpha) * dperp
    pobs = np.tile(po, (K, 1))
    pobs_frame = np.where(((flags & 2) != 0)[:, None], pobs, np.nan)
    tile = lambda v, n=3: np.tile(v, (K, 1)) if n == 3 else np.tile(v, (K, 1))
    out = run(K, E, (seed * 1000003 + mission * 10007 + state * 101 + rep) & 0xFFFFFFFFFFFF, flags, np.full(K, alpha),
              pobs, tile(dw), tile(dG), tile(ds), np.full(K, jstar, np.int32), np.tile(dc, (K, 1)), pref, vref, aref)
    e, raw = evidence(out, pref, vref, aref, pobs_frame)
    z = np.where(g, state, 0).astype(np.int8)
    meta = dict(mission=mission, state=state, seed=seed, rep=rep, alpha=alpha, k_on=k_on, k_off=k_off)
    return e, raw, z, meta, out


def make_pool(path):
    Es, Rs, Zs, metas = [], [], [], []
    for seed in SEEDS:
        for mission in range(5):
            for state in range(9):
                for rep in range(20):
                    e, raw, z, meta, _ = make_episode(mission, state, seed, rep)
                    Es.append(e.astype(np.float32)); Rs.append(raw.astype(np.float32)); Zs.append(z); metas.append(meta)
    keys = list(metas[0])
    np.savez_compressed(path, E=np.array(Es), R=np.array(Rs), Z=np.array(Zs),
                        **{"m_" + k: np.array([m[k] for m in metas]) for k in keys})
