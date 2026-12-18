"""Isolation and online detection under the three protocols (Sections 5.2 and 5.4 of the manuscript)."""
import json
import os

import numpy as np
from scipy.special import logsumexp

import comparators as cp
import model
import sim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("PGAIF_DATA", os.path.join(ROOT, "data"))            # episode pool and posteriors (not tracked)
RESULTS = os.environ.get("PGAIF_RESULTS", os.path.join(ROOT, "results"))   # summaries behind the figures and tables
POOL = os.path.join(DATA, "pool.npz")
GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999]
PROTOCOLS = ["iid", "mission", "magnitude"]


def load():
    E, R, Z, meta = model.load_pool(POOL)
    return sim.transform(E), R, Z, meta


def classwise_recall(y, p):
    return [float(np.mean(p[y == c] == c)) for c in range(model.NS)]


def main_protocol(X, Z, meta, protocol, seed=0, tcn_epochs=60):
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr)(X)
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr)
    res = {"protocol": protocol, "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te))}
    yte = meta["state"][te]
    out = {}
    llv, llt = m.loglik(Xs[va]), m.loglik(Xs[te])
    tau = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    res["tau_int"] = tau
    for name, temporal in [("PG-AIF", True), ("PG-AIF instantaneous", False)]:
        m.T = tau if temporal else 1.0
        qv, _, _ = m.filter(llv, temporal)
        qt, Ft, _ = m.filter(llt, temporal)
        p = model.event_decisions(qt, meta, te)
        gam = model.choose_threshold(1 - qv[..., 0], Z[va], GRID, model.scored(Z[va], meta, va))
        det = model.detection_metrics(1 - qt[..., 0], Z[te], meta, te, gam)
        out[name] = dict(pred=p, macro_f1=model.macro_f1(yte, p), ci=model.boot_ci(yte, p), recall=classwise_recall(yte, p),
                         confusion=model.confusion(yte, p).tolist(), gamma=gam, detection=det, T=m.T)
        if temporal:
            # per-class detection metrics and onset-aligned mean detection score
            percls = {}
            for c in range(1, model.NS):
                sel = np.flatnonzero(yte == c)
                percls[sim.STATES[c]] = model.detection_metrics(1 - qt[sel, :, 0], Z[te][sel], meta, te[sel], gam)
            out[name]["detection_per_class"] = percls
            curves = {}
            for c in range(1, model.NS):
                sel = np.flatnonzero(yte == c); rows = []
                for n in sel:
                    a = meta["k_on"][te[n]]
                    if a - 20 >= 0 and a + 80 <= qt.shape[1]:
                        rows.append(1 - qt[n, a - 20:a + 80, 0])
                curves[sim.STATES[c]] = np.mean(rows, 0).tolist()
            out[name]["onset_curves"] = curves
            os.makedirs(DATA, exist_ok=True)
            np.savez_compressed(os.path.join(DATA, f"post_{protocol}.npz"), q=qt.astype(np.float32), F=Ft.astype(np.float32), te=te)
            T_main = m.T
    wtr, wte = cp.windows(Xs, meta, tr), cp.windows(Xs, meta, te)
    ytr = meta["state"][tr]
    Ftr, Fte = cp.window_features(wtr), cp.window_features(wte)
    for name, mdl in cp.make_models(seed).items():
        mdl.fit(Ftr, ytr); p = mdl.predict(Fte)
        out[name] = dict(pred=p, macro_f1=model.macro_f1(yte, p), ci=model.boot_ci(yte, p), recall=classwise_recall(yte, p))
    net = cp.TinyTCN(16, 9, seed=seed).fit(cp.resample(wtr), ytr, epochs=tcn_epochs, seed=seed)
    p = net.predict_proba(cp.resample(wte)).argmax(1)
    out["TinyTCN"] = dict(pred=p, macro_f1=model.macro_f1(yte, p), ci=model.boot_ci(yte, p), recall=classwise_recall(yte, p))
    res["models"] = out
    m.T = T_main
    res["A"] = m.A.tolist()
    res["T"] = T_main
    res["y"] = yte
    return res, m, Xs


def to_json(obj):
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(to_json(obj), f)
