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
    meta["keep"] = ~model.after_mask(meta, Z.shape[1])
    return sim.transform(E), R, Z, meta


def classwise_recall(y, p):
    return [float(np.mean(p[y == c] == c)) for c in range(model.NS)]


def alarm_isolation(q, meta, ids, gamma, dt=sim.DT):
    """Isolation read at the alarm: the isolated state at the first alarm frame of every abnormal event, the time from the
    onset to the first alarm frame whose isolated state is the true one, and the share of alarm frames isolated correctly."""
    pd = 1 - q[..., 0]; chat = q[..., 1:].argmax(-1) + 1
    first, tc, fr, cls, ev, fs = [], [], [], [], [], []
    for n, i in enumerate(ids):
        c = meta["state"][i]
        if c == 0:
            continue
        a, b = meta["k_on"][i], meta["k_off"][i]
        al = pd[n, a:b] >= gamma
        hit = np.flatnonzero(al)
        ev.append(c)
        if len(hit):
            first.append(chat[n, a + hit[0]] == c); cls.append(c); fs.append(chat[n, a + hit[0]])
        ok = np.flatnonzero(al & (chat[n, a:b] == c))
        tc.append(ok[0] * dt if len(ok) else np.nan)
        if al.any():
            fr.append(np.mean(chat[n, a:b][al] == c))
    first, cls, tc, ev, fs = np.array(first, bool), np.array(cls), np.array(tc), np.array(ev), np.array(fs)
    return dict(first_alarm_acc=float(first.mean()), correct_delay=float(np.nanmean(tc)), correct_found=float(np.mean(~np.isnan(tc))),
                alarm_frame_acc=float(np.mean(fr)),
                first_alarm_acc_class={sim.STATES[c]: float(first[cls == c].mean()) for c in range(1, model.NS) if np.any(cls == c)},
                correct_delay_class={sim.STATES[c]: float(np.nanmean(tc[ev == c])) for c in range(1, model.NS) if np.any(ev == c)},
                first_alarm_state={sim.STATES[c]: {sim.STATES[int(k)]: int(v) for k, v in zip(*np.unique(fs[cls == c], return_counts=True))}
                                   for c in range(1, model.NS) if np.any(cls == c)})


def main_protocol(X, Z, meta, protocol, seed=0, tcn_epochs=60):
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr, meta["keep"])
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
                         confusion=model.confusion(yte, p).tolist(), gamma=gam, detection=det, T=m.T,
                         alarm_isolation=alarm_isolation(qt, meta, te, gam))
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
    xnom = Xs[tr][(Z[tr] == 0) & meta["keep"][tr]]
    rs = cp.ResidualSignature().fit(wtr, ytr, xnom)
    p = rs.predict(wte)
    out["Residual signature"] = dict(pred=p, macro_f1=model.macro_f1(yte, p), ci=model.boot_ci(yte, p), recall=classwise_recall(yte, p))
    # window classifiers that read the window means alone (diagnostic of the actuator and payload pair)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(Ftr[:, :16], ytr)
    p = lr.predict(Fte[:, :16])
    res["means_only_logistic"] = dict(macro_f1=model.macro_f1(yte, p), recall=classwise_recall(yte, p))
    # spread of every emission: mean over components of the summed log-variance of the channels
    res["emission_spread"] = [float(np.mean([sum(np.log(np.diag(S)).sum() for S in m.cv[c][k]) for k in range(m.n_comp)]))
                              for c in range(model.NS)]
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
