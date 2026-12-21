"""Knowledge ablation, block withdrawal and the matched online detectors (Sections 5.4 and 5.6 of the manuscript), with helpers of the theory checks."""
import numpy as np
from scipy.special import logsumexp
from xgboost import XGBClassifier

import comparators as cp
import experiments as ex
import model
import sim

NS = model.NS


def det_eval(m_score_val, m_score_te, Z, meta, va, te, grid=ex.GRID):
    g = model.choose_threshold(m_score_val, Z[va], grid, model.scored(Z[va], meta, va))
    return g, model.detection_metrics(m_score_te, Z[te], meta, te, g)


# ---------------------------------------------------------------- knowledge ablation
def ablation(X, R, Z, meta, protocol, seed=0):
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    Rs = model.Standardizer(R, Z, tr, meta["keep"])(R)
    yte = meta["state"][te]
    cfgs = [("Full PG-AIF", Xs, dict(n_comp=2, cov="diag"), True, None),
            ("One component", Xs, dict(n_comp=1, cov="diag"), True, None),
            ("Four components", Xs, dict(n_comp=4, cov="diag"), True, None),
            ("Full covariance in blocks", Xs, dict(n_comp=2, cov="block"), True, None),
            ("No block structure", Xs, dict(n_comp=2, cov="block", blocks=[list(range(16))]), True, None),
            ("Raw sensor channels", Rs, dict(n_comp=2, cov="block", blocks=[list(range(Rs.shape[-1]))]), True, None),
            ("Stationary prior", Xs, dict(n_comp=2, cov="diag"), False, None),
            ("Unit temperature", Xs, dict(n_comp=2, cov="diag"), True, 1.0),
            ("Stationary prior, unit temperature", Xs, dict(n_comp=2, cov="diag"), False, 1.0)]
    out = {}
    fitted = {}
    for name, D, kw, temporal, Tfix in cfgs:
        key = (id(D), tuple(sorted((k, str(v)) for k, v in kw.items())))
        if key not in fitted:
            mm = model.PGAIF(seed=seed, **kw).fit(D, Z, tr, meta["keep"])
            fitted[key] = (mm, mm.loglik(D[va]), mm.loglik(D[te]), model.tau_int(mm.loglik(D[tr]), meta, tr))
        m, llv, llt, tau = fitted[key]
        m.T = tau if Tfix is None else Tfix
        qv, _, _ = m.filter(llv, temporal)
        qt, _, _ = m.filter(llt, temporal)
        p = model.event_decisions(qt, meta, te)
        g, det = det_eval(1 - qv[..., 0], 1 - qt[..., 0], Z, meta, va, te)
        out[name] = dict(macro_f1=model.macro_f1(yte, p), ci=model.boot_ci(yte, p), det_f1=det["f1"], gamma=g, detection=det, T=m.T,
                         recall=ex.classwise_recall(yte, p))
    return out


# ---------------------------------------------------------------- loss of a sensor
SENSORS = {"GNSS": [0, 1, 4, 5, 6, 7, 8, 9, 10], "Accelerometer": [2, 8, 11, 13], "Gyroscope": [3, 11], "Barometer": [9]}


def feature_cols(ch):
    return [j + 16 * s for s in range(4) for j in ch]


def loglik_masks(m, X, masks, chunk=60):
    """Log-emissions of PG-AIF with the channels outside each mask marginalized, computed in chunks of episodes."""
    out = {k: np.empty(X.shape[:2] + (NS,)) for k in masks}
    for s0 in range(0, len(X), chunk):
        cll = m.chan_loglik(X[s0:s0 + chunk])
        for k, cm in masks.items():
            out[k][s0:s0 + chunk] = m.loglik_channels(cll, cm)
    return out


def sensor_loss(X, Z, meta, protocol="iid", seed=0):
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    yte, ytr = meta["state"][te], meta["state"][tr]
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr, meta["keep"])
    m.T = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    masks = {"none": np.ones(16, bool)}
    for k, ch in SENSORS.items():
        cm = np.ones(16, bool); cm[ch] = False; masks[k] = cm
    lls = loglik_masks(m, Xs[te], masks)
    wtr, wte = cp.windows(Xs, meta, tr), cp.windows(Xs, meta, te)
    Ftr, Fte = cp.window_features(wtr), cp.window_features(wte)
    rf = cp.make_models(seed)["Random forest"].fit(Ftr, ytr)
    xg = cp.make_models(seed)["XGBoost"].fit(Ftr, ytr)
    # XGBoost trained with random sensor dropout: every training window once intact and once per sensor with that sensor missing
    Fa, ya = [Ftr], [ytr]
    for ch in SENSORS.values():
        F = Ftr.copy(); F[:, feature_cols(ch)] = np.nan; Fa.append(F); ya.append(ytr)
    xgd = cp.make_models(seed)["XGBoost"].fit(np.vstack(Fa), np.concatenate(ya))
    fmean = Ftr.mean(0)
    out = {}
    for k, cm in masks.items():
        ch = np.flatnonzero(~cm)
        q, _, _ = m.filter(lls[k])
        p_marg = model.event_decisions(q, meta, te)
        Xz = Xs[te].copy(); Xz[..., ch] = 0.0
        qz, _, _ = m.filter(m.loglik(Xz))
        Fi = Fte.copy(); Fn = Fte.copy()
        if len(ch):
            Fi[:, feature_cols(ch)] = fmean[feature_cols(ch)]; Fn[:, feature_cols(ch)] = np.nan
        out[k] = {"PG-AIF marginalized": model.macro_f1(yte, p_marg), "PG-AIF nominal fill": model.macro_f1(yte, model.event_decisions(qz, meta, te)),
                  "Random forest imputed": model.macro_f1(yte, rf.predict(Fi)), "XGBoost imputed": model.macro_f1(yte, xg.predict(Fi)),
                  "XGBoost sensor dropout": model.macro_f1(yte, xgd.predict(Fn)), "channels": int(len(ch))}
    return out, m


# ---------------------------------------------------------------- Bhattacharyya bounds from a fitted model
def bc_bounds(m, blocks_obs=(0, 1, 2, 3)):
    """Component-wise lower and upper bounds of the mixture BC for every pair (diagonal components)."""
    lo = np.zeros((NS, NS)); up = np.zeros((NS, NS))
    for i in range(NS):
        for j in range(NS):
            terms = []
            for a in range(m.n_comp):
                for b in range(m.n_comp):
                    lb = 0.0
                    for bi in blocks_obs:
                        idx = m.blocks[bi]
                        s1 = np.diag(m.cv[i][a][bi]); s2 = np.diag(m.cv[j][b][bi])
                        m1 = m.mu[i][a][idx]; m2 = m.mu[j][b][idx]
                        lb += np.sum(0.5 * np.log(2 * np.sqrt(s1 * s2) / (s1 + s2)) - (m1 - m2) ** 2 / (4 * (s1 + s2)))
                    terms.append(0.5 * np.log(m.w[i][a] * m.w[j][b]) + lb)
            terms = np.array(terms)
            up[i, j] = np.exp(logsumexp(terms)); lo[i, j] = np.exp(terms.max())
    return lo, np.minimum(up, 1.0)


def bc_bounds_channels(m, obs):
    """Upper bound of Eq. (bcbound) with the observed channels obs of the diagonal instance."""
    mu = np.array(m.mu); var = np.empty_like(mu)
    for c in range(NS):
        for a in range(m.n_comp):
            for bi, b in enumerate(m.blocks):
                var[c, a, b] = np.diag(m.cv[c][a][bi])
    obs = np.asarray(obs)
    up = np.zeros((NS, NS))
    for i in range(NS):
        for j in range(NS):
            terms = []
            for a in range(m.n_comp):
                for b in range(m.n_comp):
                    s1, s2 = var[i, a, obs], var[j, b, obs]; m1, m2 = mu[i, a, obs], mu[j, b, obs]
                    lb = np.sum(0.5 * np.log(2 * np.sqrt(s1 * s2) / (s1 + s2)) - (m1 - m2) ** 2 / (4 * (s1 + s2)))
                    terms.append(0.5 * np.log(m.w[i][a] * m.w[j][b]) + lb)
            up[i, j] = np.exp(logsumexp(terms))
    return np.minimum(up, 1.0)


def sampled_lr_error(m, n=20000, seed=0):
    """Single-frame error of the likelihood-ratio rule on frames drawn from the fitted emissions themselves."""
    rng = np.random.default_rng(seed)
    mu = np.array(m.mu); var = np.empty_like(mu)
    for c in range(NS):
        for a in range(m.n_comp):
            for bi, b in enumerate(m.blocks):
                var[c, a, b] = np.diag(m.cv[c][a][bi])
    ll = []
    for c in range(NS):
        k = rng.choice(m.n_comp, n, p=np.array(m.w[c]) / np.sum(m.w[c]))
        x = mu[c, k] + np.sqrt(var[c, k]) * rng.normal(size=(n, mu.shape[-1]))
        ll.append(m.loglik(x[None])[0])
    err = np.full((NS, NS), np.nan)
    for i in range(NS):
        for j in range(NS):
            if i != j:
                err[i, j] = 0.5 * (np.mean(ll[i][:, j] > ll[i][:, i]) + np.mean(ll[j][:, i] > ll[j][:, j]))
    return err


def pairwise_lr_error(ll, Zt):
    """Empirical equal-prior single-frame error of the likelihood-ratio rule between states i and j on active frames."""
    err = np.full((NS, NS), np.nan)
    flat = ll.reshape(-1, NS); z = Zt.reshape(-1)
    for i in range(NS):
        for j in range(NS):
            if i == j:
                continue
            ei = np.mean(flat[z == i, j] > flat[z == i, i]); ej = np.mean(flat[z == j, i] > flat[z == j, j])
            err[i, j] = 0.5 * (ei + ej)
    return err


def kappa_bar(A):
    k = np.log(A.max(0)[:, None] / A.min(0)[None, :])
    return np.maximum(k, k.T)


def kappa_pair(A):
    """kappa[i, j] = log(max_z A_zi / min_z A_zj): the one-sided bound of Theorem 1."""
    return np.log(A.max(0)[:, None] / A.min(0)[None, :])


def lumped(A):
    """Two-state reduction of the detection log-odds: phi0 = A_00, phia = 1 - mean exit to nominal flight."""
    phi0 = A[0, 0]; ex_ = A[1:, 0]; phia = 1 - ex_.mean()
    rho = (phia + phi0 - 1) / (np.sqrt(phia * phi0) + np.sqrt((1 - phia) * (1 - phi0))) ** 2
    return dict(phi0=float(phi0), phia=float(phia), exit_min=float(ex_.min()), exit_max=float(ex_.max()), rho=float(rho),
                kappa_a=float(np.log(phia / (1 - phia))), kappa_0=float(np.log(phi0 / (1 - phi0))))


def gamma_lumped(l, phia, phi0):
    return np.logaddexp(np.log(phia) + l, np.log(1 - phi0)) - np.logaddexp(np.log(1 - phia) + l, np.log(phi0))


def xi_min_lumped(gam, phia, phi0):
    lg = np.log(gam / (1 - gam))
    return float(lg - gamma_lumped(lg, phia, phi0))


def predicted_delay(xi, l0, gam, phia, phi0, kmax=2000):
    """Frames until the constant-rate recursion l <- Gamma(l) + xi crosses logit(gamma) from l0 (inf if it never does)."""
    lg = np.log(gam / (1 - gam)); l = l0
    for k in range(1, kmax + 1):
        l = gamma_lumped(l, phia, phi0) + xi
        if l >= lg:
            return k
    return np.inf


def gamma_fn(l, phi):
    kap = np.log(phi / (1 - phi))
    zeta = lambda x: np.logaddexp(0, x)
    return zeta(l + kap) - zeta(l - kap) - kap


def xi_min(gam, phi):
    lg = np.log(gam / (1 - gam))
    return lg - gamma_fn(lg, phi)


# ---------------------------------------------------------------- matched online comparators
def online_comparators(X, Z, meta, protocol, seed=0):
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr, meta["keep"])
    yte = meta["state"][te]
    res = {}
    # PG-AIF reference
    llv, llt = m.loglik(Xs[va]), m.loglik(Xs[te])
    tau = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    for name, temporal in [("PG-AIF", True), ("PG-AIF instantaneous", False)]:
        m.T = tau if temporal else 1.0
        qv, _, _ = m.filter(llv, temporal); qt, _, _ = m.filter(llt, temporal)
        g, det = det_eval(1 - qv[..., 0], 1 - qt[..., 0], Z, meta, va, te)
        res[name] = dict(detection=det, gamma=g, macro_f1=model.macro_f1(yte, model.event_decisions(qt, meta, te)),
                         alarm_isolation=ex.alarm_isolation(qt, meta, te, g))
    # frame-level XGBoost with and without the same Markov layer
    rng = np.random.default_rng(seed)
    x = Xs[tr].reshape(-1, 16); z = Z[tr].reshape(-1); kp = meta["keep"][tr].reshape(-1)
    x, z = x[kp], z[kp]
    sel = rng.choice(len(x), min(len(x), 150000), replace=False)
    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", n_jobs=2, random_state=seed, eval_metric="mlogloss").fit(x[sel], z[sel])
    prior = (np.bincount(z[sel], minlength=NS) + 0.25); prior = prior / prior.sum()

    def pseudo(ids):
        p = clf.predict_proba(Xs[ids].reshape(-1, 16)).reshape(len(ids), -1, NS)
        return np.log(np.maximum(p, 1e-8)) - np.log(prior)

    lv, lt = pseudo(va), pseudo(te)
    tau_x = model.tau_int(pseudo(tr), meta, tr)
    res["tau_xgb"] = tau_x
    for name, temporal in [("XGBoost + HMM", True), ("XGBoost frame", False)]:
        m.T = tau_x if temporal else 1.0
        qv, _, _ = m.filter(lv, temporal); qt, _, _ = m.filter(lt, temporal)
        g, det = det_eval(1 - qv[..., 0], 1 - qt[..., 0], Z, meta, va, te)
        res[name] = dict(detection=det, gamma=g, macro_f1=model.macro_f1(yte, model.event_decisions(qt, meta, te)),
                         alarm_isolation=ex.alarm_isolation(qt, meta, te, g))
    # CUSUM on the log-likelihood ratio of the abnormal mixture against the nominal emission
    def cusum(ll):
        s = logsumexp(ll[..., 1:], axis=-1) - np.log(NS - 1) - ll[..., 0]
        S = np.zeros_like(s); acc = np.zeros(s.shape[0])
        for k in range(s.shape[1]):
            acc = np.maximum(0, acc + s[:, k]); S[:, k] = acc
        return S

    m.T = 1.0
    Sv, St = cusum(llv), cusum(llt)
    g, det = det_eval(Sv, St, Z, meta, va, te, grid=[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    res["CUSUM"] = dict(detection=det, gamma=g)
    return res


# ---------------------------------------------------------------- sensitivity to the temperature, the pseudo-count and the seed
def sensitivity(X, Z, meta, protocol="iid", seed=0, t_factors=(0.25, 0.5, 1, 2, 4), pseudos=(0.05, 0.25, 1.0, 4.0)):
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    yte = meta["state"][te]
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr, meta["keep"])
    tau = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    llv, llt = m.loglik(Xs[va]), m.loglik(Xs[te])
    out = {"T": {}, "pseudo": {}}
    for f in t_factors:
        m.T = tau * f
        qv, _, _ = m.filter(llv); qt, _, _ = m.filter(llt)
        g, det = det_eval(1 - qv[..., 0], 1 - qt[..., 0], Z, meta, va, te)
        out["T"][f] = dict(T=m.T, macro_f1=model.macro_f1(yte, model.event_decisions(qt, meta, te)), gamma=g, detection=det)
    A0 = m.A.copy(); m.T = tau
    for ps in pseudos:
        cnt = np.full((NS, NS), ps)
        for i in tr:
            zz = Z[i]; np.add.at(cnt, (zz[:-1], zz[1:]), 1)
        m.A = cnt / cnt.sum(1, keepdims=True)
        qv, _, _ = m.filter(llv); qt, _, _ = m.filter(llt)
        g, det = det_eval(1 - qv[..., 0], 1 - qt[..., 0], Z, meta, va, te)
        lp = lumped(m.A); kp = kappa_pair(m.A)
        out["pseudo"][ps] = dict(macro_f1=model.macro_f1(yte, model.event_decisions(qt, meta, te)), gamma=g, detection=det,
                                 kappa_c0=float(kp[1:, 0].max()), kappa_0c=float(kp[0, 1:].max()), lumped=lp,
                                 xi_min=xi_min_lumped(g, lp["phia"], lp["phi0"]))
    m.A = A0
    return out


def seed_runs(X, Z, meta, protocol, seeds=(0, 1, 2)):
    """Macro-F1 of PG-AIF and of the window comparators refitted with several seeds."""
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    yte, ytr = meta["state"][te], meta["state"][tr]
    wtr, wte = cp.windows(Xs, meta, tr), cp.windows(Xs, meta, te)
    Ftr, Fte = cp.window_features(wtr), cp.window_features(wte)
    out = {}
    for sd in seeds:
        m = model.PGAIF(seed=sd).fit(Xs, Z, tr, meta["keep"])
        m.T = model.tau_int(m.loglik(Xs[tr]), meta, tr)
        qt, _, _ = m.filter(m.loglik(Xs[te]))
        out.setdefault("PG-AIF", []).append(model.macro_f1(yte, model.event_decisions(qt, meta, te)))
        for name, mdl in cp.make_models(sd).items():
            out.setdefault(name, []).append(model.macro_f1(yte, mdl.fit(Ftr, ytr).predict(Fte)))
        net = cp.TinyTCN(16, 9, seed=sd).fit(cp.resample(wtr), ytr, epochs=60, seed=sd)
        out.setdefault("TinyTCN", []).append(model.macro_f1(yte, net.predict_proba(cp.resample(wte)).argmax(1)))
    return out


def seed_runs_variants(X, Z, meta, protocol, seeds=(0, 1, 2)):
    """Macro-F1 of the instantaneous variant and of the residual signature over the same seeds (the signature has no seed)."""
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    yte, ytr = meta["state"][te], meta["state"][tr]
    out = {}
    for sd in seeds:
        m = model.PGAIF(seed=sd).fit(Xs, Z, tr, meta["keep"])
        m.T = 1.0
        qt, _, _ = m.filter(m.loglik(Xs[te]), temporal=False)
        out.setdefault("PG-AIF instantaneous", []).append(model.macro_f1(yte, model.event_decisions(qt, meta, te)))
    wtr, wte = cp.windows(Xs, meta, tr), cp.windows(Xs, meta, te)
    rs = cp.ResidualSignature().fit(wtr, ytr, Xs[tr][(Z[tr] == 0) & meta["keep"][tr]])
    out["Residual signature"] = [model.macro_f1(yte, rs.predict(wte))] * len(seeds)
    return out
