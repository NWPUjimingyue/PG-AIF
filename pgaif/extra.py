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
    Xs = model.Standardizer(X, Z, tr)(X)
    Rs = model.Standardizer(R, Z, tr)(R)
    yte = meta["state"][te]
    cfgs = [("Full PG-AIF", Xs, dict(n_comp=2, cov="diag"), True),
            ("One component", Xs, dict(n_comp=1, cov="diag"), True),
            ("Four components", Xs, dict(n_comp=4, cov="diag"), True),
            ("Full covariance in blocks", Xs, dict(n_comp=2, cov="block"), True),
            ("No block structure", Xs, dict(n_comp=2, cov="block", blocks=[list(range(16))]), True),
            ("Raw sensor channels", Rs, dict(n_comp=2, cov="block", blocks=[list(range(Rs.shape[-1]))]), True),
            ("No temporal prior", Xs, dict(n_comp=2, cov="diag"), False)]
    out = {}
    for name, D, kw, temporal in cfgs:
        m = model.PGAIF(seed=seed, **kw).fit(D, Z, tr)
        llv, llt = m.loglik(D[va]), m.loglik(D[te])
        m.T = model.tau_int(m.loglik(D[tr]), meta, tr) if temporal else 1.0
        qv, _, _ = m.filter(llv, temporal)
        qt, _, _ = m.filter(llt, temporal)
        p = model.event_decisions(qt, meta, te)
        g, det = det_eval(1 - qv[..., 0], 1 - qt[..., 0], Z, meta, va, te)
        out[name] = dict(macro_f1=model.macro_f1(yte, p), ci=model.boot_ci(yte, p), det_f1=det["f1"], gamma=g, detection=det, T=m.T)
    return out


# ---------------------------------------------------------------- block withdrawal
def withdrawal(X, Z, meta, protocol="iid", seed=0):
    tr, va, te = model.splits(meta, protocol)
    Xs = model.Standardizer(X, Z, tr)(X)
    yte = meta["state"][te]
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr)
    m.T = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    bll = m.block_loglik(Xs[te])
    wtr, wte = cp.windows(Xs, meta, tr), cp.windows(Xs, meta, te)
    Ftr, Fte = cp.window_features(wtr), cp.window_features(wte)
    ytr = meta["state"][tr]
    rf = cp.make_models(seed)["Random forest"].fit(Ftr, ytr)
    xg = cp.make_models(seed)["XGBoost"].fit(Ftr, ytr)
    fmean = Ftr.mean(0)
    out = {}
    for b in ["none", "D", "S", "C", "A"]:
        mask = np.ones(4, bool)
        if b != "none":
            mask["DSCA".index(b)] = False
        q, _, _ = m.filter(m.loglik(None, mask=mask, bll=bll))
        p_marg = model.event_decisions(q, meta, te)
        # zero fill: the withdrawn block is set to the nominal mean (zero in standardized coordinates)
        Xz = Xs[te].copy()
        if b != "none":
            Xz[..., sim.BLOCKS[b]] = 0.0
        qz, _, _ = m.filter(m.loglik(Xz))
        p_zero = model.event_decisions(qz, meta, te)
        Fi = Fte.copy()
        if b != "none":
            cols = [j + 16 * s for s in range(4) for j in sim.BLOCKS[b]]
            Fi[:, cols] = fmean[cols]
        out[b] = {"PG-AIF marginalized": model.macro_f1(yte, p_marg), "PG-AIF zero-filled": model.macro_f1(yte, p_zero),
                  "Random forest imputed": model.macro_f1(yte, rf.predict(Fi)), "XGBoost imputed": model.macro_f1(yte, xg.predict(Fi))}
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
    Xs = model.Standardizer(X, Z, tr)(X)
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr)
    yte = meta["state"][te]
    res = {}
    # PG-AIF reference
    llv, llt = m.loglik(Xs[va]), m.loglik(Xs[te])
    tau = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    for name, temporal in [("PG-AIF", True), ("PG-AIF instantaneous", False)]:
        m.T = tau if temporal else 1.0
        qv, _, _ = m.filter(llv, temporal); qt, _, _ = m.filter(llt, temporal)
        g, det = det_eval(1 - qv[..., 0], 1 - qt[..., 0], Z, meta, va, te)
        res[name] = dict(detection=det, gamma=g, macro_f1=model.macro_f1(yte, model.event_decisions(qt, meta, te)))
    # frame-level XGBoost with and without the same Markov layer
    rng = np.random.default_rng(seed)
    x = Xs[tr].reshape(-1, 16); z = Z[tr].reshape(-1)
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
        res[name] = dict(detection=det, gamma=g, macro_f1=model.macro_f1(yte, model.event_decisions(qt, meta, te)))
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
