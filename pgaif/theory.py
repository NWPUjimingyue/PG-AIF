"""Theory checks and explanation analyses on the fitted IID model."""
import numpy as np
from scipy.special import logsumexp

import comparators as cp
import extra
import model
import sim

NS = model.NS


def dominant_terms(m, bll):
    """Block log-likelihoods of the dominant mixture component of every state, and the mixture term that completes
    the exact decomposition log psi(c,e) = sum_b log psi_{c n_c b} + [log pi_{c n_c} - log r_c(n_c | e)]."""
    lw = np.log(np.array(m.w))  # NS, ncomp
    tot = lw + bll.sum(-1)  # (..., NS, ncomp)
    idx = tot.argmax(-1)
    blocks = np.take_along_axis(bll, idx[..., None, None], axis=-2)[..., 0, :]
    full = logsumexp(tot, axis=-1)
    mix = full - blocks.sum(-1)
    return blocks, mix


def analyse(X, Z, meta, gamma, seed=0, rng_seed=1):
    tr, va, te = model.splits(meta, "iid")
    Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr, meta["keep"])
    m.T = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    bll = m.block_loglik(Xs[te])
    ll_raw = m.loglik(None, bll=bll)
    q, F, mm = m.filter(ll_raw)
    ll = ll_raw / m.T
    Zt = Z[te]; st = meta["state"][te]; kon = meta["k_on"][te]; koff = meta["k_off"][te]
    out = {}
    A = m.A
    kp = extra.kappa_pair(A)
    lp = extra.lumped(A)
    out.update(T=m.T, A=A, kappa=kp, p0=m.p0, lumped=lp, gamma=gamma,
               tau_mem=float(-sim.DT / np.log(lp["rho"])),
               xi_min=extra.xi_min_lumped(gamma, lp["phia"], lp["phi0"]),
               xi_min_nomem=float(np.log(gamma / (1 - gamma))))
    # Theorem 1: prior gain of every pair against its one-sided bounds
    lpn = mm - logsumexp(mm, axis=-1, keepdims=True)
    g = lpn[..., :, None] - lpn[..., None, :]           # log m(i)/m(j)
    up = g[:, 1:] / np.where(kp > 0, kp, np.inf)          # against kappa_ij
    out["prior_gain_max_ratio"] = float(np.nanmax(up))
    act = (Zt > 0); act[:, 0] = False
    c_true = Zt[act]
    out["prior_gain_true_vs_nominal"] = lpn[act][np.arange(c_true.size), c_true] - lpn[act][:, 0]
    # lumped detection log-odds and lumped evidence
    j = mm + ll
    ld = logsumexp(j[..., 1:], axis=-1) - j[..., 0]                      # detection log-odds
    w = mm[..., 1:] - logsumexp(mm[..., 1:], axis=-1, keepdims=True)
    xid = logsumexp(w + ll[..., 1:], axis=-1) - ll[..., 0]               # lumped evidence
    pred = extra.gamma_lumped(ld[:, :-1], lp["phia"], lp["phi0"]) + xid[:, 1:]
    out["lumping_error"] = float(np.max(np.abs(pred - ld[:, 1:])))
    out["lumping_error_median"] = float(np.median(np.abs(pred - ld[:, 1:])))
    # every alarm onset carries an evidence log-ratio above xi_min (Corollary 1)
    lg = np.log(gamma / (1 - gamma))
    pd = 1 - q[..., 0]
    on = (pd[:, 1:] >= gamma) & (pd[:, :-1] < gamma)
    out["onset_xi"] = xid[:, 1:][on]
    # early evidence rate, observed delay and the delay predicted by the constant-rate recursion
    rows = []
    for n in range(len(te)):
        c = st[n]
        if c == 0:
            continue
        a, b = kon[n], koff[n]
        xr = xid[n, a:a + 20].mean()
        hit = np.flatnonzero(pd[n, a:b] >= gamma)
        dpred = extra.predicted_delay(xr, ld[n, a - 1], gamma, lp["phia"], lp["phi0"])
        rows.append((c, float(xr), float(ld[n, a - 1]), len(hit) > 0, hit[0] * sim.DT if len(hit) else np.nan,
                     (dpred - 1) * sim.DT if np.isfinite(dpred) else np.inf, float(xid[n, a:b].mean())))
    out["event_rate"] = np.array(rows, dtype=float)
    out["pre_onset_logodds"] = float(np.median([ld[n, kon[n] - 1] for n in range(len(te)) if st[n] != 0]))
    # Bhattacharyya bounds: fitted emissions, test frames and frames drawn from the emissions
    lo, upb = extra.bc_bounds(m)
    out["bc_lo"], out["bc_up"] = lo, upb
    out["lr_error"] = extra.pairwise_lr_error(ll_raw, Zt)
    out["lr_error_sampled"] = extra.sampled_lr_error(m)
    out["bc_up_sensor"] = {k: extra.bc_bounds_channels(m, [c for c in range(16) if c not in ch]) for k, ch in extra.SENSORS.items()}
    out["bc_up_block"] = {b: extra.bc_bounds(m, [i for i in range(4) if i != "DSCA".index(b)])[1] for b in "DSCA"}
    # exact attribution: block terms of the dominant components and the mixture term
    blocks, mix = dominant_terms(m, bll)                    # (N,K,NS,4), (N,K,NS)
    predev = model.event_decisions(q, meta, te)
    sel = [n for n in range(len(te)) if st[n] != 0 and predev[n] == st[n]]
    rb, rm = [], []
    for n in sel:
        c = st[n]; a, b = kon[n], koff[n]
        bt = (blocks[n, a:b, c] - blocks[n, a:b, 0]) / m.T
        mt = (mix[n, a:b, c] - mix[n, a:b, 0]) / m.T
        rb.append(np.abs(bt).sum(1)); rm.append(np.abs(mt))
    rb, rm = np.concatenate(rb), np.concatenate(rm)
    out["mixture_share"] = dict(median=float(np.median(rm / (rb + rm))), mean=float(np.mean(rm / (rb + rm))),
                                p90=float(np.percentile(rm / (rb + rm), 90)))
    # faithfulness of the block attribution (PG-AIF, withdrawal by marginalization)
    dom = blocks / m.T
    rng = np.random.default_rng(rng_seed)
    faith = []
    masks = {}
    for n in sel:
        c = predev[n]; a, b = kon[n], koff[n]
        contrib = (dom[n, a:b, c] - dom[n, a:b, 0]).sum(0)
        order = np.argsort(-contrib)
        masks[n] = (order[0], order[-1], rng.choice(order[1:3]), contrib)
    for role, pos in (("top", 0), ("bottom", 1), ("random", 2)):
        for n in sel:
            mask = np.ones(4, bool); mask[masks[n][pos]] = False
            qq, _, _ = m.filter(m.loglik(None, mask=mask, bll=bll[n:n + 1]))
            a, b = kon[n], koff[n]
            share0 = q[n, a:b].sum(0); share1 = qq[0, a:b].sum(0)
            c = predev[n]
            faith.append((role, c, share0[c] / share0.sum(), share1[c] / share1.sum(), int(share1.argmax() != c)))
    out["faithfulness"] = faith
    # the same deletion test for TreeSHAP block attributions of the window XGBoost classifier
    import xgboost as xgb
    ytr = meta["state"][tr]
    Ftr, Fte = cp.window_features(cp.windows(Xs, meta, tr)), cp.window_features(cp.windows(Xs, meta, te))
    clf = cp.make_models(seed)["XGBoost"].fit(Ftr, ytr)
    p0 = clf.predict(Fte)
    contrib = clf.get_booster().predict(xgb.DMatrix(Fte), pred_contribs=True)   # (n, NS, 65)
    fmean = Ftr.mean(0)
    shap_faith = []
    selx = [n for n in range(len(te)) if st[n] != 0 and p0[n] == st[n]]
    for n in selx:
        c = p0[n]
        bc = np.array([contrib[n, c, extra.feature_cols(sim.BLOCKS[b])].sum() for b in "DSCA"])
        order = np.argsort(-bc)
        for role, blk in (("top", order[0]), ("bottom", order[-1]), ("random", rng.choice(order[1:3]))):
            F = Fte[n:n + 1].copy(); cols = extra.feature_cols(sim.BLOCKS["DSCA"[blk]]); F[:, cols] = fmean[cols]
            shap_faith.append((role, c, int(clf.predict(F)[0] != c)))
    out["shap_faithfulness"] = shap_faith
    # accuracy and complexity aligned on onset
    qn = q; mn = np.exp(lpn)
    comp = np.sum(qn * (np.log(np.maximum(qn, 1e-300)) - np.log(np.maximum(mn, 1e-300))), -1)
    accn = np.sum(qn * (-ll), -1)
    curves = {}
    for c in range(1, NS):
        rc, ra = [], []
        for n in np.flatnonzero(st == c):
            a = kon[n]
            if a - 20 >= 0 and a + 80 <= ll.shape[1]:
                rc.append(comp[n, a - 20:a + 80]); base = accn[n, a - 20:a].mean(); ra.append(accn[n, a - 20:a + 80] - base)
        curves[sim.STATES[c]] = (np.mean(rc, 0), np.mean(ra, 0))
    out["acc_comp_curves"] = curves
    # four episodes for the local explanation: the correctly isolated event of median magnitude for three conditions,
    # and the actuator event isolated as payload shift whose magnitude is closest to the median of such events
    eps = {}
    chat = q[..., 1:].argmax(-1) + 1
    for key, c, cond in (("Obstacle", 2, True), ("GNSS drift", 4, True), ("Actuator", 5, True), ("Actuator as payload", 5, False)):
        cand = [n for n in np.flatnonzero(st == c) if (predev[n] == c if cond else predev[n] == 6)]
        if not cand:
            continue
        al = meta["alpha"][te][cand]
        n = cand[int(np.argmin(np.abs(al - np.median(al))))]
        eps[key] = dict(pd=pd[n], qtrue=q[n, :, c], qpay=q[n, :, 6], block=(dom[n, :, c] - dom[n, :, 0]),
                        block_pay=(dom[n, :, 6] - dom[n, :, 0]), chat=chat[n], k_on=int(kon[n]), k_off=int(koff[n]),
                        alpha=float(meta["alpha"][te][n]), mission=int(meta["mission"][te][n]))
    out["episodes"] = eps
    # class-conditional means of the standardized evidence (training split; nominal episodes for state 0)
    xtr = Xs[tr]; ztr = Z[tr]; sttr = meta["state"][tr]
    fp = np.zeros((NS, 16))
    fp[0] = xtr[sttr == 0].reshape(-1, 16).mean(0)
    for c in range(1, NS):
        fp[c] = xtr[ztr == c].mean(0)
    out["fingerprint"] = fp
    return out, m
