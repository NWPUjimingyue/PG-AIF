"""Theory checks and explanation analyses on the fitted IID model."""
import numpy as np
from scipy.special import logsumexp

import extra
import model
import sim

NS = model.NS


def dominant_block_terms(m, bll):
    """Block log-likelihoods of the dominant mixture component of every state: (..., NS, n_blocks)."""
    lw = np.log(np.array(m.w))  # NS, ncomp
    tot = lw + bll.sum(-1)  # (..., NS, ncomp)
    idx = tot.argmax(-1)
    return np.take_along_axis(bll, idx[..., None, None], axis=-2)[..., 0, :]


def analyse(X, Z, meta, gamma, seed=0, rng_seed=1):
    tr, va, te = model.splits(meta, "iid")
    Xs = model.Standardizer(X, Z, tr)(X)
    m = model.PGAIF(seed=seed).fit(Xs, Z, tr)
    m.T = model.tau_int(m.loglik(Xs[tr]), meta, tr)
    bll = m.block_loglik(Xs[te])
    ll_raw = m.loglik(None, bll=bll)
    q, F, mm = m.filter(ll_raw)
    ll = ll_raw / m.T
    Zt = Z[te]; st = meta["state"][te]; kon = meta["k_on"][te]; koff = meta["k_off"][te]
    out = {}
    A = m.A
    kb = extra.kappa_bar(A)
    delta = 0.5 * np.max(np.abs(A[:, None, :] - A[None, :, :]).sum(-1))
    phi = float(np.median(np.diag(A)[1:]))
    out.update(T=m.T, A=A, kappa_bar=kb, delta=float(delta), tau_A=float(-sim.DT / np.log(delta)), phi=phi,
               xi_min=float(extra.xi_min(gamma, phi)), xi_min_nomem=float(np.log(gamma / (1 - gamma))), gamma=gamma)
    # prior gain of every pair against its bound
    lpn = mm - logsumexp(mm, axis=-1, keepdims=True)
    diff = np.abs(lpn[..., :, None] - lpn[..., None, :])  # (N,K,NS,NS)
    ratio = diff[:, 1:] / np.where(kb > 0, kb, np.inf)
    out["prior_gain_max_ratio"] = float(ratio.max())
    act = (Zt > 0)
    act[:, 0] = False
    c_true = Zt[act]
    g_true_nom = (lpn[..., :][act][np.arange(c_true.size), c_true] - lpn[..., 0][act])
    out["prior_gain_true_vs_nominal"] = g_true_nom
    out["kappa_true_vs_nominal"] = np.array([kb[c, 0] for c in range(NS)])
    # early evidence rate of each event and its detection
    pd = 1 - q[..., 0]
    rows = []
    for n in range(len(te)):
        c = st[n]
        if c == 0:
            continue
        a, b = kon[n], koff[n]
        xi = ll[n, a:b, c] - ll[n, a:b, 0]
        hit = np.flatnonzero(pd[n, a:b] >= gamma)
        rows.append((c, float(xi[:20].mean()), float(np.median(xi[:20])), float(xi.mean()), len(hit) > 0, hit[0] * sim.DT if len(hit) else np.nan))
    out["event_rate"] = np.array(rows, dtype=float)
    # Bhattacharyya bounds and the empirical single-frame error of the likelihood-ratio rule
    lo, up = extra.bc_bounds(m)
    out["bc_lo"], out["bc_up"] = lo, up
    out["lr_error"] = extra.pairwise_lr_error(ll_raw, Zt)
    out["bc_up_without"] = {b: extra.bc_bounds(m, [i for i in range(4) if i != "DSCA".index(b)])[1] for b in "DSCA"}
    # faithfulness of the block explanation
    pred = model.event_decisions(q, meta, te)
    dom = dominant_block_terms(m, bll) / m.T  # (N,K,NS,4), tempered
    rng = np.random.default_rng(rng_seed)
    faith = []
    sel = [n for n in range(len(te)) if st[n] != 0 and pred[n] == st[n]]
    masks = {}
    for n in sel:
        c = pred[n]; a, b = kon[n], koff[n]
        contrib = (dom[n, a:b, c] - dom[n, a:b, 0]).sum(0)
        order = np.argsort(-contrib)
        masks[n] = (order[0], order[-1], rng.choice(order[1:3]), contrib)
    for role, pos in (("top", 0), ("bottom", 1), ("random", 2)):
        for n in sel:
            mask = np.ones(4, bool); mask[masks[n][pos]] = False
            qq, _, _ = m.filter(m.loglik(None, mask=mask, bll=bll[n:n + 1]))
            a, b = kon[n], koff[n]
            share0 = q[n, a:b].sum(0); share1 = qq[0, a:b].sum(0)
            c = pred[n]
            faith.append((role, c, share0[c] / share0.sum(), share1[c] / share1.sum(), int(share1.argmax() != c)))
    out["faithfulness"] = faith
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
    # three episodes for the local explanation
    eps = {}
    for c in (2, 4, 5):
        cand = [n for n in np.flatnonzero(st == c) if pred[n] == c]
        al = meta["alpha"][te][cand]
        n = cand[int(np.argmin(np.abs(al - np.median(al))))]
        eps[sim.STATES[c]] = dict(pd=pd[n], qtrue=q[n, :, c], block=(dom[n, :, c] - dom[n, :, 0]), k_on=int(kon[n]), k_off=int(koff[n]),
                                  alpha=float(meta["alpha"][te][n]))
    out["episodes"] = eps
    # class-conditional means of the standardized evidence (training split, active frames; nominal episodes for state 0)
    xtr = Xs[tr]; ztr = Z[tr]; sttr = meta["state"][tr]
    fp = np.zeros((NS, 16))
    fp[0] = xtr[sttr == 0].reshape(-1, 16).mean(0)
    for c in range(1, NS):
        fp[c] = xtr[ztr == c].mean(0)
    out["fingerprint"] = fp
    return out, m
