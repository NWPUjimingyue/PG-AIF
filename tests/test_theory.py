"""Numerical checks of Lemmas 1 to 3, Theorem 1, Corollary 1 and Theorem 2 on small fitted models."""
import itertools

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

import extra
import model

NS = model.NS


@pytest.fixture(scope="module")
def fitted():
    """PG-AIF fitted on synthetic standardized evidence: 9 states with separated means, 16 channels in 4 blocks."""
    rng = np.random.default_rng(0)
    N, K, D = 90, 40, 16
    means = rng.normal(0, 1.5, (NS, D))
    Z = np.repeat(np.arange(NS), N // NS)[:, None].repeat(K, 1)
    Z[:, :10] = 0                                    # every episode starts in nominal flight
    Xs = means[Z] + rng.normal(0, 1, (N, K, D)) * rng.uniform(0.5, 1.5, D)
    m = model.PGAIF(seed=0).fit(Xs, Z, np.arange(N))
    return m, Xs, Z


def test_lemma1_withdrawal_is_the_marginal(fitted):
    m, Xs, _ = fitted
    x = Xs[0, 15]
    for drop in range(4):
        mask = np.ones(4, bool); mask[drop] = False
        got = m.loglik(x[None], mask=mask)[0]
        keep = np.concatenate([m.blocks[b] for b in range(4) if mask[b]])
        for c in range(NS):
            dens = [m.w[c][n] * multivariate_normal(m.mu[c][n][keep],
                    np.diag(np.concatenate([np.diag(m.cv[c][n][b]) for b in range(4) if mask[b]]))).pdf(x[keep])
                    for n in range(m.n_comp)]
            assert np.isclose(got[c], np.log(np.sum(dens)), rtol=1e-9, atol=1e-9)


def test_lemma2_recursion_is_the_exact_posterior():
    rng = np.random.default_rng(1)
    S, K = 4, 5
    m = model.PGAIF()
    A = rng.dirichlet(np.ones(S), S); p0 = rng.dirichlet(np.ones(S))
    pad = lambda M: np.pad(M, ((0, NS - S), (0, NS - S)), constant_values=1e-300)
    m.A = pad(A); m.A[S:, S:] = np.eye(NS - S) + 1e-300; m.p0 = np.r_[p0, np.zeros(NS - S)] + 1e-300; m.T = 1.0
    ll = np.full((1, K, NS), -700.0); ll[0, :, :S] = rng.normal(0, 2, (K, S))
    q, F, _ = m.filter(ll)
    w = np.zeros((S,) * K)
    for path in itertools.product(range(S), repeat=K):
        lp = np.log(p0[path[0]]) + ll[0, 0, path[0]]
        for k in range(1, K):
            lp += np.log(A[path[k - 1], path[k]]) + ll[0, k, path[k]]
        w[path] = lp
    post = np.exp(logsumexp(w, axis=tuple(range(K - 1))) - logsumexp(w))
    assert np.allclose(q[0, -1, :S], post, atol=1e-10)
    assert np.isclose(F[0].sum(), -logsumexp(w), atol=1e-8)        # sum of minimum free energies = -log p(e_1:K)


def test_theorem1_bounded_accumulation(fitted):
    m, Xs, _ = fitted
    rng = np.random.default_rng(2)
    m.T = 3.0
    ll = m.loglik(Xs[:20]) + rng.normal(0, 5, (20, Xs.shape[1], NS))
    q, _, _ = m.filter(ll)
    kp = extra.kappa_pair(m.A)
    xi = (ll[..., :, None] - ll[..., None, :]) / m.T
    lo = np.log(q[..., :, None]) - np.log(q[..., None, :])
    gap = (lo - xi)[:, 1:]                             # from the second frame on, the prior is a transition message
    assert np.all(gap <= kp + 1e-8) and np.all(gap >= -kp.T - 1e-8)


def test_corollary1_prior_term_and_least_rate():
    for phi in (0.9, 0.98, 0.9898):
        kap = np.log(phi / (1 - phi))
        l = np.linspace(-30, 30, 4001)
        G = extra.gamma_fn(l, phi)
        assert np.allclose(G, -extra.gamma_fn(-l, phi)) and np.all(np.diff(G) > 0) and np.all(np.abs(G) < kap)
        assert np.max(np.diff(G) / np.diff(l)) <= 2 * phi - 1 + 1e-6
        for gam in (0.9, 0.98):
            xm = extra.xi_min(gam, phi)
            for rate, above in ((xm + 1e-3, True), (xm - 1e-3, False)):
                lk = 0.0
                for _ in range(20000):
                    lk = rate + extra.gamma_fn(lk, phi)
                assert (lk >= np.log(gam / (1 - gam))) == above


def test_theorem2_bound_and_monotonicity(fitted):
    m, _, _ = fitted
    lo, up = extra.bc_bounds(m)
    rng = np.random.default_rng(3)
    i, j = 1, 2
    n = rng.choice(m.n_comp, 200000, p=m.w[i])
    x = np.array(m.mu[i])[n] + rng.normal(size=(len(n), 16)) * np.sqrt(np.stack(
        [np.concatenate([np.diag(m.cv[i][c][b]) for b in range(4)]) for c in range(m.n_comp)]))[n]
    lli, llj = m.loglik(x)[:, i], m.loglik(x)[:, j]
    bc_mc = np.mean(np.exp(0.5 * (llj - lli)))
    assert lo[i, j] <= up[i, j] and bc_mc <= up[i, j] * 1.05
    for b in range(4):
        _, upb = extra.bc_bounds(m, [k for k in range(4) if k != b])
        assert np.all(upb >= up - 1e-12)


def test_lemma1_channel_withdrawal(fitted):
    m, Xs, _ = fitted
    x = Xs[0, 15][None]
    cll = m.chan_loglik(x)
    for drop in ([0, 1, 4, 5, 6, 7, 8, 9, 10], [2, 8, 11, 13], [9]):
        cm = np.ones(16, bool); cm[drop] = False
        got = m.loglik_channels(cll, cm)[0]
        for c in range(NS):
            dens = []
            for n in range(m.n_comp):
                var = np.concatenate([np.diag(m.cv[c][n][b]) for b in range(4)])
                dens.append(m.w[c][n] * multivariate_normal(m.mu[c][n][cm], np.diag(var[cm])).pdf(x[0, cm]))
            assert np.isclose(got[c], np.log(np.sum(dens)), rtol=1e-9, atol=1e-9)


def test_lemma3_exact_attribution(fitted):
    import theory
    m, Xs, _ = fitted
    m.T = 2.5
    bll = m.block_loglik(Xs[:5]); ll = m.loglik(None, bll=bll)
    blocks, mix = theory.dominant_terms(m, bll)
    for c in range(1, NS):
        lhs = (ll[..., c] - ll[..., 0]) / m.T
        rhs = ((blocks[..., c, :] - blocks[..., 0, :]).sum(-1) + mix[..., c] - mix[..., 0]) / m.T
        assert np.allclose(lhs, rhs, atol=1e-10)


def test_corollary1_lumped_recursion():
    rng = np.random.default_rng(5)
    phi0, phia = 0.996, 0.99
    A = np.zeros((NS, NS))
    A[0, 0] = phi0; A[0, 1:] = (1 - phi0) / (NS - 1)
    for c in range(1, NS):
        A[c, 0] = 1 - phia; r = rng.dirichlet(np.ones(NS - 1)) * phia; A[c, 1:] = r
    m = model.PGAIF(); m.A = A; m.p0 = np.r_[1.0, np.full(NS - 1, 1e-12)]; m.T = 1.0
    ll = rng.normal(0, 2, (3, 60, NS))
    q, _, mm = m.filter(ll)
    j = mm + ll
    ld = logsumexp(j[..., 1:], axis=-1) - j[..., 0]
    w = mm[..., 1:] - logsumexp(mm[..., 1:], axis=-1, keepdims=True)
    xid = logsumexp(w + ll[..., 1:], axis=-1) - ll[..., 0]
    assert np.allclose(ld[:, 1:], extra.gamma_lumped(ld[:, :-1], phia, phi0) + xid[:, 1:], atol=1e-9)
    lp = extra.lumped(A)
    l = np.linspace(-12, 12, 4801); G = extra.gamma_lumped(l, phia, phi0)
    assert np.all(np.diff(G) > 0) and G.min() > -lp["kappa_0"] and G.max() < lp["kappa_a"]
    assert np.max(np.diff(G) / np.diff(l)) <= lp["rho"] + 1e-6 and lp["rho"] < 1
    gam = 0.9; xm = extra.xi_min_lumped(gam, phia, phi0); lg = np.log(gam / (1 - gam))
    on = (ld[:, 1:] >= lg) & (ld[:, :-1] < lg)
    assert np.all(xid[:, 1:][on] > xm)
