"""PG-AIF: block-structured Gaussian-mixture emission, Markov prior, exact forward recursion, and the evaluation protocols."""
import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

import sim

NS = 9
BLK = [sim.BLOCKS[b] for b in "DSCA"]


def load_pool(path):
    d = np.load(path)
    meta = {k[2:]: d[k] for k in d.files if k.startswith("m_")}
    return d["E"].astype(np.float64), d["R"].astype(np.float64), d["Z"].astype(int), meta


def splits(meta, protocol):
    rep, mis, st, al = meta["rep"], meta["mission"], meta["state"], meta["alpha"]
    ids = np.arange(len(rep))
    if protocol == "iid":
        return ids[rep <= 13], ids[(rep >= 14) & (rep <= 16)], ids[rep >= 17]
    if protocol == "mission":
        return ids[np.isin(mis, [0, 1, 2])], ids[mis == 3], ids[mis == 4]
    if protocol == "magnitude":
        nom = st == 0
        tr = (nom & (rep <= 13)) | (~nom & (al <= 0.65))
        va = (nom & (rep >= 14) & (rep <= 16)) | (~nom & (al > 0.65) & (al <= 0.80))
        te = (nom & (rep >= 17)) | (~nom & (al > 0.80))
        return ids[tr], ids[va], ids[te]
    raise ValueError(protocol)


class Standardizer:
    def __init__(self, X, Z, tr):
        x = X[tr][Z[tr] == 0]
        self.mu = x.mean(0); self.sd = np.maximum(x.std(0), 1e-6)

    def __call__(self, X):
        return (X - self.mu) / self.sd


class PGAIF:
    """Emission: per state, a mixture of n_comp Gaussians whose covariance is block-diagonal over `blocks`
    (cov='diag' uses diagonal covariances; cov='block' uses a full covariance inside each block)."""

    def __init__(self, n_comp=2, cov="diag", blocks=None, reg=1e-3, seed=0, pseudo=0.25):
        self.n_comp, self.cov, self.reg, self.seed, self.pseudo = n_comp, cov, reg, seed, pseudo
        self.blocks = blocks

    def fit(self, Xs, Z, tr):
        """Xs: standardized evidence (N,K,D); Z: frame labels; tr: training episode ids."""
        D = Xs.shape[-1]
        self.blocks = self.blocks or ([list(range(D))] if D != 16 else BLK)
        x, z = Xs[tr].reshape(-1, D), Z[tr].reshape(-1)
        rng = np.random.default_rng(self.seed)
        self.w, self.mu, self.cv = [], [], []
        for c in range(NS):
            xc = x[z == c]
            if len(xc) > 40000:
                xc = xc[rng.choice(len(xc), 40000, replace=False)]
            if self.cov == "diag":
                gm = GaussianMixture(self.n_comp, covariance_type="diag", reg_covar=self.reg, random_state=self.seed,
                                     n_init=2, max_iter=300).fit(xc)
                self.w.append(gm.weights_); self.mu.append(gm.means_)
                self.cv.append([[np.diag(gm.covariances_[m][b]) for b in self.blocks] for m in range(self.n_comp)])
            else:
                gm = GaussianMixture(self.n_comp, covariance_type="full", reg_covar=self.reg, random_state=self.seed,
                                     n_init=2, max_iter=300).fit(xc)
                self.w.append(gm.weights_); self.mu.append(gm.means_)
                # block-diagonal projection of each component covariance
                self.cv.append([[gm.covariances_[m][np.ix_(b, b)] for b in self.blocks] for m in range(self.n_comp)])
        # transition matrix with pseudo-counts
        cnt = np.full((NS, NS), self.pseudo)
        for i in tr:
            zz = Z[i]; np.add.at(cnt, (zz[:-1], zz[1:]), 1)
        self.A = cnt / cnt.sum(1, keepdims=True)
        init = np.bincount(Z[tr][:, 0], minlength=NS) + self.pseudo
        self.p0 = init / init.sum()
        self._prep()
        return self

    def _prep(self):
        self.chol = []
        for c in range(NS):
            cc = []
            for m in range(self.n_comp):
                cc.append([(np.linalg.inv(S), np.linalg.slogdet(S)[1]) for S in self.cv[c][m]])
            self.chol.append(cc)

    def block_loglik(self, Xs):
        """log psi_{cmb}: array (..., NS, n_comp, n_blocks)."""
        sh = Xs.shape[:-1]
        out = np.empty(sh + (NS, self.n_comp, len(self.blocks)))
        for c in range(NS):
            for m in range(self.n_comp):
                for bi, b in enumerate(self.blocks):
                    Pinv, ld = self.chol[c][m][bi]
                    d = Xs[..., b] - self.mu[c][m][b]
                    q = np.einsum("...i,ij,...j->...", d, Pinv, d)
                    out[..., c, m, bi] = -0.5 * (q + ld + len(b) * np.log(2 * np.pi))
        return out

    def loglik(self, Xs, mask=None, bll=None):
        """log psi_theta(c, e) with withdrawn blocks marginalized; mask: (n_blocks,) or (...,n_blocks) booleans of observed blocks."""
        if bll is None:
            bll = self.block_loglik(Xs)
        if mask is not None:
            bll = bll * np.asarray(mask, float)[..., None, None, :] if np.ndim(mask) > 1 else bll * np.asarray(mask, float)
        lw = np.log(np.array(self.w))  # (NS, n_comp)
        return logsumexp(lw + bll.sum(-1), axis=-1)

    T = 1.0

    def fit_temperature(self, Xs_val, Z_val, temporal=True, ll=None,
                        grid=(1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300)):
        """Single emission temperature that minimizes the validation negative log posterior of the true frame states."""
        ll = self.loglik(Xs_val) if ll is None else ll
        best = None
        for T in grid:
            self.T = T
            q, _, _ = self.filter(ll, temporal)
            nll = -np.mean(np.log(np.maximum(np.take_along_axis(q, Z_val[..., None], -1)[..., 0], 1e-300)))
            if best is None or nll < best[1]:
                best = (T, nll)
        self.T = best[0]
        self.T_nll = best[1]
        return self

    def filter(self, ll, temporal=True):
        """Forward recursion over (N,K,NS) log-likelihoods; returns q (N,K,NS), surprise F (N,K), prior message m- (N,K,NS)."""
        ll = ll / self.T
        N, K, _ = ll.shape
        q = np.empty_like(ll); F = np.empty((N, K)); mm = np.empty_like(ll)
        logA = np.log(self.A)
        prev = None
        for k in range(K):
            if not temporal:
                lp = np.log(np.broadcast_to(self.stat, (N, NS)))
            elif k == 0:
                lp = np.log(np.broadcast_to(self.p0, (N, NS)))
            else:
                lp = logsumexp(prev[:, :, None] + logA[None], axis=1)
            mm[:, k] = lp
            j = lp + ll[:, k]
            nz = logsumexp(j, axis=1)
            F[:, k] = -nz
            prev = j - nz[:, None]
            q[:, k] = np.exp(prev)
        return q, F, mm

    @property
    def stat(self):
        # stationary distribution of A, used as the fixed prior of the instantaneous variant
        w, v = np.linalg.eig(self.A.T)
        s = np.real(v[:, np.argmin(np.abs(w - 1))]); s = np.abs(s) / np.abs(s).sum()
        return s


def event_decisions(q, meta, ids):
    """Isolated state of each episode from the posteriors aggregated over its scoring interval."""
    out = np.empty(len(ids), int)
    for n, i in enumerate(ids):
        a, b = meta["k_on"][i], meta["k_off"][i]
        out[n] = int(np.argmax(q[n, a:b].sum(0)))
    return out


def macro_f1(y, p, labels=range(NS)):
    f = []
    for c in labels:
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def boot_ci(y, p, fn=macro_f1, B=500, seed=0):
    rng = np.random.default_rng(seed); n = len(y)
    v = [fn(y[s], p[s]) for s in (rng.integers(0, n, n) for _ in range(B))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def confusion(y, p):
    C = np.zeros((NS, NS))
    np.add.at(C, (y, p), 1)
    return 100 * C / np.maximum(C.sum(1, keepdims=True), 1)


MARGIN = 40  # frames (2 s) after the end of an intervention that are excluded from frame scoring and false-alarm counts


def scored(Zt, meta, ids):
    """Frames that enter the scoring: all frames except the recovery margin that follows the end of an intervention."""
    keep = np.ones(Zt.shape, bool)
    for n, i in enumerate(ids):
        if meta["state"][i] != 0:
            b = meta["k_off"][i]; keep[n, b:b + MARGIN] = False
    return keep


def detection_metrics(score, Zt, meta, ids, thr, dt=sim.DT):
    """Frame-level precision/recall/F1 of the alarm score>=thr, event recall, mean first-detection delay, false-alarm onsets per hour."""
    keep = scored(Zt, meta, ids)
    al = (score >= thr)
    pos = Zt > 0
    tp = np.sum(al & pos & keep); fp = np.sum(al & ~pos & keep); fn = np.sum(~al & pos & keep)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    delays, det = [], []
    for n, i in enumerate(ids):
        if meta["state"][i] == 0:
            continue
        a, b = meta["k_on"][i], meta["k_off"][i]
        hit = np.flatnonzero(al[n, a:b])
        det.append(len(hit) > 0)
        if len(hit):
            delays.append(hit[0] * dt)
    edges = al & ~np.concatenate([np.zeros((al.shape[0], 1), bool), al[:, :-1]], 1)
    fa = np.sum(edges & ~pos & keep); hours = np.sum(~pos & keep) * dt / 3600
    return dict(precision=float(prec), recall=float(rec), f1=float(f1), event_recall=float(np.mean(det)) if det else np.nan,
                delay=float(np.mean(delays)) if delays else np.nan, fa_per_h=float(fa / hours))


def choose_threshold(score, Zt, grid, keep=None):
    best, bt = -1, grid[0]
    pos = Zt > 0
    keep = np.ones(Zt.shape, bool) if keep is None else keep
    for t in grid:
        al = score >= t
        tp = np.sum(al & pos & keep); fp = np.sum(al & ~pos & keep); fn = np.sum(~al & pos & keep)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, bt = f1, t
    return bt


def tau_int(ll, meta, ids, maxlag=100, cut=0.05):
    """Integrated autocorrelation time of the frame log-likelihood ratio, each segment centred on its own mean.
    Active intervals use the true state against nominal flight; nominal episodes use the abnormal mixture against nominal flight."""
    segs = []
    for n, i in enumerate(ids):
        c = meta["state"][i]
        if c == 0:
            segs.append((logsumexp(ll[n, :, 1:], axis=1) - np.log(NS - 1) - ll[n, :, 0])[20:])
        else:
            a, b = meta["k_on"][i], meta["k_off"][i]
            segs.append(ll[n, a:b, c] - ll[n, a:b, 0])
    num = np.zeros(maxlag + 1); den = np.zeros(maxlag + 1); vn = 0.0; vd = 0
    for sgm in segs:
        d = sgm - sgm.mean(); vn += np.sum(d * d); vd += len(d)
        for L in range(min(maxlag, len(d) - 1) + 1):
            num[L] += np.sum(d[:len(d) - L] * d[L:]); den[L] += len(d) - L
    acf = (num / den) / (vn / vd)
    k = int(np.argmax(acf < cut)) if np.any(acf < cut) else maxlag
    return float(1 + 2 * acf[1:k].sum())
