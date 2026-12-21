"""Event-window comparators: logistic regression, RBF-SVM, random forest, XGBoost and a compact temporal convolutional network."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

L_WIN = 64


def windows(Xs, meta, ids):
    return [Xs[i, meta["k_on"][i]:meta["k_off"][i]] for i in ids]


def window_features(wins):
    return np.array([np.r_[w.mean(0), w.std(0), w.min(0), w.max(0)] for w in wins])


def resample(wins, L=L_WIN):
    out = np.empty((len(wins), L, wins[0].shape[1]))
    for n, w in enumerate(wins):
        s = np.linspace(0, len(w) - 1, L)
        for c in range(w.shape[1]):
            out[n, :, c] = np.interp(s, np.arange(len(w)), w[:, c])
    return out


class ResidualSignature:
    """Structured residual evaluation: every standardized channel is compared with the 0.5th and 99.5th percentiles of the
    nominal training frames, the event signature is the fraction of frames above and below these limits per channel, and
    an event is isolated by the nearest class signature in the L1 distance."""

    def fit(self, wins, y, xnom):
        self.hi = np.percentile(xnom, 99.5, axis=0); self.lo = np.percentile(xnom, 0.5, axis=0)
        S = self._sig(wins)
        self.cent = np.array([S[y == c].mean(0) for c in range(int(y.max()) + 1)])
        return self

    def _sig(self, wins):
        return np.array([np.r_[(w > self.hi).mean(0), (w < self.lo).mean(0)] for w in wins])

    def predict(self, wins):
        S = self._sig(wins)
        return np.abs(S[:, None, :] - self.cent[None]).sum(-1).argmin(1)


def make_models(seed=0):
    return {
        "Logistic reg.": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
        "RBF-SVM": make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale")),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=2),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                                 tree_method="hist", n_jobs=2, random_state=seed, eval_metric="mlogloss"),
    }


class TinyTCN:
    """Three dilated causal convolutions (kernel 3, dilations 1, 2, 4, ReLU), global average pooling and a softmax layer."""

    def __init__(self, cin, ncls, width=24, k=3, dil=(1, 2, 4), seed=0):
        rng = np.random.default_rng(seed)
        self.k, self.dil = k, dil
        dims = [cin] + [width] * len(dil)
        self.W = [rng.normal(0, np.sqrt(2 / (k * dims[i])), (k * dims[i], dims[i + 1])) for i in range(len(dil))]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dil))]
        self.Wo = rng.normal(0, np.sqrt(1 / width), (width, ncls)); self.bo = np.zeros(ncls)
        self.params = self.W + self.b + [self.Wo, self.bo]

    def _cols(self, x, d):
        B, L, C = x.shape; pad = d * (self.k - 1)
        xp = np.concatenate([np.zeros((B, pad, C)), x], 1)
        return np.concatenate([xp[:, j * d:j * d + L] for j in range(self.k)], 2)

    def forward(self, x):
        cache = []
        h = x
        for W, b, d in zip(self.W, self.b, self.dil):
            cols = self._cols(h, d)
            a = cols @ W + b
            cache.append((cols, a, h.shape))
            h = np.maximum(a, 0)
        g = h.mean(1)
        return g @ self.Wo + self.bo, (cache, h, g)

    def predict_proba(self, x, bs=512):
        out = []
        for s in range(0, len(x), bs):
            z, _ = self.forward(x[s:s + bs]); z -= z.max(1, keepdims=True); p = np.exp(z); out.append(p / p.sum(1, keepdims=True))
        return np.vstack(out)

    def grads(self, x, y):
        z, (cache, h, g) = self.forward(x)
        B, L = x.shape[0], h.shape[1]
        z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        loss = -np.mean(np.log(p[np.arange(B), y] + 1e-12))
        dz = p.copy(); dz[np.arange(B), y] -= 1; dz /= B
        gWo = g.T @ dz; gbo = dz.sum(0)
        dh = np.repeat((dz @ self.Wo.T)[:, None, :] / L, L, 1)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            cols, a, hshape = cache[i]
            da = dh * (a > 0)
            gW[i] = cols.reshape(-1, cols.shape[2]).T @ da.reshape(-1, da.shape[2]); gb[i] = da.sum((0, 1))
            if i > 0:
                dcols = da @ self.W[i].T
                d = self.dil[i]; Bn, Ln, C = hshape; pad = d * (self.k - 1)
                dxp = np.zeros((Bn, Ln + pad, C))
                for j in range(self.k):
                    dxp[:, j * d:j * d + Ln] += dcols[:, :, j * C:(j + 1) * C]
                dh = dxp[:, pad:]
        return loss, gW + gb + [gWo, gbo]

    def fit(self, x, y, epochs=60, bs=64, lr=3e-3, wd=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        m = [np.zeros_like(p) for p in self.params]; v = [np.zeros_like(p) for p in self.params]; t = 0
        for ep in range(epochs):
            perm = rng.permutation(len(x))
            for s in range(0, len(x), bs):
                idx = perm[s:s + bs]
                _, gs = self.grads(x[idx], y[idx]); t += 1
                for p, g, mi, vi in zip(self.params, gs, m, v):
                    g = g + wd * p
                    mi *= 0.9; mi += 0.1 * g; vi *= 0.999; vi += 0.001 * g * g
                    p -= lr * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
        return self


def gradcheck():
    rng = np.random.default_rng(1)
    net = TinyTCN(3, 4, width=5, seed=2)
    x = rng.normal(size=(4, 10, 3)); y = rng.integers(0, 4, 4)
    _, gs = net.grads(x, y)
    err = []
    for p, g in zip(net.params, gs):
        for _ in range(5):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]; p[idx] = old + 1e-5; lp, _ = net.grads(x, y); p[idx] = old - 1e-5; lm, _ = net.grads(x, y); p[idx] = old
            err.append(abs((lp - lm) / 2e-5 - g[idx]) / (abs(g[idx]) + 1e-8 + abs((lp - lm) / 2e-5)))
    return max(err)
