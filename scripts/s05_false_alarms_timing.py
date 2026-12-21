"""Remaining numbers of the text: temperatures per protocol (Section 3.1), sources of the false alarms (Section 5.4),
cost of one frame of Algorithm 1 (Section 5.7) and the flight-level metrics of Table 6 that follow from the stored
UAV-FD results."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

import experiments as ex  # noqa: E402
import model  # noqa: E402
import sim  # noqa: E402

S = sim.STATES
main = json.load(open(os.path.join(ex.RESULTS, "main_results.json")))
print("Section 3.1, temperature T (integrated autocorrelation time) per protocol:",
      {p: round(main[p]["T"], 2) for p in ex.PROTOCOLS})

X, R, Z, meta = ex.load()
gamma = main["iid"]["models"]["PG-AIF"]["gamma"]
post = np.load(os.path.join(ex.DATA, "post_iid.npz"))
q, te = post["q"], post["te"]
al = (1 - q[..., 0]) >= gamma
keep = model.scored(Z[te], meta, te)
pos = Z[te] > 0
edges = al & ~np.concatenate([np.zeros((al.shape[0], 1), bool), al[:, :-1]], 1)
fa = edges & ~pos & keep
nomep = np.array([meta["state"][i] == 0 for i in te])[:, None] & np.ones_like(fa)
st = q[..., 1:].argmax(-1)[fa] + 1
print(f"Section 5.4, false-alarm onsets under the IID split: {int(fa.sum())}, in nominal episodes {int((fa & nomep).sum())},"
      f" before the onset of an abnormal episode {int((fa & ~nomep).sum())}; scored nominal hours {np.sum(~pos & keep) * sim.DT / 3600:.2f};"
      " isolated as:", {S[c]: int(n) for c, n in zip(*np.unique(st, return_counts=True))})
mis = np.array([meta["mission"][i] for i in te])[:, None] * np.ones_like(fa, dtype=int)
print("  by mission:", {sim.MISSIONS[k]: int(n) for k, n in zip(*np.unique(mis[fa], return_counts=True))})

tr, va, te_ = model.splits(meta, "iid")
Xs = model.Standardizer(X, Z, tr, meta["keep"])(X)
m = model.PGAIF(seed=0).fit(Xs, Z, tr, meta["keep"])
m.T = model.tau_int(m.loglik(Xs[tr]), meta, tr)
logA = np.log(m.A); lw = np.log(np.array(m.w)); prev = np.log(m.p0)
xs = Xs[te_[:20]].reshape(-1, 16)[:5000]
cpu = open("/proc/cpuinfo").read().split("model name")[1].split(":")[1].split("\n")[0].strip() if os.path.exists("/proc/cpuinfo") else platform.processor()
times = np.empty(len(xs))
for k, xk in enumerate(xs):          # one stream, frames processed one at a time, evidence to belief
    t1 = time.perf_counter()
    bll = m.block_loglik(xk[None])[0]
    llk = logsumexp(lw + bll.sum(-1), axis=-1) / m.T
    lp = logsumexp(prev[:, None] + logA, axis=0)
    j = lp + llk
    prev = j - logsumexp(j)
    times[k] = time.perf_counter() - t1
print(f"Section 5.7, one frame of Algorithm 1 on {cpu}, Python {platform.python_version()}, NumPy {np.__version__}: median"
      f" {1e3 * np.median(times):.3f} ms, 95th percentile {1e3 * np.percentile(times, 95):.2f} ms over {len(xs)} frames"
      " (machine dependent)")

fd = json.load(open(os.path.join(ROOT, "figures", "uavfd_results.json")))
for var in ("instantaneous", "temporal"):
    C = np.array(fd["confusion"][var], float)
    acc = np.trace(C) / C.sum()
    f1 = [2 * C[c, c] / (C[c].sum() + C[:, c].sum()) for c in range(3)]
    sc = fd["flight_score"][var]
    neg, pos_ = np.array(sc["Normal"]), np.array(sc["5%"] + sc["10%"])
    tp = np.sum(pos_ > 0.5); fp = np.sum(neg > 0.5); fn = np.sum(pos_ <= 0.5)      # presence: flight score above 0.5
    auc = np.mean([(p > n_) + 0.5 * (p == n_) for p in pos_ for n_ in neg])
    t6 = fd["table6"][var]
    print(f"Table 6, {var}: accuracy {acc:.3f} (table {t6['accuracy']}), macro-F1 {np.mean(f1):.3f} (table {t6['macro_f1'][0]}),"
          f" presence F1 {2 * tp / (2 * tp + fp + fn):.3f} (table {t6['presence_f1'][0]}), AUROC {auc:.3f} (table {t6['auroc'][0]})")
    print(f"  Section 5.7, {var}: flight scores of the intact flights {np.round(np.sort(neg), 2).tolist()},"
          f" {int(np.sum(neg < 0.2))} of {len(neg)} below 0.2")
