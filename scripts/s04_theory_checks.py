"""Numerical checks of the theory on the assessor fitted under the IID split (Sections 3.2, 4.1 to 4.4 and 5.5,
Figs. 3, 5 and 7); writes results/theory.pkl and prints every number that these sections report."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import json  # noqa: E402
import pickle  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import experiments as ex  # noqa: E402
import sim  # noqa: E402
import theory  # noqa: E402

X, R, Z, meta = ex.load()
main = json.load(open(os.path.join(ex.RESULTS, "main_results.json")))
gamma = main["iid"]["models"]["PG-AIF"]["gamma"]
th, m = theory.analyse(X, Z, meta, gamma)
pickle.dump(th, open(os.path.join(ex.RESULTS, "theory.pkl"), "wb"))
S = sim.STATES
iu = np.triu_indices(9, 1)
off = ~np.eye(9, dtype=bool)

print("Section 4.1 (Theorem 1)")
print(f"  self-transitions {np.diag(th['A']).min():.4f} to {np.diag(th['A']).max():.4f}, smallest entry {th['A'].min():.2e}")
print(f"  kappa_bar over all pairs {th['kappa_bar'][off].min():.2f} to {th['kappa_bar'][off].max():.2f} nats")
print(f"  delta(A) {th['delta']:.4f}, memory time tau_A {th['tau_A']:.2f} s")
print(f"  median abnormal self-transition phi {th['phi']:.4f}, kappa {np.log(th['phi'] / (1 - th['phi'])):.2f} nats")
print(f"  least evidence rate for gamma = {gamma}: {th['xi_min']:.2f} nats per frame, without memory {th['xi_min_nomem']:.2f}")

print("Section 4.4 (numerical check)")
print(f"  temperature T {th['T']:.2f} frames, gamma {gamma}")
print(f"  largest prior gain over all pairs divided by kappa_bar: {th['prior_gain_max_ratio']:.4f}")
g = th["prior_gain_true_vs_nominal"]
print(f"  prior gain of the true state over nominal flight: {g.min():.2f} to {g.max():.2f} nats on {g.size} active frames")
ev = th["event_rate"]
below = ev[:, 1] < th["xi_min"]
print(f"  Spearman correlation of early evidence rate and delay over {len(ev)} events: {spearmanr(ev[:, 1], ev[:, 5])[0]:.2f}")
print(f"  {int(below.sum())} events below xi_min, by class:", {S[int(c)]: int(n) for c, n in zip(*np.unique(ev[below, 0], return_counts=True))})
print(f"  mean delay {np.nanmean(ev[below, 5]):.2f} s below xi_min against {np.nanmean(ev[~below, 5]):.2f} s for the others")
lo, up, err = th["bc_lo"], th["bc_up"], th["lr_error"]
print(f"  Spearman correlation of the BC bound and the single-frame LR error over 36 pairs: {spearmanr(up[iu], err[iu])[0]:.2f}")
for i, j in ((5, 6), (0, 4)):
    print(f"  {S[i]}-{S[j]}: BC between {lo[i, j]:.3f} and {up[i, j]:.3f}, LR error {err[i, j]:.3f}")
rest = [up[i, j] for i, j in zip(*iu) if (i, j) not in ((5, 6), (0, 4))]
print(f"  every other pair: bound at most {max(rest):.3f}")
print(f"  pairs whose LR error exceeds BC/2: {int(np.sum(err[iu] > 0.5 * up[iu]))} of 36")
print(f"  mean bound over the pairs with all blocks {up[iu].mean():.3f}, pairs above 0.1: {int((up[iu] > 0.1).sum())}")
for b in "DSCA":
    u = th["bc_up_without"][b][iu]
    print(f"  {b} withdrawn: mean bound {u.mean():.3f}, pairs above 0.1: {int((u > 0.1).sum())}, never below the full bound: {bool(np.all(u >= up[iu] - 1e-12))}")

print("Section 4.2 (Corollary 2), error 0.01")
for i, j in ((5, 6), (0, 4)):
    for bc in (lo[i, j], up[i, j]):
        suf = np.log(1 / 0.02) / np.log(1 / bc)
        print(f"  {S[i]}-{S[j]} BC {bc:.3f}: {suf:.1f} independent frames, {suf * th['T']:.0f} frames, {suf * th['T'] * sim.DT:.1f} s")

print("Section 5.5 (faithfulness of the block attribution)")
f = th["faithfulness"]
for role, name in (("top", "first-ranked"), ("random", "second or third, at random"), ("bottom", "last-ranked")):
    r = [x for x in f if x[0] == role]
    print(f"  {name:28s} n {len(r)}  share {np.mean([x[2] for x in r]):.3f} -> {np.mean([x[3] for x in r]):.3f}"
          f"  changed decisions {100 * np.mean([x[4] for x in r]):.2f}%")
print("Section 5.5 (episodes of Fig. 7)")
for k, e in th["episodes"].items():
    a, b = e["k_on"], e["k_off"]
    hit = np.flatnonzero(e["pd"][a:b] >= gamma)
    blk = e["block"][a:b]
    print(f"  {k:10s} alpha {e['alpha']:.2f}  alarm {hit[0] * sim.DT:.2f} s after onset" if len(hit) else f"  {k}: no alarm",
          f" largest block evidence {dict(zip('DSCA', np.round(blk.max(0), 1).tolist()))} nats,"
          f" largest score outside the event {max(e['pd'][10:a].max(), e['pd'][b + 5:].max()):.2f}")
print("Section 5.5 (accuracy and complexity aligned on the onset, Fig. 8)")
for k, (comp, acc) in th["acc_comp_curves"].items():
    comp = np.asarray(comp); acc = np.asarray(acc)
    print(f"  {k:10s} negative accuracy: peak {acc.max():.2f} nats at {(acc.argmax() - 20) * sim.DT:.2f} s, last 0.5 s {acc[-10:].mean():.2f};"
          f" complexity: before onset {comp[:20].mean():.4f}, peak {comp.max():.3f} at {(comp.argmax() - 20) * sim.DT:.2f} s,"
          f" last 0.5 s {comp[-10:].mean():.4f} nats")
print("written:", os.path.join(ex.RESULTS, "theory.pkl"))
