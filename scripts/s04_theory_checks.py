"""Numerical checks of the theory on the assessor fitted under the IID split (Sections 3 and 4 and 5.5,
Figs. 3, 5, 7 and 8); writes results/theory.pkl and prints every number that these sections report."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import json  # noqa: E402
import pickle  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import experiments as ex  # noqa: E402
import extra  # noqa: E402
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
A, kp, lp = th["A"], th["kappa"], th["lumped"]

print("Section 3.1, initial belief p(z_1):", np.round(th["p0"], 5).tolist())
print("Section 4.1 (Theorem 1)")
print(f"  self-transitions {np.diag(A).min():.4f} to {np.diag(A).max():.4f}, nominal {A[0, 0]:.4f}, smallest entry {A.min():.2e}")
print(f"  kappa_c0 (true state over nominal) {kp[1:, 0].min():.2f} to {kp[1:, 0].max():.2f} nats;"
      f" kappa_0c {kp[0, 1:].min():.2f} to {kp[0, 1:].max():.2f}; all pairs {kp[off].min():.2f} to {kp[off].max():.2f}")
print(f"  largest prior gain over all pairs divided by kappa_ij: {th['prior_gain_max_ratio']:.4f}")
g = th["prior_gain_true_vs_nominal"]
print(f"  prior gain of the true state over nominal flight: {g.min():.2f} to {g.max():.2f} nats on {g.size} active frames;"
      f" share within 0.05 nats of kappa_c0: {np.mean(g > kp[1:, 0].max() - 0.05) * 100:.1f}%")
print("Section 4.1 (Corollary 1, lumped detection log-odds)")
print(f"  phi0 {lp['phi0']:.4f}, exits to nominal {lp['exit_min']:.5f} to {lp['exit_max']:.5f}, phia {lp['phia']:.4f}")
print(f"  kappa_a {lp['kappa_a']:.2f}, kappa_0 {lp['kappa_0']:.2f}, slope bound rho {lp['rho']:.4f}, memory time {th['tau_mem']:.2f} s")
print(f"  lumping error of the recursion: max {th['lumping_error']:.2e}, median {th['lumping_error_median']:.2e} nats")
print(f"  xi_min for gamma = {gamma}: {th['xi_min']:.3f} nats per frame, without memory {th['xi_min_nomem']:.2f}")
ox = th["onset_xi"]
print(f"  alarm onsets {ox.size}, lumped evidence at onset >= xi_min: {np.mean(ox >= th['xi_min']) * 100:.1f}%, min {ox.min():.3f}")
ev = th["event_rate"]   # c, early rate, l0, detected, delay, predicted delay, whole-interval rate
print(f"  median detection log-odds before onset {th['pre_onset_logodds']:.2f}")
below = ev[:, 1] < th["xi_min"]
fin = np.isfinite(ev[:, 5]) & ~below
print(f"  Spearman of early rate and delay over {len(ev)} events: {spearmanr(ev[:, 1], ev[:, 4])[0]:.2f}")
print(f"  {int(below.sum())} events with early rate below xi_min, by class:",
      {S[int(c)]: int(n) for c, n in zip(*np.unique(ev[below, 0], return_counts=True))},
      f"mean delay {np.nanmean(ev[below, 4]):.2f} s against {np.nanmean(ev[~below, 4]):.2f} s;"
      f" whole-interval rate of these events above xi_min: {np.mean(ev[below, 6] >= th['xi_min']) * 100:.0f}%")
err = ev[fin, 5] - ev[fin, 4]
print(f"  predicted delay for the {int(fin.sum())} others: Spearman {spearmanr(ev[fin, 5], ev[fin, 4])[0]:.2f},"
      f" median absolute error {np.median(np.abs(err)):.3f} s, within one frame {np.mean(np.abs(err) <= sim.DT + 1e-9) * 100:.1f}%,"
      f" within 0.1 s {np.mean(np.abs(err) <= 0.1 + 1e-9) * 100:.1f}%")
print("Section 4.2 (Theorem 2)")
lo, up, er, es = th["bc_lo"], th["bc_up"], th["lr_error"], th["lr_error_sampled"]
print(f"  frames drawn from the emissions: pairs with error above BC/2: {int(np.sum(es[iu] > 0.5 * up[iu]))} of 36,"
      f" largest error/(BC/2) {np.max(es[iu] / (0.5 * up[iu])):.3f}")
print(f"  test frames: pairs with error above BC/2: {int(np.sum(er[iu] > 0.5 * up[iu]))} of 36; Spearman of bound and test error"
      f" {spearmanr(up[iu], er[iu])[0]:.2f}, of bound and sampled error {spearmanr(up[iu], es[iu])[0]:.2f}")
order = np.argsort(-up[iu])
for r in order[:4]:
    i, j = iu[0][r], iu[1][r]
    print(f"  {S[i]}-{S[j]}: BC {lo[i, j]:.3f} to {up[i, j]:.3f}, sampled error {es[i, j]:.3f}, test error {er[i, j]:.3f}")
print(f"  every other pair: bound at most {up[iu][order[2]]:.3f}")
for k, u in th["bc_up_sensor"].items():
    u = u[iu]
    print(f"  {k} withdrawn: mean bound {u.mean():.3f} (all channels {up[iu].mean():.3f}), never below: {bool(np.all(u >= up[iu] - 1e-12))}")
for b in "DSCA":
    u = th["bc_up_block"][b][iu]
    print(f"  block {b} withdrawn: mean bound {u.mean():.3f}, never below: {bool(np.all(u >= up[iu] - 1e-12))}")
print("Section 4.2 (Corollary 2), error 0.01")
for r in order[:2]:
    i, j = iu[0][r], iu[1][r]
    suf = np.log(1 / 0.02) / np.log(1 / up[i, j])
    nec = np.log(1 / (4 * 0.01 * 0.99)) / (2 * np.log(1 / up[i, j]))
    print(f"  {S[i]}-{S[j]} bound {up[i, j]:.3f}: necessary {nec:.1f}, sufficient {suf:.1f} independent frames,"
          f" sufficient {suf * th['T'] * sim.DT:.1f} s")
print("Section 3.2 (exact attribution): mixture term share of the absolute evidence on active frames:",
      {k: round(v, 3) for k, v in th["mixture_share"].items()})
print("Section 5.5 (faithfulness)")
f = th["faithfulness"]
for role, name in (("top", "first-ranked"), ("random", "second or third, at random"), ("bottom", "last-ranked")):
    r = [x for x in f if x[0] == role]
    print(f"  PG-AIF {name:28s} n {len(r)}  share {np.mean([x[2] for x in r]):.3f} -> {np.mean([x[3] for x in r]):.3f}"
          f"  changed decisions {100 * np.mean([x[4] for x in r]):.2f}%")
sf = th["shap_faithfulness"]
for role in ("top", "random", "bottom"):
    r = [x for x in sf if x[0] == role]
    print(f"  XGBoost TreeSHAP {role:7s} n {len(r)}  changed decisions {100 * np.mean([x[2] for x in r]):.2f}%")
for cname in ("Obstacle + Actuator", "O+A"):
    pass
print("  PG-AIF top-block change rate per condition:",
      {S[c]: round(100 * np.mean([x[4] for x in f if x[0] == "top" and x[1] == c]), 1) for c in range(1, 9)
       if any(x[0] == "top" and x[1] == c for x in f)})
print("Section 5.5 (episodes of Fig. 7)")
for k, e in th["episodes"].items():
    a, b = e["k_on"], e["k_off"]
    hit = np.flatnonzero(e["pd"][a:b] >= gamma)
    pre = e["pd"][:a]; kpre = int(pre.argmax())
    print(f"  {k:20s} alpha {e['alpha']:.2f} mission {sim.MISSIONS[e['mission']]}, onset {a * sim.DT:.2f} s, end {b * sim.DT:.2f} s,"
          f" alarm {hit[0] * sim.DT:.2f} s after onset" if len(hit) else f"  {k}: no alarm",
          f"; largest score before onset {pre.max():.2f} at {kpre * sim.DT:.2f} s isolated as {S[e['chat'][kpre]]};"
          f" largest score after the end {e['pd'][b:].max() if b < len(e['pd']) else float('nan'):.2f};"
          f" block evidence max {dict(zip('DSCA', np.round(e['block'][a:b].max(0), 1).tolist()))}")
print("Section 5.5 (accuracy and complexity aligned on the onset, Fig. 8)")
for k, (comp, acc) in th["acc_comp_curves"].items():
    comp = np.asarray(comp); acc = np.asarray(acc)
    print(f"  {k:10s} negative accuracy: at onset {acc[20]:.2f}, one frame later {acc[21]:.2f}, peak {acc.max():.2f} at {(acc.argmax() - 20) * sim.DT:.2f} s;"
          f" complexity: before {comp[:20].mean():.4f}, peak {comp.max():.3f} at {(comp.argmax() - 20) * sim.DT:.2f} s, last 0.5 s {comp[-10:].mean():.4f}")
print("Fig. 5, fingerprint: nominal column range", np.round(th["fingerprint"][0].min(), 2), np.round(th["fingerprint"][0].max(), 2))
print("written:", os.path.join(ex.RESULTS, "theory.pkl"))
