"""Builds the benchmark of Section 2: 4,500 closed-loop episodes (5 missions x 9 operating states x 5 seeds x 20
repetitions) written to data/pool.npz, and prints the facts about the benchmark that Section 2 reports."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import time  # noqa: E402

import numpy as np  # noqa: E402

import experiments as ex  # noqa: E402
import sim  # noqa: E402

t0 = time.time()
os.makedirs(ex.DATA, exist_ok=True)
sim.make_pool(ex.POOL)
print(f"pool written to {ex.POOL} in {time.time() - t0:.0f} s")
E, R, Z, meta = ex.load()
print("evidence array", E.shape, "finite:", bool(np.isfinite(E).all()))

t = np.arange(sim.K_EP) * sim.DT
print("\nSection 2.2, clearance of every reference path to the tiled background obstacles (m):")
for mis in range(5):
    pref, _, _ = sim.reference(mis, t)
    print(f"  {sim.MISSIONS[mis]:16s} {sim.obstacle_distances(pref).min():.2f}")

print("\nSection 2.1, RMS tracking error of the true position over the 100 nominal episodes of each mission (m):")
for mis in range(5):
    se = []
    for seed in sim.SEEDS:
        for rep in range(20):
            e, raw, z, m, out = sim.make_episode(mis, 0, seed, rep)
            pref, _, _ = sim.reference(mis, t)
            se.append(np.sum((out[:, 23:26] - pref) ** 2, 1))
    print(f"  {sim.MISSIONS[mis]:16s} {np.sqrt(np.mean(se)):.3f}")

a = np.array([0.30, 0.95])
print("\nSection 2.2, loss of thrust authority over alpha in [0.30, 0.95]:", np.round(100 * (0.10 + 0.28 * a), 1), "%")
print("Section 2.2, loss on the affected torque channel:", np.round(100 * (0.22 + 0.38 * a), 1), "%")
lo, hi = np.array([0.30, 0.65]), np.array([0.80, 0.95])
print("Section 5.2, thrust-to-mass ratio relative to nominal flight: actuator degradation in training (alpha <= 0.65)",
      np.round(1 - (0.10 + 0.28 * lo[::-1]), 2), ", payload shift in training", np.round(1 / (1 + 0.12 + 0.28 * lo[::-1]), 2),
      ", payload shift with alpha > 0.8", np.round(1 / (1 + 0.12 + 0.28 * hi[::-1]), 2))
