"""The simulator is deterministic, the labels follow the gate only and the evidence is finite."""
import numpy as np

import sim


def test_episode_is_deterministic_and_labelled_by_the_gate():
    for state in range(9):
        e1, r1, z1, m1, _ = sim.make_episode(1, state, sim.SEEDS[0], 0)
        e2, r2, z2, m2, _ = sim.make_episode(1, state, sim.SEEDS[0], 0)
        assert np.array_equal(e1, e2) and np.array_equal(z1, z2)
        assert e1.shape == (sim.K_EP, 16) and np.isfinite(e1).all()
        gate = np.zeros(sim.K_EP, bool); gate[m1["k_on"]:m1["k_off"]] = True
        assert np.array_equal(z1 > 0, gate & (state > 0))
        assert set(np.unique(z1)) <= {0, state}


def test_nominal_tracking_and_clearance():
    t = np.arange(sim.K_EP) * sim.DT
    for mis in range(5):
        pref, _, _ = sim.reference(mis, t)
        assert sim.obstacle_distances(pref).min() > 7.8
        _, _, _, _, out = sim.make_episode(mis, 0, sim.SEEDS[0], 0)
        assert np.sqrt(np.mean(np.sum((out[:, 23:26] - pref) ** 2, 1))) < 0.3
