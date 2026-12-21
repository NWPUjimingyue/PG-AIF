"""Knowledge ablation, loss of a sensor, matched online detectors and sensitivity to the temperature, the
pseudo-count and the seed (Sections 5.4 and 5.6, Fig. 6 and Tables 6 and 7); writes results/extra_results.json."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import time  # noqa: E402

import numpy as np  # noqa: E402

import experiments as ex  # noqa: E402
import extra  # noqa: E402
import sim  # noqa: E402

X, R, Z, meta = ex.load()
res = {}
t0 = time.time()
for prot in ["iid", "magnitude"]:
    ab = extra.ablation(X, R, Z, meta, prot)
    res["ablation_" + prot] = ab
    print(f"ablation, {prot} ({time.time() - t0:.0f} s)")
    for k, v in ab.items():
        d = v["detection"]
        print(f"  {k:36s} event macro-F1 {v['macro_f1'] * 100:6.2f} [{v['ci'][0] * 100:.2f}, {v['ci'][1] * 100:.2f}]"
              f"  frame F1 {v['det_f1'] * 100:6.2f}  FA/h {d['fa_per_h']:7.1f}  delay {d['delay']:.3f} s  T {v['T']:.2f}"
              f"  recall actuator {v['recall'][5] * 100:.1f} payload {v['recall'][6] * 100:.1f}")
sl, m = extra.sensor_loss(X, Z, meta, "iid")
res["sensor_loss"] = sl
print(f"loss of a sensor, IID ({time.time() - t0:.0f} s)")
for b, v in sl.items():
    print("  ", b, {k: (round(x * 100, 2) if k != "channels" else x) for k, x in v.items()})
for prot in ["iid", "mission", "magnitude"]:
    oc = extra.online_comparators(X, Z, meta, prot)
    res["online_" + prot] = oc
    print(f"online detectors, {prot} ({time.time() - t0:.0f} s)")
    for k, v in oc.items():
        if not isinstance(v, dict):
            print("  ", k, v)
            continue
        d = v["detection"]
        line = (f"  {k:22s} P {d['precision'] * 100:6.2f} R {d['recall'] * 100:6.2f} F1 {d['f1'] * 100:6.2f}"
                f" event recall {d['event_recall'] * 100:5.1f} delay {d['delay']:.3f} s FA/h {d['fa_per_h']:8.1f}")
        if "macro_f1" in v:
            line += f" event macro-F1 {v['macro_f1'] * 100:.2f}"
        if "alarm_isolation" in v:
            ai = v["alarm_isolation"]
            line += f" | first-alarm isolation {ai['first_alarm_acc'] * 100:.1f}% correct after {ai['correct_delay']:.3f} s"
        print(line)
for prot in ["iid", "magnitude"]:
    se = extra.sensitivity(X, Z, meta, prot)
    res["sensitivity_" + prot] = se
    print(f"sensitivity, {prot} ({time.time() - t0:.0f} s)")
    for f, v in se["T"].items():
        d = v["detection"]
        print(f"  T x {f:<5} T {v['T']:6.2f} macro-F1 {v['macro_f1'] * 100:6.2f} F1 {d['f1'] * 100:6.2f} FA/h {d['fa_per_h']:7.1f} delay {d['delay']:.3f} gamma {v['gamma']}")
    for ps, v in se["pseudo"].items():
        d = v["detection"]; lp = v["lumped"]
        print(f"  pseudo {ps:<5} kappa_c0 {v['kappa_c0']:.2f} kappa_0c {v['kappa_0c']:.2f} phi0 {lp['phi0']:.4f} phia {lp['phia']:.4f}"
              f" rho {lp['rho']:.4f} xi_min {v['xi_min']:.3f} | macro-F1 {v['macro_f1'] * 100:6.2f} F1 {d['f1'] * 100:6.2f}"
              f" FA/h {d['fa_per_h']:7.1f} delay {d['delay']:.3f} gamma {v['gamma']}")
for prot in ex.PROTOCOLS:
    sr = extra.seed_runs(X, Z, meta, prot)
    res["seeds_" + prot] = sr
    print(f"seeds, {prot} ({time.time() - t0:.0f} s)", {k: f"{np.mean(v) * 100:.2f} +- {np.std(v, ddof=1) * 100:.2f}" for k, v in sr.items()})
ex.save("extra_results.json", res)
print("written:", ex.RESULTS + "/extra_results.json")
