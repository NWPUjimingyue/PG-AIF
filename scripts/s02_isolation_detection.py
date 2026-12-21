"""Isolation over event intervals and online detection under the IID, held-out mission and held-out magnitude
protocols (Sections 5.2 and 5.4, Figs. 4 and 6). Fits PG-AIF, its instantaneous variant, logistic regression,
RBF-SVM, random forest, XGBoost and TinyTCN; writes results/main_results.json and data/post_<protocol>.npz."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import time  # noqa: E402

import experiments as ex  # noqa: E402
import sim  # noqa: E402
ex.sim = sim

X, R, Z, meta = ex.load()
allres = {}
for prot in ex.PROTOCOLS:
    t0 = time.time()
    res, m, Xs = ex.main_protocol(X, Z, meta, prot)
    allres[prot] = res
    print(f"== {prot}  ({time.time() - t0:.0f} s)  train/val/test {res['n_train']}/{res['n_val']}/{res['n_test']}  T {res['T']:.2f}")
    for name, r in res["models"].items():
        line = f"  {name:22s} event macro-F1 {r['macro_f1'] * 100:6.2f} [{r['ci'][0] * 100:.2f}, {r['ci'][1] * 100:.2f}]"
        if "detection" in r:
            d = r["detection"]
            line += (f" | gamma {r['gamma']} P {d['precision'] * 100:.2f} R {d['recall'] * 100:.2f} F1 {d['f1'] * 100:.2f}"
                     f" event recall {d['event_recall'] * 100:.1f} delay {d['delay']:.3f} s FA/h {d['fa_per_h']:.1f}")
        print(line)
    print("  PG-AIF recall per state (%):", [round(v * 100, 1) for v in res["models"]["PG-AIF"]["recall"]])
    for name in ("PG-AIF", "PG-AIF instantaneous"):
        ai = res["models"][name]["alarm_isolation"]
        print(f"  {name}: isolated correctly at the first alarm {ai['first_alarm_acc'] * 100:.1f}%, correct isolation after"
              f" {ai['correct_delay']:.3f} s ({ai['correct_found'] * 100:.1f}% of events), alarm frames isolated correctly"
              f" {ai['alarm_frame_acc'] * 100:.1f}%, by class", {k: round(v * 100, 1) for k, v in ai['first_alarm_acc_class'].items()})
    mo = res["means_only_logistic"]
    print(f"  logistic regression on window means alone: macro-F1 {mo['macro_f1'] * 100:.2f}, recall (%)",
          [round(v * 100, 1) for v in mo["recall"]])
    print("  emission spread (summed log-variance) per state:", [round(v, 1) for v in res["emission_spread"]])
    if prot == "magnitude":
        import numpy as np
        y = res["y"]; p = res["models"]["PG-AIF"]["pred"]
        for c in (5, 6):
            print(f"  true {ex.sim.STATES[c]} isolated as", dict(zip(*[x.tolist() for x in np.unique(p[y == c], return_counts=True)])))
ex.save("main_results.json", allres)
print("written:", ex.RESULTS + "/main_results.json")
