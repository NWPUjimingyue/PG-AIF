"""Isolation over event intervals and online detection under the IID, held-out mission and held-out magnitude
protocols (Sections 5.2 and 5.4, Figs. 4 and 6). Fits PG-AIF, its instantaneous variant, logistic regression,
RBF-SVM, random forest, XGBoost and TinyTCN; writes results/main_results.json and data/post_<protocol>.npz."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import time  # noqa: E402

import experiments as ex  # noqa: E402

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
ex.save("main_results.json", allres)
print("written:", ex.RESULTS + "/main_results.json")
