"""Knowledge ablation and block withdrawal (Section 5.6, Fig. 8) and the matched online detectors (Section 5.4,
Fig. 6(c) and (d)); writes results/extra_results.json."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import time  # noqa: E402

import experiments as ex  # noqa: E402
import extra  # noqa: E402

X, R, Z, meta = ex.load()
res = {}
t0 = time.time()
for prot in ["iid", "magnitude"]:
    ab = extra.ablation(X, R, Z, meta, prot)
    res["ablation_" + prot] = ab
    print(f"ablation, {prot} ({time.time() - t0:.0f} s)")
    for k, v in ab.items():
        d = v["detection"]
        print(f"  {k:28s} event macro-F1 {v['macro_f1'] * 100:6.2f}  frame F1 {v['det_f1'] * 100:6.2f}"
              f"  FA/h {d['fa_per_h']:7.1f}  delay {d['delay']:.3f} s  T {v['T']:.2f}")
wd, m = extra.withdrawal(X, Z, meta, "iid")
res["withdrawal"] = wd
print(f"block withdrawal, IID ({time.time() - t0:.0f} s)")
for b, v in wd.items():
    print("  ", b, {k: round(x * 100, 2) for k, x in v.items()})
for prot in ["iid", "magnitude"]:
    oc = extra.online_comparators(X, Z, meta, prot)
    res["online_" + prot] = oc
    print(f"online detectors, {prot} ({time.time() - t0:.0f} s)")
    for k, v in oc.items():
        if not isinstance(v, dict):
            print("  ", k, v)
            continue
        d = v["detection"]
        print(f"  {k:22s} P {d['precision'] * 100:6.2f} R {d['recall'] * 100:6.2f} F1 {d['f1'] * 100:6.2f}"
              f" event recall {d['event_recall'] * 100:5.1f} delay {d['delay']:.3f} s FA/h {d['fa_per_h']:8.1f}"
              + (f" event macro-F1 {v['macro_f1'] * 100:.2f}" if "macro_f1" in v else ""))
ex.save("extra_results.json", res)
print("written:", ex.RESULTS + "/extra_results.json")
