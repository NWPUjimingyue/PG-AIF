"""Seed runs of the instantaneous variant and of the residual signature (Table 6); adds them to results/extra_results.json."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import numpy as np  # noqa: E402

import experiments as ex  # noqa: E402
import extra  # noqa: E402

X, R, Z, meta = ex.load()
path = os.path.join(ex.RESULTS, "extra_results.json")
res = json.load(open(path))
for prot in ex.PROTOCOLS:
    sr = extra.seed_runs_variants(X, Z, meta, prot)
    res["seeds_" + prot].update(sr)
    print(prot, {k: f"{np.mean(v) * 100:.2f} +- {np.std(v, ddof=1) * 100:.2f}" for k, v in sr.items()})
ex.save("extra_results.json", res)
