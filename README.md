# PG-AIF: physics-grounded active inference for online isolation of UAV faults and disturbances

Code of the manuscript

> M. Ji, D. Zhao, Q. Pan and Y. Lyu, "Interpretable online isolation of faults and disturbances in unmanned aerial vehicles via physics-grounded active inference," submitted to *Aerospace Science and Technology*.

The repository contains the closed-loop quadrotor benchmark, the assessor, every comparison method, the numerical checks of the theory and the plotting scripts. Every simulation figure of the manuscript (Figs. 3 to 8) is regenerated from scratch by the scripts listed under [Reproducing the manuscript](#reproducing-the-manuscript), and the scripts print the numbers that Sections 2 to 5 report. Everything runs on a CPU.

## Method in brief

A fault and an exogenous disturbance raise the same tracking residual but call for different responses, so the monitor has to isolate the cause online. PG-AIF reads sixteen evidence channels grouped into four physical blocks, namely dynamics (D), geometric safety (S), sensing consistency (C) and actuation (A).

* **Generative model.** A Markov prior over nine operating states and a two-component Gaussian mixture per state whose covariance is block diagonal, so each component factorizes over the four blocks (Eq. (31)). A temperature equal to the integrated autocorrelation time of the evidence accounts for the correlation between frames.
* **Inference.** One forward recursion minimizes the variational free energy exactly (Lemma 2) and returns the isolated condition and the detection score at every frame. Its accuracy and complexity terms explain each decision by evidence block and prior (Eq. (41)).
* **Lost sensors.** Setting the factors of a missing block to one marginalizes it exactly (Lemma 1), without retraining or imputation.
* **Design limits.** The transition matrix bounds the confidence the prior can add and fixes the least evidence rate for an alarm (Theorem 1, Corollary 1). A block-wise Bhattacharyya bound ranks the conditions that the evidence confuses and gives the isolation time (Theorem 2, Corollary 2).

## Repository layout

| Path | Content |
|---|---|
| `pgaif/pgsim.c`, `pgaif/sim.py` | Closed-loop simulator (C, compiled on first import with gcc), missions, physical interventions, evidence map of Table 4, episode pool |
| `pgaif/model.py` | PG-AIF: block-structured mixture emission, exact withdrawal, forward recursion, temperature, protocols and metrics |
| `pgaif/comparators.py` | Logistic regression, RBF-SVM, random forest, XGBoost and TinyTCN on event windows |
| `pgaif/experiments.py` | Isolation and online detection under the three protocols |
| `pgaif/extra.py` | Knowledge ablation, block withdrawal, matched online detectors, bounds of Theorems 1 and 2 |
| `pgaif/theory.py` | Numerical checks of the theory, faithfulness of the block attribution, episodes of Fig. 7, accuracy and complexity of Fig. 8 |
| `scripts/` | Pipeline `s01` to `s06`, run in order by `run_all.sh` |
| `results/` | Summaries behind the figures and tables, as produced by the pipeline (`main_results.json`, `extra_results.json`, `theory.pkl`) |
| `figures/` | `make_figures.py` (Figs. 3 to 10), `style.py`, `uavfd_results.json`, TikZ sources of Figs. 1 and 2 |
| `tests/` | Checks of Lemmas 1 and 2, Theorem 1, Corollary 1, Theorem 2 and the simulator |

## Installation

```sh
pip install -r requirements.txt      # Python 3.11 or later, gcc for the simulator
python -m pytest -q tests            # 7 checks in a few seconds
```

The results in `results/` were produced with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, XGBoost 3.4.1 and Matplotlib 3.11.2 on x86-64 Linux.

## Quick start

Draw every result figure from the shipped summaries (a few seconds):

```sh
cd scripts && python s06_figures.py     # writes figures/pdf/fig_*.pdf
```

Rebuild everything from scratch (about 10 min on two CPU cores):

```sh
./run_all.sh
```

The episode pool (`data/pool.npz`, about 130 MB) and the per-frame posteriors are written to `data/` and are not tracked. The environment variables `PGAIF_DATA`, `PGAIF_RESULTS` and `PGAIF_FIGURES` redirect the three output folders.

## Reproducing the manuscript

| Manuscript | Script | Output |
|---|---|---|
| Section 2 (benchmark, Tables 1 to 4): 4,500 episodes, nominal RMS tracking errors, clearance to the background obstacles, losses of thrust and torque authority | `s01_make_pool.py` | `data/pool.npz`, printed values |
| Sections 5.2 and 5.4: event macro-F1 with bootstrap intervals, recall and confusion of the seven models under the IID, held-out mission and held-out magnitude protocols; precision, recall, F1, delay and false alarms of the online alarm; Figs. 4 and 6(a), (b) | `s02_isolation_detection.py` | `results/main_results.json`, `data/post_*.npz` |
| Section 5.6 and Fig. 9: knowledge ablation and block withdrawal; Section 5.4 and Fig. 6(c), (d): PG-AIF, its instantaneous variant, XGBoost + HMM, XGBoost frame and CUSUM | `s03_ablation_withdrawal_online.py` | `results/extra_results.json` |
| Sections 4.1, 4.2 and 4.4, Fig. 3: self-transitions, saturation constants, Dobrushin coefficient, memory time, least evidence rate, prior gain, Spearman correlations, Bhattacharyya bounds with and without each block, isolation time; Section 5.3 and Fig. 5(a): class-conditional means; Section 5.5 and Figs. 5(b), 7 and 8: faithfulness of the block attribution, episodes, accuracy and complexity aligned on the onset | `s04_theory_checks.py` | `results/theory.pkl`, printed values |
| Section 3.1: temperature per protocol; Section 5.4: sources of the false alarms; Section 5.7: cost of one frame of Algorithm 1; Table 6: accuracy, macro-F1, presence F1 and AUROC from the flight-level results | `s05_false_alarms_timing.py` | printed values |
| Figs. 1 to 10 | `s06_figures.py` | `figures/pdf/` |

Every script prints the numbers of the sections it covers, so they can be compared with the manuscript line by line. The timing of Section 5.7 depends on the processor.

### Theory and code

| Result | Code | Test |
|---|---|---|
| Lemma 1, exact withdrawal of a block, Eq. (33) | `model.PGAIF.loglik(mask=...)` | `test_lemma1_withdrawal_is_the_marginal` |
| Lemma 2, exact update and free energy, Eqs. (35) to (37) | `model.PGAIF.filter` | `test_lemma2_recursion_is_the_exact_posterior` |
| Block evidence, Eq. (41) | `theory.dominant_block_terms` | |
| Theorem 1, bounded accumulation, Eqs. (44) and (45) | `extra.kappa_bar` | `test_theorem1_bounded_accumulation` |
| Corollary 1, prior term and least evidence rate, Eqs. (48) and (49) | `extra.gamma_fn`, `extra.xi_min` | `test_corollary1_prior_term_and_least_rate` |
| Theorem 2, isolability limit, Eq. (52) | `extra.bc_bounds`, `extra.pairwise_lr_error` | `test_theorem2_bound_and_monotonicity` |
| Corollary 2, isolation time, Eq. (55) | `scripts/s04_theory_checks.py` | |
| Temperature, Section 3.1 | `model.tau_int` | |

## Reproducibility

All random numbers come from fixed seeds (simulator seeds 20260918 to 20260922, model seed 0). On the platform above, `run_all.sh` reproduces the files in `results/` exactly, and the figures it draws are identical, pixel for pixel, to those of the manuscript. The simulator is compiled with `gcc -O3 -march=native`, so on another processor floating-point contraction can change the simulated trajectories in the last bits, and individual numbers may then differ slightly from the manuscript.

## Real flights (UAV-FD)

Section 5.7 validates the assessor on the public UAV-FD records of a hexarotor with chipped propellers (A. Baldini et al., ICUAS 2023; data at [doi:10.5281/zenodo.7648996](https://doi.org/10.5281/zenodo.7648996)). The records are not redistributed here. Fig. 10 and Table 6 are drawn from the flight-level results of that run, stored in `figures/uavfd_results.json` (confusion counts and flight scores of the instantaneous and temporal variants, and the bootstrap intervals of Table 6); `s05_false_alarms_timing.py` recomputes accuracy, macro-F1, presence F1 and AUROC from them. We thank A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi and A. Monteriù for releasing the UAV-FD dataset.

## License and citation

MIT License, see `LICENSE`. If you use this code, please cite the manuscript (see `CITATION.cff`).
