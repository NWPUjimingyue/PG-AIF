"""Figs. 3 to 8 of the manuscript, drawn from results/ (written by scripts/02 to 04).

Style: boxed axes with inward ticks, no grid, saturated colours without green, black edges on filled marks and framed
legends. Each operating condition keeps one colour, marker and line style in every figure, and the single conditions
share the colour of the evidence block that carries them (wind and dynamics, obstacle and safety, sensor and
consistency, actuator and actuation). PG-AIF is blue and the CUSUM comparator grey. Every colour is repeated by a
marker, hatch or line style, so each figure stays readable in greyscale.
"""
import json
import math
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style import plt, W2, WC, frame_legend, sublabel, save  # noqa: E402  (sets the rcParams)
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# ------------------------------------------------------------------ palette
BLUE = "#0072BD"; ORANGE = "#D95319"; GOLD = "#B8860B"; PURPLE = "#7E2F8E"; RED = "#A2142F"; BROWN = "#8C564B"
NAVY = "#123E73"; SKY = "#5B9BD5"; BLACK = "#000000"; GRAY = "#6B6B6B"
SEQ = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#8DB8E0", "#2C6FB4", NAVY, "#08203F"])
# diverging map that reuses the blue ramp of SEQ below zero and the warm colours of the palette above zero
DIV = LinearSegmentedColormap.from_list("div", ["#08203F", NAVY, "#2C6FB4", "#8DB8E0", "#FFFFFF",
                                                "#F2B08F", ORANGE, RED, "#5C0A1C"])


def lum(c):
    r, g, b = to_rgb(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def tcol(rgba):
    return "w" if lum(rgba[:3]) < 0.45 else "k"


def bar_patch(c, h, fill=None):
    return Patch(facecolor=fill or c, edgecolor="k" if fill is None else c, hatch=h, lw=0.6)


def hbar(ax, x, v, w, c, h="", fill=None, **kw):
    """Bar with a black edge; with fill='w' the bar is white with hatching in colour c."""
    if fill is None:
        ax.bar(x, v, w, color=c, edgecolor="k", hatch=h, lw=0.6, zorder=2, **kw)
    else:
        ax.bar(x, v, w, color=fill, edgecolor=c, hatch=h, lw=0.8, zorder=2, **kw)
        ax.bar(x, v, w, color="none", edgecolor="k", lw=0.6, zorder=3, **kw)


BLOCK = {"D": (BLUE, "-", "Dynamics (D)"), "S": (ORANGE, "--", "Safety (S)"), "C": (GOLD, "-.", "Consistency (C)"),
         "A": (PURPLE, ":", "Actuation (A)")}
MODELS7 = ["PG-AIF", "PG-AIF instantaneous", "Logistic reg.", "RBF-SVM", "Random forest", "XGBoost", "TinyTCN", "Residual signature"]
SHORT = {"PG-AIF instantaneous": "PG-AIF instant."}
CLS = ["Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
# one colour, marker and line style per operating condition, used in every figure
CLASS = {"Wind": (BLUE, "o", "-"), "Obstacle": (ORANGE, "s", "--"), "Sensor": (GOLD, "^", "-."),
         "GNSS drift": (RED, "v", (0, (3, 1.2, 1, 1.2, 1, 1.2))), "Actuator": (PURPLE, "D", ":"),
         "Payload": (BROWN, "P", (0, (5, 1.5, 1, 1.5))), "W+S": (BLACK, "X", "-"), "O+A": (GRAY, "*", "-")}
CSTY = {k: v[:2] for k, v in CLASS.items()}
CURVES = CLS
LONG = {"Actuator": "Actuator degradation", "Obstacle": "Obstacle proximity", "Payload": "Payload shift"}
S = ["Nominal", "Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
PROT = ["iid", "mission", "magnitude"]; PLAB = ["IID", "Held-out mission", "Held-out magnitude"]
DT = 0.05

# ------------------------------------------------------------------ data
D = os.environ.get("PGAIF_RESULTS", os.path.join(os.path.dirname(HERE), "results"))
mr = json.load(open(os.path.join(D, "main_results.json")))
xr = json.load(open(os.path.join(D, "extra_results.json")))
th = pickle.load(open(os.path.join(D, "theory.pkl"), "rb"))
iu = np.triu_indices(9, 1)
bcu, lre, lrs = th["bc_up"][iu], th["lr_error"][iu], th["lr_error_sampled"][iu]
ev = th["event_rate"]
k_up = float(th["kappa"][1:, 0].max()); k_lo = float(th["kappa"][0, 1:].max())


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def heat(ax, M, rows, cols, fs=7.0):
    norm = Normalize(0, 100)
    im = ax.imshow(M, cmap=SEQ, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=fs, color=tcol(SEQ(norm(M[i, j]))))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.tick_params(top=False, right=False, length=0)
    return im


def cbar(fig, ax, im, label_text, ticks, dx=0.08):
    p = ax.get_position(); W = fig.get_size_inches()[0]
    cx = fig.add_axes([p.x1 + dx / W, p.y0, 0.08 / W, p.height])
    cb = fig.colorbar(im, cax=cx, ticks=ticks)
    cb.ax.tick_params(labelsize=6.5, direction="in", length=2.5); cb.outline.set_linewidth(0.7)
    cb.set_label(label_text, fontsize=7, labelpad=1.5)
    return cb


# ------------------------------------------------------------------ Fig. 4: isolation
def fig_isolation():
    H, B, PH = 3.20, 0.78, 2.32
    fig = plt.figure(figsize=(W2, H))
    ax_a = fig.add_axes([0.76 / W2, B / H, 2.36 / W2, PH / H])
    ax_b = fig.add_axes([4.10 / W2, B / H, 2.36 / W2, PH / H])
    im = heat(ax_a, np.array(mr["iid"]["models"]["PG-AIF"]["confusion"]), S, S)
    ax_a.set_xlabel("Isolated state", labelpad=1); ax_a.set_ylabel("True state")
    rowlab = [SHORT.get(m, m) for m in MODELS7]
    heat(ax_b, np.array([100 * np.array(mr["magnitude"]["models"][m]["recall"]) for m in MODELS7]), rowlab, S)
    ax_b.set_xlabel("True state", labelpad=1)
    cbar(fig, ax_b, im, "Percentage (%)", [0, 25, 50, 75, 100])
    sublabel(fig, [ax_a, ax_b], 0.03, ["(a) Confusion matrix of PG-AIF, IID split", "(b) Recall per state, held-out magnitude"])
    return fig


# ------------------------------------------------------------------ Fig. 5: signatures and faithfulness
CHAN = [r"$e_p$", r"$e_v$", r"$e_a$", r"$e_\omega$", r"$d_{\min}$", r"$\rho_{\rm coll}$", r"$v_c$", r"$t_{\rm margin}$",
        r"$r_{\rm IG}$", r"$r_h$", r"$r_{\rm innov}$", r"$\sigma_{\rm sens}$", r"$u_{\rm effort}$", r"$r_{\rm cmd}$",
        r"$s_{\rm sat}$", r"$\Delta u$"]


def _fmt(v):
    s = "0.0" if abs(v) < 0.05 else (f"{v:.0f}" if abs(v) >= 9.95 else f"{v:.1f}")
    return s.replace("-", "\u2212")


def fig_fingerprint():
    H = 2.40
    fig = plt.figure(figsize=(W2, H))
    x0, w, y0, h = 0.78, 5.86, 0.24, 1.95
    ax = fig.add_axes([x0 / W2, y0 / H, w / W2, h / H]); cax = fig.add_axes([(x0 + w + 0.08) / W2, y0 / H, 0.09 / W2, h / H])
    M = th["fingerprint"]; norm = Normalize(-4, 4)
    im = ax.imshow(M, cmap=DIV, norm=norm, aspect="auto")
    for i in range(9):
        for j in range(16):
            ax.text(j, i, _fmt(M[i, j]), ha="center", va="center", fontsize=6.6, color=tcol(DIV(norm(M[i, j]))))
    ax.set_yticks(range(9)); ax.set_yticklabels(S, fontsize=7)
    ax.set_xticks(range(16)); ax.set_xticklabels(CHAN, fontsize=7.4); ax.tick_params(top=False, right=False, length=0, pad=1.5)
    for b in (3.5, 7.5, 11.5):
        ax.axvline(b, color="k", lw=0.9)
    trf = blended_transform_factory(ax.transData, ax.transAxes)
    for k, b in enumerate("DSCA"):
        ax.plot([4 * k - 0.35, 4 * k + 3.35], [1.045, 1.045], color="k", lw=0.8, transform=trf, clip_on=False)
        ax.text(4 * k + 1.5, 1.07, b, transform=trf, ha="center", va="bottom", fontsize=8)
    cb = fig.colorbar(im, cax=cax, ticks=[-4, -2, 0, 2, 4], extend="both")
    cb.ax.set_yticklabels([f"{t:g}".replace("-", "\u2212") for t in [-4, -2, 0, 2, 4]])
    cb.ax.tick_params(labelsize=6.8, direction="in", length=2.5); cb.outline.set_linewidth(0.7)
    cb.set_label("Standardized class mean", fontsize=7, labelpad=2)
    return fig


# ------------------------------------------------------------------ Fig. 8: the two terms of the free energy
def fig_free_energy():
    PH, top, gap, bot = 1.30, 0.50, 0.78, 0.58
    H = top + 2 * PH + gap + bot
    fig = plt.figure(figsize=(WC, H))
    L, PW = 0.70, 2.68
    ax_a = fig.add_axes([L / WC, (H - top - PH) / H, PW / WC, PH / H]); ax_b = fig.add_axes([L / WC, bot / H, PW / WC, PH / H])
    tt = (np.arange(100) - 20) * DT; cc = th["acc_comp_curves"]
    hs = []
    for k in CURVES:
        c, mk, ls = CLASS[k]
        comp, acc = (np.asarray(v) for v in cc[k])
        kw = dict(color=c, ls=ls, marker=mk, markevery=(4, 9), ms=2.9, mfc="w", mec=c, mew=0.9, lw=1.1)
        hs.append(ax_a.plot(tt, acc, **kw)[0])
        ax_b.plot(tt, comp, **kw)
    for ax in (ax_a, ax_b):
        ax.axvline(0, color="k", lw=0.8, ls=(0, (1.5, 1.5))); ax.set_xlim(-1, 4); ax.set_xlabel("Time from onset (s)", labelpad=1)
    ax_a.axhline(0, color="k", lw=0.5)
    ya = max(np.max(np.asarray(cc[k][1])) for k in CURVES)
    ax_a.set_ylim(-0.5, 1.12 * ya); ax_a.set_ylabel("Negative accuracy (nats)")
    ax_b.set_yscale("log"); ax_b.set_ylim(1e-3, 8); ax_b.set_yticks([1e-2, 1e-1, 1]); ax_b.set_ylabel("Complexity (nats)")
    frame_legend(fig.legend(hs, CURVES, loc="upper center", bbox_to_anchor=(0.5 + 0.06, 1.0 - 0.02 / H), ncol=4, fontsize=6.6,
                            handlelength=2.2, columnspacing=0.8, labelspacing=0.2, borderpad=0.3))
    sublabel(fig, [ax_a], H - top - PH - 0.56, ["(a) Change of the negative accuracy"], fontsize=7.8)
    sublabel(fig, [ax_b], 0.02, [r"(b) Complexity $D_{\rm KL}(q_k\,\|\,m_k^{-})$"], fontsize=7.8)
    return fig


# ------------------------------------------------------------------ Fig. 7: episodes
def fig_episodes():
    EPI = [("Obstacle", "Obstacle proximity"), ("GNSS drift", "GNSS drift"), ("Actuator", "Actuator degradation"),
           ("Actuator as payload", "Actuator degradation")]
    PH, TOPL, GAPR, BOT = 1.14, 0.42, 0.62, 0.58
    H = TOPL + PH + GAPR + PH + BOT
    fig = plt.figure(figsize=(W2, H))
    L, R, GAPc = 0.56, 0.08, 0.40
    PW = (W2 - L - R - 3 * GAPc) / 4
    y_top = H - TOPL - PH; tk = np.arange(300) * DT; s0 = 10
    tops, bots = [], []
    for col, (key, title) in enumerate(EPI):
        e = th["episodes"][key]; x0 = L + col * (PW + GAPc); fail = key == "Actuator as payload"
        cls = "Actuator" if key.startswith("Actuator") else key
        at = fig.add_axes([x0 / W2, y_top / H, PW / W2, PH / H]); ab = fig.add_axes([x0 / W2, BOT / H, PW / W2, PH / H])
        at.plot(tk[s0:], e["pd"][s0:], color=BLACK, lw=1.2, ls="-", zorder=3)
        at.plot(tk[s0:], e["qtrue"][s0:], color=CLASS[cls][0], lw=1.3, ls=(0, (3.2, 1.4)), zorder=4)
        if fail:
            at.plot(tk[s0:], e["qpay"][s0:], color=CLASS["Payload"][0], lw=1.3, ls=CLASS["Payload"][2], zorder=4)
        blk = (e["block_pay"] - e["block"]) if fail else e["block"]
        for b in "DSCA":
            c, ls, _ = BLOCK[b]
            ab.plot(tk[s0:], blk[s0:, "DSCA".index(b)], color=c, ls=ls, lw=0.95, zorder=3)
        ab.axhline(0, color="k", lw=0.5); ab.set_yscale("symlog", linthresh=1.0, linscale=0.8)
        ab.set_ylim(-300, 6000); ab.set_yticks([-100, -10, -1, 0, 1, 10, 100, 1000])
        ab.set_yticklabels(["\u2212100", "\u221210", "\u22121", "0", "1", "10", "100", "1000"], fontsize=6.3)
        for ax in (at, ab):
            for xb in (e["k_on"] * DT, e["k_off"] * DT):
                ax.axvline(xb, color=GRAY, lw=0.8, ls=(0, (4, 2)), zorder=2)
            ax.set_xlim(0.5, 15); ax.set_xticks([1, 4, 7, 10, 13]); ax.set_xlabel("Time (s)", labelpad=1)
        at.set_ylim(-0.03, 1.06); at.set_yticks([0, 0.5, 1])
        if col == 0:
            at.set_ylabel("Posterior", labelpad=1); ab.set_ylabel(r"$\varepsilon_k^b(c)$ (nats)", labelpad=1)
        short = {"Obstacle proximity": "Obstacle", "Actuator degradation": "Actuator"}.get(title, title)
        lt = (f"({'abcd'[col]}) Actuator as payload, $\\alpha={e['alpha']:.2f}$" if fail else f"({'abcd'[col]}) {short}, $\\alpha={e['alpha']:.2f}$")
        lb = (f"({'efgh'[col]}) Payload over actuator" if fail else f"({'efgh'[col]}) Block evidence, {short.lower().replace('gnss', 'GNSS')}")
        tops.append((at, lt)); bots.append((ab, lb))
    sublabel(fig, [a for a, _ in tops], y_top - 0.50, [t for _, t in tops], fontsize=7.2)
    sublabel(fig, [a for a, _ in bots], 0.03, [t for _, t in bots], fontsize=7.2)
    qh = tuple(Line2D([], [], color=CLASS[k][0], lw=1.3, ls=(0, (3.2, 1.4))) for k in ("Obstacle", "GNSS drift", "Actuator"))
    h1 = [Line2D([], [], color=BLACK, lw=1.2), qh, Line2D([], [], color=CLASS["Payload"][0], lw=1.3, ls=CLASS["Payload"][2]),
          Line2D([], [], color=GRAY, lw=0.8, ls=(0, (4, 2)))]
    h2 = [Line2D([], [], color=BLOCK[b][0], ls=BLOCK[b][1], lw=1.0) for b in "DSCA"]
    labs = [r"Detection score $P_k^{\rm d}$", r"True-state posterior $q_k(c)$", r"Payload posterior $q_k(6)$", "Intervention on/off"] + \
        [BLOCK[b][2] for b in "DSCA"]
    frame_legend(fig.legend(h1 + h2, labs, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.01 / H), ncol=4, fontsize=6.8,
                            handlelength=2.0, columnspacing=1.0, borderpad=0.3, labelspacing=0.2,
                            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)}))
    return fig


# ------------------------------------------------------------------ Fig. 3: theory checks
def gamma_l(l, pa, p0):
    return np.logaddexp(np.log(pa) + l, np.log(1 - p0)) - np.logaddexp(np.log(1 - pa) + l, np.log(p0))


def pred_delay(xi, l0, gam, pa, p0, kmax=400):
    lg = np.log(gam / (1 - gam)); l = l0
    for k in range(1, kmax + 1):
        l = gamma_l(l, pa, p0) + xi
        if l >= lg:
            return (k - 1) * DT
    return np.nan


def fig_theory():
    PH, top, gap_rows, bot = 1.72, 0.10, 0.98, 0.64
    H = top + PH + gap_rows + PH + bot
    fig = plt.figure(figsize=(W2, H))
    L, R, GAP = 0.62, 0.12, 0.80
    PW = (W2 - L - R - GAP) / 2
    ya, yc = H - top - PH, bot
    ax_a, ax_b = [fig.add_axes([x / W2, ya / H, PW / W2, PH / H]) for x in (L, L + PW + GAP)]
    ax_c, ax_d = [fig.add_axes([x / W2, yc / H, PW / W2, PH / H]) for x in (L, L + PW + GAP)]
    lp = th["lumped"]; xm = th["xi_min"]
    for c_ in CLS:
        r = ev[ev[:, 0] == S.index(c_)]; col, mk = CSTY[c_]
        ax_a.plot(r[:, 1], r[:, 4], mk, ms=2.8, mfc="none", mec=col, mew=0.75, ls="none", zorder=3, label=c_)
    xg = np.r_[np.linspace(xm * 1.0005, 1, 200), np.logspace(0, 1.5, 60)]
    dg = np.array([pred_delay(x, th["pre_onset_logodds"], th["gamma"], lp["phia"], lp["phi0"]) for x in xg])
    ax_a.plot(xg, dg, color="k", lw=1.0, zorder=4, label="Corollary 1")
    ax_a.axvline(xm, color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax_a.text(xm - 0.006, 0.93, r"$\bar\xi_{\min}(\gamma)$", transform=ax_a.get_xaxis_transform(), ha="right", va="center", fontsize=7.5)
    ax_a.set_xscale("symlog", linthresh=0.1, linscale=0.6); ax_a.set_xlim(-1, 30)
    dmax = np.nanmax(ev[:, 4]); ax_a.set_ylim(-0.1, max(2.0, 1.05 * dmax))
    ax_a.set_xticks([-1, -0.1, 0, 0.1, 1, 10]); ax_a.set_xticklabels(["\u22121", "\u22120.1", "0", "0.1", "1", "10"])
    ax_a.set_xlabel(r"Early evidence rate $\bar\xi$ (nats per frame)"); ax_a.set_ylabel("First-detection delay (s)")
    frame_legend(ax_a.legend(loc="upper right", ncol=3, fontsize=6.1, handletextpad=0.1, columnspacing=0.5, labelspacing=0.12,
                             borderpad=0.3, markerscale=1.2, handlelength=1.2))
    floor = 3e-5
    et = np.where(lre > 0, lre, floor); es = np.where(lrs > 0, lrs, floor)
    ax_b.plot(bcu, et, "o", ms=3.4, mfc=BLUE, mec="k", mew=0.4, ls="none", zorder=3, label="Test frames")
    ax_b.plot(bcu, es, "s", ms=3.2, mfc="w", mec=ORANGE, mew=0.9, ls="none", zorder=4, label="Frames drawn from the emissions")
    xx = np.logspace(-9, 0.2, 20); ax_b.plot(xx, xx / 2, color="k", lw=0.9, ls=(0, (4, 2)), zorder=2, label=r"Theorem 2, $\frac{1}{2}\mathrm{BC}$")
    ax_b.set_xscale("log"); ax_b.set_yscale("log"); ax_b.set_xlim(1e-8, 1.5); ax_b.set_ylim(1.5e-5, 3.0)
    ax_b.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$"); ax_b.set_ylabel("Likelihood-ratio error")
    frame_legend(ax_b.legend(loc="upper left", fontsize=6.6, handletextpad=0.3, borderpad=0.3, labelspacing=0.15))
    g = th["prior_gain_true_vs_nominal"]
    ax_c.hist(g, bins=np.linspace(-13, 13, 105), color=BLUE, edgecolor="k", lw=0.3, zorder=2)
    ax_c.set_yscale("log")
    for x_ in (k_up, -k_lo):
        ax_c.axvline(x_, color="k", lw=0.9, ls=(0, (4, 2)), zorder=3)
    ax_c.text(k_up + 0.35, 2.2e4, r"$\kappa_{c0}$", ha="left", va="center", fontsize=7.5)
    ax_c.text(-k_lo + 0.35, 2.2e4, r"$-\kappa_{0c}$", ha="left", va="center", fontsize=7.5)
    ax_c.set_xlim(-13, 13); ax_c.set_ylim(0.7, 1e5)
    ax_c.set_xlabel(r"Prior gain $\log\{m_k^{-}(c)/m_k^{-}(0)\}$ (nats)"); ax_c.set_ylabel("Active frames")
    SEN = [("GNSS", BLUE, "o"), ("Accelerometer", ORANGE, "s"), ("Gyroscope", GOLD, "^"), ("Barometer", PURPLE, "D")]
    for k, col, mk in SEN:
        ax_d.plot(bcu, th["bc_up_sensor"][k][iu], mk, ms=3.2, mfc="none", mec=col, mew=0.9, ls="none", label=k, zorder=3)
    ax_d.plot([1e-9, 2], [1e-9, 2], color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax_d.set_xscale("log"); ax_d.set_yscale("log"); ax_d.set_xlim(1e-8, 1.5); ax_d.set_ylim(1e-8, 1.5)
    ax_d.set_yticks([1e-6, 1e-4, 1e-2, 1]); ax_d.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$, all channels")
    ax_d.set_ylabel("Bound, sensor withdrawn")
    frame_legend(ax_d.legend(loc="lower right", fontsize=6.8, handletextpad=0.3, borderpad=0.3, labelspacing=0.15))
    sublabel(fig, [ax_a, ax_b], ya - 0.62, ["(a) Early evidence rate and detection delay", "(b) Bhattacharyya bound and frame error"])
    sublabel(fig, [ax_c, ax_d], 0.03, ["(c) Prior gain and its bounds", "(d) Bound under the loss of a sensor"])
    return fig


# ------------------------------------------------------------------ Fig. 6: online detection
DET = [("PG-AIF", BLUE, "o"), ("PG-AIF instantaneous", SKY, "s"), ("XGBoost frame", GRAY, "^"), ("XGBoost + HMM", BLACK, "D"),
       ("CUSUM", BROWN, "v")]


def fig_online():
    PH, top, gap_rows, bot = 1.55, 0.30, 0.86, 0.58
    H = top + PH + gap_rows + PH + bot
    fig = plt.figure(figsize=(W2, H))
    L, R, GAP = 0.62, 0.52, 1.02
    PW = (W2 - L - R - GAP) / 2
    ya, yc = H - top - PH, bot
    ax_a, ax_b = [fig.add_axes([x / W2, ya / H, PW / W2, PH / H]) for x in (L, L + PW + GAP)]
    ax_c, ax_d = [fig.add_axes([x / W2, yc / H, PW / W2, PH / H]) for x in (L, L + PW + GAP)]
    oc = mr["iid"]["models"]["PG-AIF"]["onset_curves"]; tt = (np.arange(100) - 20) * DT
    gam = mr["iid"]["models"]["PG-AIF"]["gamma"]
    for k in CLS:
        c, mk, ls = CLASS[k]
        ax_a.plot(tt, np.array(oc[k]), color=c, ls=ls, marker=mk, markevery=(4, 9), ms=2.8, mfc="w", mec=c, mew=0.85, lw=1.1, label=k)
    ax_a.axhline(gam, color="k", lw=0.8, ls=(0, (4, 2))); ax_a.text(-0.92, gam + 0.03, r"$\gamma$", ha="left", va="bottom", fontsize=7.5)
    ax_a.axvline(0, color="k", lw=0.8, ls=(0, (1.5, 1.5)))
    ax_a.set_xlim(-1, 4); ax_a.set_ylim(-0.03, 1.05)
    ax_a.set_xlabel("Time from onset (s)"); ax_a.set_ylabel(r"Mean detection score $P_k^{\rm d}$")
    frame_legend(ax_a.legend(loc="lower right", borderaxespad=0.35, fontsize=6.1, labelspacing=0.12, ncol=2, columnspacing=0.5,
                             handlelength=1.8, handletextpad=0.3))
    rows = []
    for p, pl in zip(PROT, PLAB):
        d = mr[p]["models"]["PG-AIF"]["detection"]; rows.append((pl, d))
    for c_ in CLS:
        rows.append((c_, mr["iid"]["models"]["PG-AIF"]["detection_per_class"][c_]))
    ypos = np.r_[np.arange(3), np.arange(8) + 3.6]
    MK = [("precision", NAVY, "o", "Precision"), ("recall", BLUE, "^", "Recall"), ("f1", "w", "s", "F1")]
    for key, c, mk, lab in MK:
        v = [100 * d[key] for _, d in rows]
        ax_b.plot(v, ypos, mk, ms=3.6, mfc=c, mec="k" if c != "w" else BLUE, mew=0.8 if c != "w" else 1.1, ls="none", zorder=3, label=lab)
    lo = min(100 * min(d[k] for _, d in rows for k in ("precision", "recall", "f1")), 90)
    x0 = 10 * np.floor((lo - 3) / 10)
    for y in ypos:
        ax_b.axhline(y, color="#BDBDBD", lw=0.5, zorder=1)
    ax_b.axhline(3.0, color="k", lw=0.6, ls=(0, (4, 2)))
    ax_b.set_yticks(ypos); ax_b.set_yticklabels([r for r, _ in rows], fontsize=6.8); ax_b.set_ylim(ypos[-1] + 0.6, -0.6)
    ax_b.set_xlim(x0, 100.8); ax_b.set_xlabel("Percentage (%)"); ax_b.tick_params(axis="y", right=False, length=0)
    for yy, (_, d) in zip(ypos, rows):
        ax_b.text(1.025, yy, f"{d['delay']:.2f}", transform=ax_b.get_yaxis_transform(), ha="left", va="center", fontsize=6.6)
    ax_b.text(1.025, 1.035, "Delay (s)", transform=ax_b.transAxes, ha="left", va="bottom", fontsize=6.6)
    frame_legend(ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, borderaxespad=0.0, handlelength=1.2, fontsize=6.8))
    # (c) false alarms against delay for the five detectors, IID (filled) and held-out magnitude (open)
    for nm, c, mk in DET:
        for p, fill in (("iid", True), ("magnitude", False)):
            d = xr["online_" + p][nm]["detection"]
            ax_c.plot(d["delay"], max(d["fa_per_h"], 0.3), mk, ms=4.6, mfc=c if fill else "w", mec="k" if fill else c,
                      mew=0.6 if fill else 1.1, ls="none", zorder=3)
    ax_c.set_yscale("log"); ax_c.set_xlabel("Mean first-detection delay (s)"); ax_c.set_ylabel("False alarms per hour")
    hs = [Line2D([], [], marker=mk, ms=4.4, mfc=c, mec="k", mew=0.6, ls="none") for _, c, mk in DET]
    hs += [Line2D([], [], marker="o", ms=4.4, mfc="0.4", mec="k", mew=0.6, ls="none"),
           Line2D([], [], marker="o", ms=4.4, mfc="w", mec="0.4", mew=1.1, ls="none")]
    ax_c.set_ylim(0.2, 3e3); ax_c.text(0.02, 0.02, "zero false alarms at the lower edge", transform=ax_c.transAxes, ha="left",
                                       va="bottom", fontsize=6.2, color=GRAY)
    frame_legend(ax_c.legend(hs, [SHORT.get(n, n) for n, _, _ in DET] + ["IID", "Held-out magnitude"], loc="center right",
                             fontsize=6.2, ncol=2, handletextpad=0.2, columnspacing=0.6, labelspacing=0.15, borderpad=0.3))
    # (d) time from the onset to the first correctly isolated alarm, per condition
    METH = [("PG-AIF", BLUE, "", None), ("PG-AIF instantaneous", BLUE, "////", "w"), ("XGBoost + HMM", GRAY, "", None)]
    bw = 0.26
    for k, (nm, c, h, fill) in enumerate(METH):
        ai = mr["iid"]["models"][nm]["alarm_isolation"] if nm.startswith("PG-AIF") else xr["online_iid"][nm]["alarm_isolation"]
        v = [ai["correct_delay_class"][c_] for c_ in CLS]
        for j, vv in enumerate(v):
            hbar(ax_d, j + (k - 1) * bw, vv, bw, c, h, fill=fill)
    ax_d.set_xticks(range(8)); ax_d.set_xticklabels(CLS, rotation=30, ha="right", rotation_mode="anchor", fontsize=6.8)
    ax_d.set_xlim(-0.6, 7.6); ax_d.tick_params(axis="x", top=False, length=0)
    ax_d.set_ylabel("Correct isolation (s)")
    frame_legend(ax_d.legend([bar_patch(BLUE, ""), bar_patch(BLUE, "////", "w"), bar_patch(GRAY, "")],
                             ["PG-AIF", "PG-AIF instant.", "XGBoost + HMM"], loc="upper left", fontsize=6.6, handlelength=1.4))
    sublabel(fig, [ax_a, ax_b], ya - 0.62, ["(a) Mean detection score aligned on the onset", "(b) Alarm metrics per protocol and class"])
    sublabel(fig, [ax_c, ax_d], 0.02, ["(c) False alarms and delay of five detectors", "(d) Time to the first correct isolation, IID"])
    return fig


# ------------------------------------------------------------------ Fig. 9: ablation and loss of a sensor
ABL = ["Full PG-AIF", "One component", "Four components", "Full covariance in blocks", "No block structure", "Raw sensor channels",
       "Stationary prior", "Unit temperature", "Stationary prior, unit temperature"]
ABL_LAB = {"Full PG-AIF": "PG-AIF", "Full covariance in blocks": "Full covariance in blocks", "No block structure": "No block structure",
           "Stationary prior, unit temperature": "Stationary prior, $T=1$", "Unit temperature": "Markov prior, $T=1$"}
SL = [("PG-AIF marginalized", BLUE, "", None), ("PG-AIF nominal fill", BLUE, "////", "w"), ("Random forest imputed", GRAY, "", None),
      ("XGBoost imputed", BLACK, "\\\\\\\\", "w"), ("XGBoost sensor dropout", BROWN, "", None)]


def fig_ablation():
    PH, top, bot = 2.05, 0.62, 0.62
    H = top + PH + bot
    fig = plt.figure(figsize=(W2, H))
    L1, W1, L2, W2b = 1.86, 2.05, 4.62, 2.50
    ax_a = fig.add_axes([L1 / W2, bot / H, W1 / W2, PH / H]); ax_b = fig.add_axes([L2 / W2, bot / H, W2b / W2, PH / H])
    y = np.arange(len(ABL)); bh = 0.36
    for k, (p, c, h, fill) in enumerate((("iid", BLUE, "", None), ("magnitude", BLUE, "////", "w"))):
        v = [100 * xr["ablation_" + p][a]["macro_f1"] for a in ABL]
        for yy, vv in zip(y + (k - 0.5) * bh, v):
            if fill is None:
                ax_a.barh(yy, vv, bh, color=c, edgecolor="k", lw=0.6, zorder=2)
            else:
                ax_a.barh(yy, vv, bh, color="w", edgecolor=c, hatch=h, lw=0.8, zorder=2)
                ax_a.barh(yy, vv, bh, color="none", edgecolor="k", lw=0.6, zorder=3)
    ax_a.set_yticks(y); ax_a.set_yticklabels([ABL_LAB.get(a, a) for a in ABL], fontsize=6.8); ax_a.set_ylim(len(ABL) - 0.45, -0.55)
    ax_a.set_xlim(0, 100); ax_a.set_xlabel("Event macro-F1 (%)"); ax_a.tick_params(axis="y", right=False, length=0)
    frame_legend(ax_a.legend([bar_patch(BLUE, ""), bar_patch(BLUE, "////", "w")], ["IID", "Held-out magnitude"], loc="lower left",
                             bbox_to_anchor=(0.0, 1.01), ncol=2, borderaxespad=0.0, fontsize=6.8, handlelength=1.4))
    sens = ["none", "GNSS", "Accelerometer", "Gyroscope", "Barometer"]; slab = ["All sensors", "GNSS", "Accel.", "Gyro", "Barometer"]
    bw = 0.16
    for k, (nm, c, h, fill) in enumerate(SL):
        for j, sname in enumerate(sens):
            hbar(ax_b, j + (k - 2) * bw, 100 * xr["sensor_loss"][sname][nm], bw, c, h, fill=fill)
    ax_b.set_xticks(range(len(sens))); ax_b.set_xticklabels(slab, fontsize=7); ax_b.tick_params(axis="x", top=False, length=0)
    ax_b.set_xlim(-0.55, len(sens) - 0.45); ax_b.set_ylim(0, 112); ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Event macro-F1 (%)")
    frame_legend(ax_b.legend([bar_patch(c, h, fill) if fill else bar_patch(c, h) for _, c, h, fill in SL],
                             ["PG-AIF, marginalized", "PG-AIF, nominal fill", "Random forest, imputed", "XGBoost, imputed",
                              "XGBoost, sensor dropout"], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, borderaxespad=0.0,
                             fontsize=6.5, handlelength=1.3, columnspacing=0.8, labelspacing=0.15))
    sublabel(fig, [ax_a], 0.03, ["(a) Ablation of the physical knowledge"])
    sublabel(fig, [ax_b], 0.03, ["(b) Loss of a sensor, IID split"])
    return fig


FIGS = {"fig_isolation": fig_isolation, "fig_fingerprint": fig_fingerprint, "fig_online": fig_online,
        "fig_episodes": fig_episodes, "fig_theory": fig_theory, "fig_free_energy": fig_free_energy, "fig_ablation": fig_ablation}
FIGNUM = {"fig_theory": 3, "fig_isolation": 4, "fig_fingerprint": 5, "fig_online": 6, "fig_episodes": 7, "fig_free_energy": 8,
          "fig_ablation": 9}

if __name__ == "__main__":
    for name in sorted(FIGS, key=FIGNUM.get):
        f = FIGS[name](); path = save(f, name); plt.close(f)
        print(f"Fig. {FIGNUM[name]}: {path}")
