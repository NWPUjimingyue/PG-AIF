"""Figs. 3 to 10 of the manuscript, drawn from results/ (written by scripts/02 to 04) and figures/uavfd_results.json.

Style: boxed axes with inward ticks, no grid, saturated colours in the default order of standard engineering plotting
software (green left out), black edges on filled marks and framed legends. Every colour is repeated by a marker, hatch
or line style, so each figure stays readable in greyscale.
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
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm, to_rgb  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# ------------------------------------------------------------------ palette
BLUE = "#0072BD"; ORANGE = "#D95319"; GOLD = "#B8860B"; PURPLE = "#7E2F8E"; RED = "#A2142F"; CYAN = "#1F8FD0"
BLACK = "#000000"; GRAY = "#6B6B6B"
SEQ = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#8DB8E0", "#2C6FB4", "#123E73", "#08203F"])
DIV = plt.get_cmap("RdBu_r")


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
MODELS7 = ["PG-AIF", "PG-AIF instantaneous", "Logistic reg.", "RBF-SVM", "Random forest", "XGBoost", "TinyTCN"]
SHORT = {"PG-AIF instantaneous": "PG-AIF instant."}
CLS = ["Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
CSTY = {"Wind": (BLUE, "o"), "Obstacle": (ORANGE, "s"), "Sensor": (GOLD, "^"), "GNSS drift": (PURPLE, "v"),
        "Actuator": (RED, "D"), "Payload": (CYAN, "P"), "W+S": (BLACK, "X"), "O+A": (GRAY, "*")}
WMETH = ["PG-AIF marginalized", "PG-AIF zero-filled", "Random forest imputed", "XGBoost imputed"]
WSTY = {"PG-AIF marginalized": (BLUE, "", None), "PG-AIF zero-filled": (BLUE, "////", "w"),
        "Random forest imputed": (PURPLE, "\\\\\\\\", "w"), "XGBoost imputed": (RED, "", None)}
S = ["Nominal", "Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
PROT = ["iid", "mission", "magnitude"]; PLAB = ["IID", "Held-out mission", "Held-out magnitude"]
DT = 0.05

# ------------------------------------------------------------------ data
D = os.environ.get("PGAIF_RESULTS", os.path.join(os.path.dirname(HERE), "results"))
mr = json.load(open(os.path.join(D, "main_results.json")))
xr = json.load(open(os.path.join(D, "extra_results.json")))
th = pickle.load(open(os.path.join(D, "theory.pkl"), "rb"))
iu = np.triu_indices(9, 1)
bcu, lre = th["bc_up"][iu], th["lr_error"][iu]
ev = th["event_rate"]
kb_ = float(th["kappa_bar"][1:, 0].max()); kap = math.log(th["phi"] / (1 - th["phi"]))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def heat(ax, M, rows, cols, fs=5.8):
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
    H = 5.02
    fig = plt.figure(figsize=(WC, H))
    x0, w, y0, h = 0.80, 2.10, 2.36, 2.62
    ax = fig.add_axes([x0 / WC, y0 / H, w / WC, h / H]); cax = fig.add_axes([(x0 + w + 0.07) / WC, y0 / H, 0.09 / WC, h / H])
    M = th["fingerprint"].T; norm = Normalize(-4, 4)
    im = ax.imshow(M, cmap=DIV, norm=norm, aspect="auto")
    for i in range(16):
        for j in range(9):
            ax.text(j, i, _fmt(M[i, j]), ha="center", va="center", fontsize=5.0, color=tcol(DIV(norm(M[i, j]))))
    ax.set_xticks(range(9)); ax.set_xticklabels(S, rotation=40, ha="right", rotation_mode="anchor", fontsize=6.6)
    ax.set_yticks(range(16)); ax.set_yticklabels(CHAN, fontsize=6.4); ax.tick_params(top=False, right=False, length=0, pad=1.5)
    for b in (3.5, 7.5, 11.5):
        ax.axhline(b, color="k", lw=0.9)
    trf = blended_transform_factory(ax.transAxes, ax.transData)
    for k, b in enumerate("DSCA"):
        ax.plot([-0.215, -0.215], [4 * k - 0.35, 4 * k + 3.35], color="k", lw=0.8, transform=trf, clip_on=False)
        ax.text(-0.27, 4 * k + 1.5, b, transform=trf, ha="center", va="center", fontsize=8)
    cb = fig.colorbar(im, cax=cax, ticks=[-4, -2, 0, 2, 4], extend="both")
    cb.ax.set_yticklabels([f"{t:g}".replace("-", "\u2212") for t in [-4, -2, 0, 2, 4]])
    cb.ax.tick_params(labelsize=6.5, direction="in", length=2.5); cb.outline.set_linewidth(0.7)
    cb.set_label("Standardized class mean", fontsize=7, labelpad=2)
    # faithfulness of the block attribution
    f = th["faithfulness"]
    ax2 = fig.add_axes([0.80 / WC, 0.62 / H, 2.40 / WC, 1.00 / H])
    base = np.mean([x[2] for x in f if x[0] == "top"])
    rows = [("None", None), ("Last-ranked", "bottom"), ("Second or third", "random"), ("First-ranked", "top")]
    for k, (lab, role) in enumerate(rows):
        r = [x for x in f if x[0] == role] if role else None
        share = base if role is None else np.mean([x[3] for x in r])
        c = BLUE if role != "top" else ORANGE
        ax2.barh(k, share, 0.58, color=c, edgecolor="k", lw=0.6, hatch="" if role != "top" else "////", zorder=2)
        txt = f"{share:.3f}" if role is None else f"{share:.3f} ({100 * np.mean([x[4] for x in r]):.2f}%)"
        ax2.text(share + 0.015, k, txt, va="center", ha="left", fontsize=6.6)
    ax2.set_yticks(range(4)); ax2.set_yticklabels([r[0] for r in rows], fontsize=6.8); ax2.set_ylim(3.5, -0.5)
    ax2.set_xlim(0, 1.30); ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Posterior share of the isolated state", labelpad=1.5); ax2.set_ylabel("Withdrawn block", labelpad=2)
    ax2.tick_params(axis="y", length=0)
    sublabel(fig, [ax], 1.80, ["(a) Class-conditional signatures"], fontsize=7.8)
    sublabel(fig, [ax2], 0.02, ["(b) Deletion test of the block attribution"], fontsize=7.8)
    return fig


# ------------------------------------------------------------------ Fig. 6: online detection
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
    sty = {"Wind": (BLUE, "o", "-"), "Obstacle": (ORANGE, "s", "--"), "GNSS drift": (PURPLE, "^", "-."),
           "Actuator": (RED, "d", ":"), "Payload": (CYAN, "P", (0, (5, 1.5, 1, 1.5)))}
    names = {"Actuator": "Actuator degradation", "Obstacle": "Obstacle proximity", "Payload": "Payload shift"}
    for k, (c, mk, ls) in sty.items():
        ax_a.plot(tt, np.array(oc[k]), color=c, ls=ls, marker=mk, markevery=(4, 9), ms=3.4, mfc="w", mec=c, mew=0.9, lw=1.2,
                  label=names.get(k, k))
    ax_a.axhline(0.98, color="k", lw=0.8, ls=(0, (4, 2))); ax_a.text(3.80, 0.955, r"$\gamma$", ha="right", va="top", fontsize=7.5)
    ax_a.axvline(0, color="k", lw=0.8, ls=(0, (1.5, 1.5)))
    ax_a.set_xlim(-1, 4); ax_a.set_ylim(-0.03, 1.05)
    ax_a.set_xlabel("Time from onset (s)"); ax_a.set_ylabel(r"Mean detection score $P_k^{\rm d}$")
    frame_legend(ax_a.legend(loc="lower right", borderaxespad=0.4, fontsize=6.6, labelspacing=0.15))
    P, R, F, Dl, labs = [], [], [], [], []
    for p, pl in zip(PROT, PLAB):
        d = mr[p]["models"]["PG-AIF"]["detection"]
        P.append(100 * d["precision"]); R.append(100 * d["recall"]); F.append(100 * d["f1"]); Dl.append(d["delay"]); labs.append(pl)
    for c_ in CLS:
        d = mr["iid"]["models"]["PG-AIF"]["detection_per_class"][c_]
        P.append(100 * d["precision"]); R.append(100 * d["recall"]); F.append(100 * d["f1"]); Dl.append(d["delay"]); labs.append(c_)
    ypos = np.r_[np.arange(3), np.arange(8) + 3.6]; bh = 0.27
    PRF = [(BLUE, "", None), (ORANGE, "////", None), (GOLD, "", None)]
    for vals, off, (c, h, _) in zip((P, R, F), (-bh, 0, bh), PRF):
        ax_b.barh(ypos + off, vals, bh, color=c, edgecolor="k", hatch=h, lw=0.4, zorder=2)
    ax_b.axhline(3.0, color="k", lw=0.6, ls=(0, (4, 2)))
    ax_b.set_yticks(ypos); ax_b.set_yticklabels(labs, fontsize=6.8); ax_b.set_ylim(ypos[-1] + 0.55, -0.55); ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Percentage (%)"); ax_b.tick_params(axis="y", right=False, length=0)
    for yy, dd in zip(ypos, Dl):
        ax_b.text(1.025, yy, f"{dd:.2f}", transform=ax_b.get_yaxis_transform(), ha="left", va="center", fontsize=6.6)
    ax_b.text(1.025, 1.035, "Delay (s)", transform=ax_b.transAxes, ha="left", va="bottom", fontsize=6.6)
    frame_legend(ax_b.legend([bar_patch(c, h) for c, h, _ in PRF], ["Precision", "Recall", "F1"], loc="lower left",
                             bbox_to_anchor=(0.0, 1.01), ncol=3, borderaxespad=0.0, handlelength=1.4))
    # (c) false alarms and delay with and without the temporal prior
    bw = 0.32
    for gi, p in enumerate(("iid", "magnitude")):
        for k, (nm, fill, h) in enumerate((("PG-AIF", None, ""), ("PG-AIF instantaneous", "w", "////"))):
            d = xr["online_" + p][nm]["detection"]; x = gi + (k - 0.5) * bw
            hbar(ax_c, x, d["fa_per_h"], bw, BLUE, h, fill=fill)
            ax_c.text(x, d["fa_per_h"] * 1.18, f"{d['delay']:.2f} s", ha="center", va="bottom", fontsize=6.5)
    ax_c.set_yscale("log"); ax_c.set_ylim(10, 2e4); ax_c.set_xlim(-0.6, 1.6)
    ax_c.set_xticks([0, 1]); ax_c.set_xticklabels(["IID", "Held-out magnitude"]); ax_c.tick_params(axis="x", top=False, length=0)
    ax_c.set_ylabel("False alarms per hour")
    frame_legend(ax_c.legend([bar_patch(BLUE, ""), bar_patch(BLUE, "////", "w")], ["With temporal prior", "Without temporal prior"],
                             loc="upper right", fontsize=6.6, handlelength=1.4))
    # (d) PG-AIF against the CUSUM detector
    mets = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    for k, (nm, c, h, fill) in enumerate((("PG-AIF", BLUE, "", None), ("CUSUM", ORANGE, "\\\\\\\\", "w"))):
        d = xr["online_iid"][nm]["detection"]
        for j, (key, _) in enumerate(mets):
            x = j + (k - 0.5) * bw; v = 100 * d[key]
            hbar(ax_d, x, v, bw, c, h, fill=fill)
            ax_d.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3)
    ax_d.set_xticks(range(3)); ax_d.set_xticklabels([m[1] for m in mets]); ax_d.set_xlim(-0.6, 2.6)
    ax_d.set_ylim(0, 128); ax_d.set_yticks([0, 20, 40, 60, 80, 100]); ax_d.set_ylabel("Frame metric (%)")
    ax_d.tick_params(axis="x", top=False, length=0)
    frame_legend(ax_d.legend([bar_patch(BLUE, ""), bar_patch(ORANGE, "\\\\\\\\", "w")], ["PG-AIF", "CUSUM"], loc="upper center",
                             ncol=2, fontsize=6.6, handlelength=1.4))
    sublabel(fig, [ax_a, ax_b], ya - 0.62, ["(a) Mean detection score aligned on the onset", "(b) Alarm metrics per protocol and class"])
    sublabel(fig, [ax_c, ax_d], 0.02, ["(c) Effect of the temporal prior", "(d) Comparison with CUSUM, IID split"])
    return fig


# ------------------------------------------------------------------ Fig. 8: the two terms of the free energy
def fig_free_energy():
    PH, top, gap, bot = 1.30, 0.06, 0.78, 0.58
    H = top + 2 * PH + gap + bot
    fig = plt.figure(figsize=(WC, H))
    L, PW = 0.70, 2.68
    ax_a = fig.add_axes([L / WC, (H - top - PH) / H, PW / WC, PH / H]); ax_b = fig.add_axes([L / WC, bot / H, PW / WC, PH / H])
    tt = (np.arange(100) - 20) * DT; cc = th["acc_comp_curves"]
    sty = {"Wind": (BLUE, "o", "-"), "Obstacle": (ORANGE, "s", "--"), "GNSS drift": (PURPLE, "^", "-."),
           "Actuator": (RED, "d", ":"), "Payload": (CYAN, "P", (0, (5, 1.5, 1, 1.5)))}
    names = {"Actuator": "Actuator degradation", "Obstacle": "Obstacle proximity", "Payload": "Payload shift"}
    for k, (c, mk, ls) in sty.items():
        comp, acc = (np.asarray(v) for v in cc[k])
        kw = dict(color=c, ls=ls, marker=mk, markevery=(4, 9), ms=3.2, mfc="w", mec=c, mew=0.9, lw=1.15)
        ax_a.plot(tt, acc, label=names.get(k, k), **kw)
        ax_b.plot(tt, comp, **kw)
    for ax in (ax_a, ax_b):
        ax.axvline(0, color="k", lw=0.8, ls=(0, (1.5, 1.5))); ax.set_xlim(-1, 4); ax.set_xlabel("Time from onset (s)", labelpad=1)
    ax_a.axhline(0, color="k", lw=0.5)
    ax_a.set_ylim(-0.4, 4.2); ax_a.set_ylabel("Negative accuracy (nats)")
    ax_b.set_yscale("log"); ax_b.set_ylim(1e-3, 5); ax_b.set_yticks([1e-2, 1e-1, 1]); ax_b.set_ylabel("Complexity (nats)")
    frame_legend(ax_a.legend(loc="upper right", borderaxespad=0.4, fontsize=6.4, labelspacing=0.12))
    sublabel(fig, [ax_a], H - top - PH - 0.56, ["(a) Change of the negative accuracy"], fontsize=7.8)
    sublabel(fig, [ax_b], 0.02, [r"(b) Complexity $D_{\rm KL}(q_k\,\|\,m_k^{-})$"], fontsize=7.8)
    return fig


# ------------------------------------------------------------------ Fig. 7: episodes
def fig_episodes():
    EPI = [("Obstacle", "Obstacle proximity"), ("GNSS drift", "GNSS drift"), ("Actuator", "Actuator degradation")]
    PH, TOPL, GAPR, BOT = 1.14, 0.30, 0.62, 0.58
    H = TOPL + PH + GAPR + PH + BOT
    fig = plt.figure(figsize=(W2, H))
    L, R, GAPc = 0.62, 0.10, 0.58
    PW = (W2 - L - R - 2 * GAPc) / 3
    y_top = H - TOPL - PH; tk = np.arange(300) * DT; s0 = 10
    tops, bots = [], []
    for col, (key, title) in enumerate(EPI):
        e = th["episodes"][key]; x0 = L + col * (PW + GAPc)
        at = fig.add_axes([x0 / W2, y_top / H, PW / W2, PH / H]); ab = fig.add_axes([x0 / W2, BOT / H, PW / W2, PH / H])
        at.plot(tk[s0:], e["pd"][s0:], color=BLACK, lw=1.2, ls="-", zorder=3)
        at.plot(tk[s0:], e["qtrue"][s0:], color=RED, lw=1.3, ls=(0, (3.2, 1.4)), zorder=4)
        for b in "DSCA":
            c, ls, _ = BLOCK[b]
            ab.plot(tk[s0:], e["block"][s0:, "DSCA".index(b)], color=c, ls=ls, lw=0.95, zorder=3)
        ab.axhline(0, color="k", lw=0.5); ab.set_yscale("symlog", linthresh=1.0, linscale=0.8)
        ab.set_ylim(-45, 60); ab.set_yticks([-10, -1, 0, 1, 10]); ab.set_yticklabels(["\u221210", "\u22121", "0", "1", "10"])
        for ax in (at, ab):
            for xb in (e["k_on"] * DT, e["k_off"] * DT):
                ax.axvline(xb, color=GRAY, lw=0.8, ls=(0, (4, 2)), zorder=2)
            ax.set_xlim(0.5, 15); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15]); ax.set_xlabel("Time (s)", labelpad=1)
        at.set_ylim(-0.03, 1.06); at.set_yticks([0, 0.5, 1])
        if col == 0:
            at.set_ylabel("Posterior", labelpad=1); ab.set_ylabel(r"$\varepsilon_k^b(c)$ (nats)", labelpad=1)
        tops.append((at, f"({'abc'[col]}) {title}, $\\alpha={e['alpha']:.2f}$")); bots.append((ab, f"({'def'[col]}) Block evidence, {title.lower()}"))
    sublabel(fig, [a for a, _ in tops], y_top - 0.50, [t for _, t in tops], fontsize=7.8)
    sublabel(fig, [a for a, _ in bots], 0.03, [t.replace("gnss", "GNSS") for _, t in bots], fontsize=7.8)
    h1 = [Line2D([], [], color=BLACK, lw=1.2), Line2D([], [], color=RED, lw=1.3, ls=(0, (3.2, 1.4))), Line2D([], [], color=GRAY, lw=0.8, ls=(0, (4, 2)))]
    h2 = [Line2D([], [], color=BLOCK[b][0], ls=BLOCK[b][1], lw=1.0) for b in "DSCA"]
    labs = [r"Detection score $P_k^{\rm d}$", r"True-class posterior $q_k(c)$", "Intervention on/off"] + [BLOCK[b][2] for b in "DSCA"]
    frame_legend(fig.legend(h1 + h2, labs, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.01 / H), ncol=7, fontsize=6.8,
                            handlelength=2.0, columnspacing=1.0, borderpad=0.3))
    return fig


# ------------------------------------------------------------------ Fig. 3: theory checks
def fig_theory():
    PH, top, gap_rows, bot = 1.72, 0.10, 0.98, 0.64
    H = top + PH + gap_rows + PH + bot
    fig = plt.figure(figsize=(W2, H))
    L, R, GAP = 0.62, 0.12, 0.80
    PW = (W2 - L - R - GAP) / 2
    ya, yc = H - top - PH, bot
    ax_a, ax_b = [fig.add_axes([x / W2, ya / H, PW / W2, PH / H]) for x in (L, L + PW + GAP)]
    ax_c, ax_d = [fig.add_axes([x / W2, yc / H, PW / W2, PH / H]) for x in (L, L + PW + GAP)]
    for c_ in CLS:
        r = ev[ev[:, 0] == S.index(c_)]; col, mk = CSTY[c_]
        ax_a.plot(r[:, 1], r[:, 5], mk, ms=2.8, mfc="none", mec=col, mew=0.75, ls="none", zorder=3, label=c_)
    ax_a.axvline(th["xi_min"], color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax_a.text(th["xi_min"] * 1.12, 3.75, r"$\bar\xi_{\min}(\gamma)$", ha="left", va="center", fontsize=7.5)
    ax_a.set_xscale("symlog", linthresh=1.0, linscale=1.0); ax_a.set_xlim(-1, 30); ax_a.set_ylim(-0.1, 4.1); ax_a.set_yticks([0, 1, 2, 3, 4])
    ax_a.set_xticks([-1, 0, 1, 10]); ax_a.set_xticklabels(["\u22121", "0", "1", "10"])
    ax_a.set_xlabel(r"Early evidence rate $\bar\xi$ (nats per frame)"); ax_a.set_ylabel("First-detection delay (s)")
    frame_legend(ax_a.legend(loc="upper right", ncol=2, fontsize=6.3, handletextpad=0.1, columnspacing=0.6, labelspacing=0.12,
                             borderpad=0.3, markerscale=1.3))
    ee = np.where(lre > 0, lre, 3e-5)
    ax_b.plot(bcu[lre > 0], ee[lre > 0], "o", ms=3.4, mfc=BLUE, mec="k", mew=0.4, ls="none", zorder=3)
    ax_b.plot(bcu[lre == 0], ee[lre == 0], "o", ms=3.4, mfc="w", mec=BLUE, mew=0.9, ls="none", zorder=3)
    ax_b.text(0.10, 0.256, "Nominal\u2013GNSS drift", fontsize=6.6, ha="right", va="center")
    ax_b.text(0.62, 0.50, "Actuator\u2013Payload", fontsize=6.6, ha="right", va="bottom")
    ax_b.text(0.04, 0.93, f"Spearman $\\rho={spearman(bcu, lre):.2f}$", transform=ax_b.transAxes, fontsize=7.2, ha="left", va="top")
    ax_b.set_xscale("log"); ax_b.set_yscale("log"); ax_b.set_xlim(1e-8, 1.5); ax_b.set_ylim(1.5e-5, 3.0)
    ax_b.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$"); ax_b.set_ylabel("Likelihood-ratio error")
    ax_c.hist(th["prior_gain_true_vs_nominal"], bins=np.linspace(-13, 13, 105), color=BLUE, edgecolor="k", lw=0.3, zorder=2)
    ax_c.set_yscale("log")
    for x_, ls_ in ((kb_, (0, (4, 2))), (-kb_, (0, (4, 2))), (kap, (0, (1.5, 1.2)))):
        ax_c.axvline(x_, color="k", lw=0.9, ls=ls_, zorder=3)
    ax_c.text(kb_ - 0.3, 2.2e4, r"$\bar\kappa_{ij}$", ha="right", va="center", fontsize=7.5)
    ax_c.text(-kb_ + 0.3, 2.2e4, r"$-\bar\kappa_{ij}$", ha="left", va="center", fontsize=7.5)
    ax_c.text(kap + 0.35, 2.2e4, r"$\kappa$", ha="left", va="center", fontsize=7.5)
    ax_c.set_xlim(-13, 13); ax_c.set_ylim(0.7, 1e5)
    ax_c.set_xlabel(r"Prior gain $\log\{m_k^{-}(c)/m_k^{-}(0)\}$ (nats)"); ax_c.set_ylabel("Active frames")
    for b, mk in zip("DSCA", "os^D"):
        col = BLOCK[b][0]
        ax_d.plot(bcu, th["bc_up_without"][b][iu], mk, ms=3.2, mfc="none", mec=col, mew=0.9, ls="none", label=f"$b={{\\rm {b}}}$", zorder=3)
    ax_d.plot([1e-9, 2], [1e-9, 2], color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax_d.set_xscale("log"); ax_d.set_yscale("log"); ax_d.set_xlim(1e-8, 1.5); ax_d.set_ylim(1e-8, 1.5)
    ax_d.set_yticks([1e-6, 1e-4, 1e-2, 1]); ax_d.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$"); ax_d.set_ylabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}\setminus\{b\}}$")
    frame_legend(ax_d.legend(loc="lower right", fontsize=6.8, handletextpad=0.3, borderpad=0.3, labelspacing=0.15))
    sublabel(fig, [ax_a, ax_b], ya - 0.62, ["(a) Early evidence rate and detection delay", "(b) Bhattacharyya bound and frame error"])
    sublabel(fig, [ax_c, ax_d], 0.03, ["(c) Prior gain and its bounds", "(d) Bound under block withdrawal"])
    return fig


# ------------------------------------------------------------------ Fig. 9: knowledge ablation and block withdrawal
def fig_ablation():
    H = 3.05
    fig = plt.figure(figsize=(W2, H))
    B, PH, L, PW, GAP = 0.66, 2.10, 1.42, 2.46, 0.74
    ax_a = fig.add_axes([L / W2, B / H, PW / W2, PH / H]); ax_b = fig.add_axes([(L + PW + GAP) / W2, B / H, PW / W2, PH / H])
    full = 100 * xr["ablation_magnitude"]["Full PG-AIF"]["macro_f1"]
    cfg = [("No temporal prior", "Without temporal prior"),
           ("Full covariance in blocks", "Correlated channels\nwithin each block"),
           ("No block structure", "One covariance over all\nchannels, no blocks"),
           ("Raw sensor channels", "Raw sensor signals in\nplace of the evidence map")]
    for k, (key, lab) in enumerate(cfg):
        d = 100 * xr["ablation_magnitude"][key]["macro_f1"] - full
        ax_a.barh(k, d, 0.56, color=GRAY, edgecolor="k", lw=0.6, zorder=2)
        ax_a.text(d - 0.08, k, f"{d:.2f}".replace("-", "\u2212"), ha="right", va="center", fontsize=6.8)
    ax_a.axvline(0, color="k", lw=0.9)
    ax_a.set_yticks(range(len(cfg))); ax_a.set_yticklabels([c[1] for c in cfg], fontsize=6.8); ax_a.set_ylim(len(cfg) - 0.45, -0.75)
    ax_a.set_xlim(-5.0, 0.3); ax_a.set_xticks([-5, -4, -3, -2, -1, 0]); ax_a.set_xticklabels(["\u22125", "\u22124", "\u22123", "\u22122", "\u22121", "0"])
    ax_a.tick_params(axis="y", length=0)
    ax_a.set_xlabel("Change of event macro-F1 (points)")
    ax_a.text(0.02, 0.97, f"Full PG-AIF: {full:.2f}%", transform=ax_a.transAxes, ha="left", va="top", fontsize=7)
    groups = ["D", "S", "C", "A"]; gl = ["Dynamics", "Safety", "Consistency", "Actuation"]; bw = 0.19
    lab = {"PG-AIF marginalized": "PG-AIF, marginalized", "PG-AIF zero-filled": "PG-AIF, zero-filled",
           "Random forest imputed": "Random forest, mean-imputed", "XGBoost imputed": "XGBoost, mean-imputed"}
    for k, mth in enumerate(WMETH):
        c, h, fill = WSTY[mth]
        loss = [100 * (xr["withdrawal"]["none"][mth] - xr["withdrawal"][g][mth]) for g in groups]
        xs = np.arange(4) + (k - 1.5) * bw
        hbar(ax_b, xs, loss, bw, c, h, fill=fill)
    ax_b.set_xticks(range(4)); ax_b.set_xticklabels(gl); ax_b.set_xlabel("Withdrawn evidence block")
    ax_b.set_xlim(-0.55, 3.55); ax_b.set_ylim(0, 80); ax_b.set_yticks([0, 10, 20, 30, 40, 50, 60]); ax_b.set_ylabel("Drop of event macro-F1 (points)")
    ax_b.tick_params(axis="x", top=False, length=0)
    frame_legend(ax_b.legend([bar_patch(*WSTY[m][:2], WSTY[m][2]) for m in WMETH], [lab[m] for m in WMETH], loc="upper center", ncol=2,
                             fontsize=6.5, handlelength=1.4, columnspacing=0.7, handletextpad=0.3, borderpad=0.3))
    sublabel(fig, [ax_a, ax_b], 0.02, ["(a) Removal of physical knowledge, held-out magnitude", "(b) One evidence block withdrawn, IID split"])
    return fig


# ------------------------------------------------------------------ Fig. 10: UAV-FD (archived results of the original run)
def auroc(neg, pos):
    neg = np.asarray(neg); pos = np.asarray(pos)
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def roc(neg, pos):
    s = np.r_[neg, pos]; y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    th_ = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
    return np.array([[(s[y == 0] >= t).mean(), (s[y == 1] >= t).mean()] for t in th_])


def fig_uavfd():
    fd = json.load(open(os.path.join(HERE, "uavfd_results.json")))
    H = 2.36
    fig = plt.figure(figsize=(WC, H))
    B, PH, PW = 0.62, 1.50, 1.14
    ax_a = fig.add_axes([0.62 / WC, B / H, PW / WC, PH / H]); ax_b = fig.add_axes([2.28 / WC, B / H, PW / WC, PH / H])
    lab3 = ["Intact", "5% chip", "10% chip"]; keys = ["Normal", "5%", "10%"]; norm = PowerNorm(0.5, 0, 6)
    M = np.array(fd["confusion"]["instantaneous"])
    ax_a.imshow(M, cmap=SEQ, norm=norm, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax_a.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=7.5, color=tcol(SEQ(norm(M[i, j]))))
    ax_a.set_xticks(range(3)); ax_a.set_xticklabels(lab3, fontsize=6.6); ax_a.set_yticks(range(3)); ax_a.set_yticklabels(lab3, fontsize=6.6)
    ax_a.tick_params(top=False, right=False, length=0)
    ax_a.set_xlabel("Isolated propeller", labelpad=1); ax_a.set_ylabel("True propeller", labelpad=1)
    rng = np.random.default_rng(3)
    SI, ST = fd["flight_score"]["instantaneous"], fd["flight_score"]["temporal"]
    for g, key in enumerate(keys):
        for dat, c, mk, dx, fill in [(SI, ORANGE, "s", -0.18, "w"), (ST, BLUE, "o", 0.18, BLUE)]:
            v = np.array(dat[key]); xj = g + dx + rng.uniform(-0.06, 0.06, len(v))
            ax_b.plot(xj, v, mk, color=c, mfc=fill, mec=c, mew=0.9, ms=3.8, ls="none", zorder=3)
    ax_b.axhline(0.5, color="k", lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax_b.set_xticks(range(3)); ax_b.set_xticklabels(lab3, fontsize=6.6); ax_b.set_xlim(-0.5, 2.5); ax_b.set_ylim(-0.02, 1.05)
    ax_b.set_yticks([0, 0.5, 1.0]); ax_b.set_ylabel(r"Flight score $\bar P^{\rm d}$", labelpad=1); ax_b.tick_params(axis="x", top=False)
    hand = [Line2D([], [], marker="s", ls="none", mfc="w", mec=ORANGE, mew=0.9, ms=4), Line2D([], [], marker="o", ls="none", mfc=BLUE, mec=BLUE, ms=4)]
    frame_legend(ax_b.legend(hand, ["Instantaneous", "Temporal"], loc="lower right", fontsize=6.4, handletextpad=0.2, borderpad=0.3,
                             borderaxespad=0.35, labelspacing=0.2))
    sublabel(fig, [ax_a, ax_b], 0.02, ["(a) Instantaneous variant", "(b) Flight score per flight"], fontsize=7.6)
    return fig


FIGS = {"fig_isolation": fig_isolation, "fig_fingerprint": fig_fingerprint, "fig_online": fig_online,
        "fig_episodes": fig_episodes, "fig_theory": fig_theory, "fig_ablation": fig_ablation, "fig_uavfd": fig_uavfd,
        "fig_free_energy": fig_free_energy}
FIGNUM = {"fig_theory": 3, "fig_isolation": 4, "fig_fingerprint": 5, "fig_online": 6, "fig_episodes": 7, "fig_free_energy": 8,
          "fig_ablation": 9, "fig_uavfd": 10}

if __name__ == "__main__":
    for name in sorted(FIGS, key=FIGNUM.get):
        f = FIGS[name](); path = save(f, name); plt.close(f)
        print(f"Fig. {FIGNUM[name]}: {path}")
