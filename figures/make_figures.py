"""Figs. 3 to 9 of the manuscript, drawn from results/ (written by scripts/02 to 04) and figures/uavfd_results.json.

Palette: deep, formal tones (navy, steel blue, burnt orange, ochre, plum, wine, slate, charcoal), no green and no
pale fills. Every colour is repeated by a marker, hatch or line style, so each figure stays readable in greyscale.
Hatches are white on dark fills and black on mid-tone fills.
"""
import json
import math
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style import plt, W2, WC, label, frame_legend, kgrid, sublabel, save  # noqa: E402  (sets the rcParams)
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# ------------------------------------------------------------------ palette
NAVY = "#1F3B73"; STEEL = "#4A6FA5"; BURNT = "#C2602A"; OCHRE = "#A77F1F"
PLUM = "#6A3D8F"; WINE = "#9E1F32"; SLATE = "#66717E"; CHAR = "#2E2E2E"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ECF0F6", "#B4C4DC", "#6584B3", "#2A4A84", "#122850"])
DIV = LinearSegmentedColormap.from_list("div", ["#122850", "#3D5F99", "#A3B6D4", "#F4F4F4", "#E0A48D", "#B0452F", "#6B1912"])


def lum(c):
    r, g, b = to_rgb(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def hcol(c):
    """Hatch colour that stays visible on fill c."""
    return "w" if lum(c) < 0.30 else "k"


def tcol(rgba):
    return "w" if lum(rgba[:3]) < 0.45 else "k"


def bar_patch(c, h):
    return Patch(facecolor=c, edgecolor="k", hatch=h, hatchcolor=hcol(c), lw=0.5)


BLOCK = {"D": (NAVY, "-", "Dynamics (D)"), "S": (BURNT, "--", "Safety (S)"), "C": (OCHRE, "-.", "Consistency (C)"),
         "A": (PLUM, ":", "Actuation (A)")}
MODELS7 = ["PG-AIF", "PG-AIF instantaneous", "Logistic reg.", "RBF-SVM", "Random forest", "XGBoost", "TinyTCN"]
MSTY = {"PG-AIF": (NAVY, ""), "PG-AIF instantaneous": (STEEL, "...."), "Logistic reg.": (BURNT, "///"),
        "RBF-SVM": (OCHRE, ".."), "Random forest": (PLUM, "\\\\\\"), "XGBoost": (SLATE, "xx"), "TinyTCN": (WINE, "--")}
SHORT = {"PG-AIF instantaneous": "PG-AIF instant."}
DET = ["PG-AIF", "PG-AIF instantaneous", "XGBoost + HMM", "XGBoost frame", "CUSUM"]
DSTY = {"PG-AIF": (NAVY, "o", ""), "PG-AIF instantaneous": (STEEL, "s", "...."), "XGBoost + HMM": (WINE, "D", "xx"),
        "XGBoost frame": (PLUM, "^", "\\\\\\"), "CUSUM": (BURNT, "v", "--")}
CLS = ["Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
CSTY = {"Wind": (NAVY, "o"), "Obstacle": (BURNT, "s"), "Sensor": (OCHRE, "^"), "GNSS drift": (PLUM, "v"),
        "Actuator": (WINE, "D"), "Payload": (STEEL, "P"), "W+S": (CHAR, "X"), "O+A": (SLATE, "*")}
CFG = ["Full PG-AIF", "One component", "Four components", "Full covariance in blocks", "No block structure",
       "Raw sensor channels", "No temporal prior"]
CFGS = {"Full PG-AIF": (NAVY, "o"), "One component": (BURNT, "s"), "Four components": (OCHRE, "^"),
        "Full covariance in blocks": (PLUM, "D"), "No block structure": (STEEL, "v"), "Raw sensor channels": (WINE, "P"),
        "No temporal prior": (CHAR, "X")}
WMETH = ["PG-AIF marginalized", "PG-AIF zero-filled", "Random forest imputed", "XGBoost imputed"]
WSTY = {"PG-AIF marginalized": (NAVY, ""), "PG-AIF zero-filled": (STEEL, "...."), "Random forest imputed": (PLUM, "\\\\\\"),
        "XGBoost imputed": (SLATE, "xx")}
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


def two_axes(fig, H, L, R, GAP, PH, y):
    PW = (W2 - L - R - GAP) / 2
    return [fig.add_axes([x / W2, y / H, PW / W2, PH / H]) for x in (L, L + PW + GAP)]


def heat(ax, M, rows, cols, fs=5.6):
    norm = Normalize(0, 100)
    im = ax.imshow(M, cmap=SEQ, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=fs, color=tcol(SEQ(norm(M[i, j]))))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.tick_params(top=False, right=False, length=0)
    for x in np.arange(-0.5, M.shape[1], 1): ax.axvline(x, color="w", lw=0.5)
    for y in np.arange(-0.5, M.shape[0], 1): ax.axhline(y, color="w", lw=0.5)
    return im


def cbar(fig, ax, im, label_text, ticks):
    p = ax.get_position()
    cx = fig.add_axes([p.x1 + 0.07 / W2, p.y0, 0.08 / W2, p.height])
    cb = fig.colorbar(im, cax=cx, ticks=ticks)
    cb.ax.tick_params(labelsize=6.5, direction="in", length=2.5); cb.outline.set_linewidth(0.7)
    cb.set_label(label_text, fontsize=7, labelpad=1.5)


def hbar(ax, x, v, w, c, h, **kw):
    ax.bar(x, v, w, color=c, edgecolor="k", hatch=h, hatchcolor=hcol(c), lw=0.5, zorder=2, **kw)


# ------------------------------------------------------------------ isolation
def fig_isolation():
    PH, top, gap_rows, bot = 1.36, 0.40, 1.02, 0.74
    H = top + PH + gap_rows + PH + bot
    fig = plt.figure(figsize=(W2, H))
    L, R, GAP = 0.86, 0.58, 1.04
    ax_a, ax_b = two_axes(fig, H, L, R, GAP, PH, H - top - PH)
    ax_c, ax_d = two_axes(fig, H, L, R, GAP, PH, bot)
    rowlab = [SHORT.get(m, m) for m in MODELS7]
    im = heat(ax_a, np.array(mr["magnitude"]["models"]["PG-AIF"]["confusion"]), S, S)
    ax_a.set_xlabel("Isolated state", labelpad=1); ax_a.set_ylabel("True state")
    nb, bw = len(MODELS7), 0.115
    for k, m in enumerate(MODELS7):
        c, h = MSTY[m]
        for g, p in enumerate(PROT):
            d = mr[p]["models"][m]; v = 100 * d["macro_f1"]; lo, hi = 100 * np.array(d["ci"])
            x = g + (k - (nb - 1) / 2) * bw
            hbar(ax_b, x, v, bw, c, h)
            ax_b.errorbar(x, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none", ecolor="k", elinewidth=0.7, capsize=1.3, zorder=3)
    ax_b.set_xticks(range(3)); ax_b.set_xticklabels(PLAB); ax_b.set_ylim(0, 105); ax_b.set_xlim(-0.5, 2.5)
    ax_b.set_ylabel("Event macro-F1 (%)"); ax_b.tick_params(axis="x", top=False, length=0); kgrid(ax_b, "y")
    for ax, p in ((ax_c, "mission"), (ax_d, "magnitude")):
        heat(ax, np.array([100 * np.array(mr[p]["models"][m]["recall"]) for m in MODELS7]), rowlab, S)
    cbar(fig, ax_a, im, "Percentage (%)", [0, 25, 50, 75, 100]); cbar(fig, ax_d, im, "Percentage (%)", [0, 25, 50, 75, 100])
    frame_legend(fig.legend([bar_patch(*MSTY[m]) for m in MODELS7], rowlab, loc="upper center", ncol=7,
                            bbox_to_anchor=(0.5, 1 - 0.02 / H), handlelength=1.5, columnspacing=1.0, handletextpad=0.4))
    sublabel(fig, [ax_a, ax_b], H - top - PH - 0.84, ["(a) Confusion matrix of PG-AIF under the held-out magnitude",
                                                      "(b) Event macro-F1 of the seven models"])
    sublabel(fig, [ax_c, ax_d], bot - 0.72, ["(c) Recall per state under the held-out mission",
                                            "(d) Recall per state under the held-out magnitude"])
    return fig


# ------------------------------------------------------------------ fingerprint
CHAN = [r"$e_p$", r"$e_v$", r"$e_a$", r"$e_\omega$", r"$d_{\min}$", r"$\rho_{\rm coll}$", r"$v_c$", r"$t_{\rm margin}$",
        r"$r_{\rm IG}$", r"$r_h$", r"$r_{\rm innov}$", r"$\sigma_{\rm sens}$", r"$u_{\rm effort}$", r"$r_{\rm cmd}$",
        r"$s_{\rm sat}$", r"$\Delta u$"]


def _fmt(v):
    s = "0.0" if abs(v) < 0.05 else (f"{v:.0f}" if abs(v) >= 9.95 else f"{v:.1f}")
    return s.replace("-", "\u2212")


def fig_fingerprint():
    H = 3.45
    fig = plt.figure(figsize=(WC, H))
    x0, w, y0, h = 0.80, 2.10, 0.62, 2.76
    ax = fig.add_axes([x0 / WC, y0 / H, w / WC, h / H]); cax = fig.add_axes([(x0 + w + 0.07) / WC, y0 / H, 0.09 / WC, h / H])
    M = th["fingerprint"].T; norm = Normalize(-4, 4)
    im = ax.imshow(M, cmap=DIV, norm=norm, aspect="auto")
    for i in range(16):
        for j in range(9):
            ax.text(j, i, _fmt(M[i, j]), ha="center", va="center", fontsize=4.9, color=tcol(DIV(norm(M[i, j]))))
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
    return fig


# ------------------------------------------------------------------ online detection
def fig_online():
    PH, top, gap_rows, bot = 1.40, 0.42, 0.98, 0.60
    H = top + PH + gap_rows + PH + bot
    fig = plt.figure(figsize=(W2, H))
    ax_a, ax_b = two_axes(fig, H, 0.62, 0.52, 1.02, PH, H - top - PH)
    ax_c, ax_d = two_axes(fig, H, 0.62, 0.52, 1.02, PH, bot)
    oc = mr["iid"]["models"]["PG-AIF"]["onset_curves"]; tt = (np.arange(100) - 20) * DT
    sty = {"Wind": (NAVY, "o", "-"), "Obstacle": (BURNT, "s", "--"), "GNSS drift": (PLUM, "^", "-."),
           "Actuator": (WINE, "d", ":"), "Payload": (STEEL, "P", (0, (5, 1.5, 1, 1.5)))}
    names = {"Actuator": "Actuator degradation", "Obstacle": "Obstacle proximity", "Payload": "Payload shift"}
    for k, (c, mk, ls) in sty.items():
        ax_a.plot(tt, np.array(oc[k]), color=c, ls=ls, marker=mk, markevery=(4, 9), ms=3.4, mfc="w", mec=c, mew=0.9, lw=1.2,
                  label=names.get(k, k))
    ax_a.axhline(0.98, color="k", lw=0.8, ls=(0, (4, 2))); ax_a.text(3.95, 0.955, r"$\gamma$", ha="right", va="top", fontsize=7.5)
    ax_a.axvline(0, color="k", lw=0.8, ls=(0, (1.5, 1.5)))
    ax_a.set_xlim(-1, 4); ax_a.set_ylim(-0.03, 1.05)
    ax_a.set_xlabel("Time from onset (s)"); ax_a.set_ylabel(r"Mean detection score $P_k^{\rm d}$")
    frame_legend(ax_a.legend(loc="lower right", borderaxespad=0.4, fontsize=6.6, labelspacing=0.15)); kgrid(ax_a, "both")
    P, R, F, Dl, labs = [], [], [], [], []
    for p, pl in zip(PROT, PLAB):
        d = mr[p]["models"]["PG-AIF"]["detection"]
        P.append(100 * d["precision"]); R.append(100 * d["recall"]); F.append(100 * d["f1"]); Dl.append(d["delay"]); labs.append(pl)
    for c_ in CLS:
        d = mr["iid"]["models"]["PG-AIF"]["detection_per_class"][c_]
        P.append(100 * d["precision"]); R.append(100 * d["recall"]); F.append(100 * d["f1"]); Dl.append(d["delay"]); labs.append(c_)
    ypos = np.r_[np.arange(3), np.arange(8) + 3.6]; bh = 0.27
    PRF = [(NAVY, ""), (BURNT, "///"), (OCHRE, "")]
    for vals, off, (c, h) in zip((P, R, F), (-bh, 0, bh), PRF):
        ax_b.barh(ypos + off, vals, bh, color=c, edgecolor="k", hatch=h, hatchcolor=hcol(c), lw=0.4, zorder=2)
    ax_b.axhline(3.0, color="k", lw=0.6, ls=(0, (4, 2)))
    ax_b.set_yticks(ypos); ax_b.set_yticklabels(labs, fontsize=6.8); ax_b.set_ylim(ypos[-1] + 0.55, -0.55); ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Percentage (%)"); ax_b.tick_params(axis="y", right=False, length=0); kgrid(ax_b, "x")
    for yy, dd in zip(ypos, Dl):
        ax_b.text(1.025, yy, f"{dd:.2f}", transform=ax_b.get_yaxis_transform(), ha="left", va="center", fontsize=6.6)
    ax_b.text(1.025, 1.035, "Delay (s)", transform=ax_b.transAxes, ha="left", va="bottom", fontsize=6.6)
    frame_legend(ax_b.legend([bar_patch(c, h) for c, h in PRF], ["Precision", "Recall", "F1"], loc="lower left",
                             bbox_to_anchor=(0.0, 1.01), ncol=3, borderaxespad=0.0, handlelength=1.4))
    for nm in DET:
        c, mk, _ = DSTY[nm]; pts = []
        for p, fill in (("iid", c), ("magnitude", "w")):
            d = xr["online_" + p][nm]["detection"]
            ax_c.plot(d["fa_per_h"], d["delay"], mk, ms=5.0, mfc=fill, mec=c, mew=1.1, ls="none", zorder=3); pts.append((d["fa_per_h"], d["delay"]))
        ax_c.plot(*zip(*pts), color=c, lw=0.7, ls=":", zorder=2)
    ax_c.set_xscale("log"); ax_c.set_xlim(0.8, 3000); ax_c.set_ylim(0, 1.0); ax_c.set_yticks([0, 0.2, 0.4, 0.6])
    ax_c.set_xlabel("False alarms per hour"); ax_c.set_ylabel("Mean delay (s)"); kgrid(ax_c, "both")
    hc = [Line2D([], [], marker=DSTY[n][1], ls="none", mfc=DSTY[n][0], mec=DSTY[n][0], ms=5) for n in DET]
    hc += [Line2D([], [], marker="o", ls="none", mfc="k", mec="k", ms=5), Line2D([], [], marker="o", ls="none", mfc="w", mec="k", ms=5)]
    frame_legend(ax_c.legend(hc, [SHORT.get(n, n) for n in DET] + ["IID", "Held-out magnitude"], loc="upper center", ncol=2,
                             fontsize=6.4, handletextpad=0.2, columnspacing=0.8, borderpad=0.3, labelspacing=0.15))
    bw4 = 0.15
    for k, nm in enumerate(DET):
        c, mk, h = DSTY[nm]
        for gi, p in enumerate(("iid", "magnitude")):
            hbar(ax_d, gi + (k - 2) * bw4, 100 * xr["online_" + p][nm]["detection"]["f1"], bw4, c, h)
    ax_d.set_xticks([0, 1]); ax_d.set_xticklabels(["IID", "Held-out magnitude"]); ax_d.set_xlim(-0.5, 1.5)
    ax_d.set_ylim(0, 132); ax_d.set_yticks([0, 20, 40, 60, 80, 100]); ax_d.set_ylabel("Frame F1 (%)")
    ax_d.tick_params(axis="x", top=False, length=0); kgrid(ax_d, "y")
    frame_legend(ax_d.legend([bar_patch(DSTY[n][0], DSTY[n][2]) for n in DET], [SHORT.get(n, n) for n in DET], loc="upper center",
                             ncol=3, fontsize=6.6, handlelength=1.4, columnspacing=0.8, handletextpad=0.3, borderpad=0.3, labelspacing=0.15))
    sublabel(fig, [ax_a, ax_b], H - top - PH - 0.62, ["(a) Mean detection score aligned on the onset", "(b) Alarm metrics of PG-AIF per protocol and class"])
    sublabel(fig, [ax_c, ax_d], bot - 0.57, ["(c) False alarms and delay of the online detectors", "(d) Frame F1 of the online detectors"])
    return fig


# ------------------------------------------------------------------ episodes
def fig_episodes():
    EPI = [("Obstacle", "Obstacle proximity"), ("GNSS drift", "GNSS drift"), ("Actuator", "Actuator degradation")]
    PH, TOPL, TT, GAPR, BOT = 1.00, 0.30, 0.22, 0.62, 0.58
    H = TOPL + TT + PH + GAPR + PH + BOT
    fig = plt.figure(figsize=(W2, H))
    L, R, GAPc = 0.62, 0.10, 0.58
    PW = (W2 - L - R - 2 * GAPc) / 3
    y_top = H - TOPL - TT - PH; tk = np.arange(300) * DT; s0 = 10
    tops, bots = [], []
    for col, (key, title) in enumerate(EPI):
        e = th["episodes"][key]; x0 = L + col * (PW + GAPc)
        at = fig.add_axes([x0 / W2, y_top / H, PW / W2, PH / H]); ab = fig.add_axes([x0 / W2, BOT / H, PW / W2, PH / H])
        at.plot(tk[s0:], e["pd"][s0:], color=CHAR, lw=1.3, ls="-", zorder=3)
        at.plot(tk[s0:], e["qtrue"][s0:], color=WINE, lw=1.3, ls=(0, (3.2, 1.4)), zorder=4)
        for b in "DSCA":
            c, ls, _ = BLOCK[b]
            ab.plot(tk[s0:], e["block"][s0:, "DSCA".index(b)], color=c, ls=ls, lw=0.95, zorder=3)
        ab.axhline(0, color="k", lw=0.5); ab.set_yscale("symlog", linthresh=1.0, linscale=0.8)
        ab.set_ylim(-45, 60); ab.set_yticks([-10, -1, 0, 1, 10]); ab.set_yticklabels(["\u221210", "\u22121", "0", "1", "10"])
        for ax in (at, ab):
            for xb in (e["k_on"] * DT, e["k_off"] * DT):
                ax.axvline(xb, color=SLATE, lw=0.8, ls=(0, (4, 2)), zorder=2)
            ax.set_xlim(0.5, 15); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15]); ax.set_xlabel("Time (s)", labelpad=1); kgrid(ax, "y")
        at.set_ylim(-0.03, 1.06); at.set_yticks([0, 0.5, 1])
        if col == 0:
            at.set_ylabel("Posterior", labelpad=1); ab.set_ylabel(r"$\varepsilon_k^b(c)$ (nats)", labelpad=1)
        fig.text((x0 + PW / 2) / W2, (y_top + PH + 0.05) / H, f"{title}, $\\alpha={e['alpha']:.2f}$", ha="center", va="bottom", fontsize=8)
        tops.append(at); bots.append(ab)
    label(fig, tops, y_top - 0.50, letters="abc"); label(fig, bots, 0.03, letters="def")
    h1 = [Line2D([], [], color=CHAR, lw=1.3), Line2D([], [], color=WINE, lw=1.3, ls=(0, (3.2, 1.4))), Line2D([], [], color=SLATE, lw=0.8, ls=(0, (4, 2)))]
    h2 = [Line2D([], [], color=BLOCK[b][0], ls=BLOCK[b][1], lw=1.0) for b in "DSCA"]
    labs = [r"Detection score $P_k^{\rm d}$", r"True-class posterior $q_k(c)$", "Intervention on/off"] + [BLOCK[b][2] for b in "DSCA"]
    frame_legend(fig.legend(h1 + h2, labs, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.01 / H), ncol=7, fontsize=6.8,
                            handlelength=2.0, columnspacing=1.0, borderpad=0.3))
    return fig


# ------------------------------------------------------------------ theory checks
def fig_theory():
    PH, top, gap_rows, bot = 1.42, 0.40, 0.98, 0.64
    H = top + PH + gap_rows + PH + bot
    fig = plt.figure(figsize=(W2, H))
    ax_a, ax_b = two_axes(fig, H, 0.62, 0.12, 0.80, PH, H - top - PH)
    ax_c, ax_d = two_axes(fig, H, 0.62, 0.12, 0.80, PH, bot)
    for c_ in CLS:
        r = ev[ev[:, 0] == S.index(c_)]; col, mk = CSTY[c_]
        ax_a.plot(r[:, 1], r[:, 5], mk, ms=2.8, mfc="none", mec=col, mew=0.75, ls="none", zorder=3)
    ax_a.axvline(th["xi_min"], color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax_a.text(th["xi_min"] * 1.12, 3.75, r"$\bar\xi_{\min}(\gamma)$", ha="left", va="center", fontsize=7.5)
    ax_a.set_xscale("symlog", linthresh=1.0, linscale=1.0); ax_a.set_xlim(-1, 30); ax_a.set_ylim(-0.1, 4.1); ax_a.set_yticks([0, 1, 2, 3, 4])
    ax_a.set_xticks([-1, 0, 1, 10]); ax_a.set_xticklabels(["\u22121", "0", "1", "10"])
    ax_a.set_xlabel(r"Early evidence rate $\bar\xi$ (nats per frame)"); ax_a.set_ylabel("First-detection delay (s)"); kgrid(ax_a, "both")
    ee = np.where(lre > 0, lre, 3e-5)
    ax_b.plot(bcu[lre > 0], ee[lre > 0], "o", ms=3.4, mfc=NAVY, mec="k", mew=0.4, ls="none", zorder=3)
    ax_b.plot(bcu[lre == 0], ee[lre == 0], "o", ms=3.4, mfc="w", mec=NAVY, mew=0.9, ls="none", zorder=3)
    xx = np.logspace(-8, 0, 50); ax_b.plot(xx, 0.5 * xx, color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax_b.text(5e-4, 6e-5, r"$\frac{1}{2}\mathrm{BC}_{ij}^{\mathcal{B}}$", fontsize=7.5, ha="left", va="center")
    ax_b.text(0.10, 0.256, "Nominal\u2013GNSS drift", fontsize=6.6, ha="right", va="center")
    ax_b.text(0.62, 0.50, "Actuator\u2013Payload", fontsize=6.6, ha="right", va="bottom")
    ax_b.set_xscale("log"); ax_b.set_yscale("log"); ax_b.set_xlim(1e-8, 1.5); ax_b.set_ylim(1.5e-5, 3.0)
    ax_b.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$"); ax_b.set_ylabel("Likelihood-ratio error"); kgrid(ax_b, "both")
    ax_c.hist(th["prior_gain_true_vs_nominal"], bins=np.linspace(-13, 13, 105), color=NAVY, edgecolor="k", lw=0.3, zorder=2)
    ax_c.set_yscale("log")
    for x_, ls_ in ((kb_, (0, (4, 2))), (-kb_, (0, (4, 2))), (kap, (0, (1.5, 1.2)))):
        ax_c.axvline(x_, color="k", lw=0.9, ls=ls_, zorder=3)
    ax_c.text(kb_ - 0.3, 2.2e4, r"$\bar\kappa_{ij}$", ha="right", va="center", fontsize=7.5)
    ax_c.text(-kb_ + 0.3, 2.2e4, r"$-\bar\kappa_{ij}$", ha="left", va="center", fontsize=7.5)
    ax_c.text(kap + 0.35, 2.2e4, r"$\kappa$", ha="left", va="center", fontsize=7.5)
    ax_c.set_xlim(-13, 13); ax_c.set_ylim(0.7, 1e5)
    ax_c.set_xlabel(r"Prior gain $\log\{m_k^{-}(c)/m_k^{-}(0)\}$ (nats)"); ax_c.set_ylabel("Active frames"); kgrid(ax_c, "y")
    for b, mk in zip("DSCA", "os^D"):
        col = BLOCK[b][0]
        ax_d.plot(bcu, th["bc_up_without"][b][iu], mk, ms=3.2, mfc="none", mec=col, mew=0.9, ls="none", label=f"$b={{\\rm {b}}}$", zorder=3)
    ax_d.plot([1e-9, 2], [1e-9, 2], color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax_d.set_xscale("log"); ax_d.set_yscale("log"); ax_d.set_xlim(1e-8, 1.5); ax_d.set_ylim(1e-8, 1.5)
    ax_d.set_yticks([1e-6, 1e-4, 1e-2, 1]); ax_d.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$"); ax_d.set_ylabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}\setminus\{b\}}$")
    frame_legend(ax_d.legend(loc="lower right", fontsize=6.8, handletextpad=0.3, borderpad=0.3, labelspacing=0.15)); kgrid(ax_d, "both")
    hand = [Line2D([], [], marker=CSTY[c][1], ls="none", mfc="none", mec=CSTY[c][0], mew=0.9, ms=4) for c in CLS]
    frame_legend(fig.legend(hand, CLS, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1 - 0.02 / H), handletextpad=0.2, columnspacing=1.1))
    sublabel(fig, [ax_a, ax_b], H - top - PH - 0.62, ["(a) Early evidence rate and detection delay", "(b) Bhattacharyya bound and frame error"])
    sublabel(fig, [ax_c, ax_d], bot - 0.60, ["(c) Prior gain against its bounds", "(d) Monotonicity under block withdrawal"])
    return fig


# ------------------------------------------------------------------ ablation and withdrawal
def fig_ablation():
    H = 3.05
    fig = plt.figure(figsize=(W2, H))
    L, R, GAP, PH, B = 0.62, 0.12, 0.80, 2.20, 0.60
    PW = (W2 - L - R - GAP) / 2
    ax_a = fig.add_axes([L / W2, B / H, PW / W2, PH / H]); ax_b = fig.add_axes([(L + PW + GAP) / W2, B / H, PW / W2, PH / H])
    for cfg in CFG:
        c, mk = CFGS[cfg]; pts = []
        for p, fill in (("iid", c), ("magnitude", "w")):
            d = xr["ablation_" + p][cfg]; x_, y_ = 100 * d["macro_f1"], d["detection"]["fa_per_h"]
            ax_a.plot(x_, y_, mk, ms=5.4, mfc=fill, mec=c, mew=1.1, ls="none", zorder=3); pts.append((x_, y_))
        ax_a.plot(*zip(*pts), color=c, lw=0.7, ls=":", zorder=2)
    ax_a.set_yscale("log"); ax_a.set_xlim(66, 102); ax_a.set_ylim(20, 6000)
    ax_a.set_xlabel("Event macro-F1 (%)"); ax_a.set_ylabel("False alarms per hour"); kgrid(ax_a, "both")
    ha = [Line2D([], [], marker=CFGS[c][1], ls="none", mfc=CFGS[c][0], mec=CFGS[c][0], ms=5) for c in CFG]
    ha += [Line2D([], [], marker="o", ls="none", mfc="k", mec="k", ms=5), Line2D([], [], marker="o", ls="none", mfc="w", mec="k", ms=5)]
    frame_legend(ax_a.legend(ha, CFG + ["IID", "Held-out magnitude"], loc="upper center", ncol=3, fontsize=6.2,
                             handletextpad=0.15, columnspacing=0.5, borderpad=0.3, labelspacing=0.2))
    groups = ["none", "D", "S", "C", "A"]; bw = 0.19
    for k, mth in enumerate(WMETH):
        c, h = WSTY[mth]
        hbar(ax_b, np.arange(5) + (k - 1.5) * bw, [100 * xr["withdrawal"][g][mth] for g in groups], bw, c, h)
    ax_b.set_xticks(range(5)); ax_b.set_xticklabels(["None", "D", "S", "C", "A"]); ax_b.set_xlabel("Withdrawn block")
    ax_b.set_xlim(-0.55, 4.55); ax_b.set_ylim(0, 128); ax_b.set_yticks([0, 20, 40, 60, 80, 100]); ax_b.set_ylabel("Event macro-F1 (%)")
    ax_b.tick_params(axis="x", top=False, length=0); kgrid(ax_b, "y")
    frame_legend(ax_b.legend([bar_patch(*WSTY[m]) for m in WMETH], WMETH, loc="upper center", ncol=2, fontsize=6.8,
                             handlelength=1.4, columnspacing=0.8, handletextpad=0.3, borderpad=0.3))
    sublabel(fig, [ax_a, ax_b], 0.03, ["(a) Ablation of the knowledge in PG-AIF", "(b) Isolation with one evidence block withdrawn"])
    return fig


# ------------------------------------------------------------------ UAV-FD (archived results of the original run)
def fig_uavfd():
    fd = json.load(open(os.path.join(HERE, "uavfd_results.json")))
    H = 4.24
    fig = plt.figure(figsize=(WC, H))
    L, GAP, PW, PH = 0.52, 0.48, 1.04, 1.10
    yt = H - 0.40 - PH; yb = yt - 0.88 - PH
    ax_a, ax_b, ax_c, ax_d = [fig.add_axes([(L + c * (PW + GAP)) / WC, y / H, PW / WC, PH / H]) for y in (yt, yb) for c in (0, 1)]
    lab3 = ["Normal", "5%", "10%"]; norm = Normalize(0, 6)
    for ax, M in [(ax_a, np.array(fd['confusion']['instantaneous'])), (ax_b, np.array(fd['confusion']['temporal']))]:
        im = ax.imshow(M, cmap=SEQ, norm=norm, aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=7.5, color=tcol(SEQ(norm(M[i, j]))))
        ax.set_xticks(range(3)); ax.set_xticklabels(lab3); ax.set_yticks(range(3)); ax.set_yticklabels(lab3)
        ax.tick_params(top=False, right=False, length=0)
        for x in (0.5, 1.5):
            ax.axhline(x, color="w", lw=0.8); ax.axvline(x, color="w", lw=0.8)
        ax.set_xlabel("Isolated damage", labelpad=1)
    ax_a.set_ylabel("True damage", labelpad=1)
    pb = ax_b.get_position(); cax = fig.add_axes([pb.x1 + 0.05 / WC, pb.y0, 0.07 / WC, pb.height])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 2, 4, 6]); cb.ax.tick_params(labelsize=6.5, direction="in", length=2.0)
    cb.outline.set_linewidth(0.7); cb.set_label("Flights", fontsize=6.8, labelpad=1.5)
    SI, ST = fd['flight_score']['instantaneous'], fd['flight_score']['temporal']
    for (neg, pos), c, ls in [((SI["Normal"], SI["5%"] + SI["10%"]), BURNT, "--"), ((ST["Normal"], ST["5%"] + ST["10%"]), NAVY, "-")]:
        r = roc(neg, pos)
        ax_c.plot(r[:, 0], r[:, 1], color=c, ls=ls, lw=1.3, drawstyle="steps-post", label=f"AUROC {auroc(neg, pos):.3f}", zorder=3)
    ax_c.plot([0, 1], [0, 1], color="k", lw=0.7, ls=(0, (1.5, 1.5)), zorder=2)
    ax_c.set_xlim(-0.02, 1.02); ax_c.set_ylim(-0.02, 1.05); ax_c.set_xticks([0, 0.5, 1]); ax_c.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_c.set_xlabel("False-positive rate", labelpad=1); ax_c.set_ylabel("True-positive rate", labelpad=1); kgrid(ax_c, "both")
    frame_legend(ax_c.legend(loc="lower right", borderaxespad=0.25, handlelength=1.3, handletextpad=0.4, borderpad=0.3, fontsize=6.5))
    rng = np.random.default_rng(3)
    for g, key in enumerate(lab3):
        for dat, c, mk, dx, fill in [(SI, BURNT, "s", -0.17, "w"), (ST, NAVY, "o", 0.17, NAVY)]:
            v = np.array(dat[key]); xj = g + dx + rng.uniform(-0.05, 0.05, len(v))
            ax_d.plot(xj, v, mk, color=c, mfc=fill, mec=c, mew=0.9, ms=3.8, ls="none", zorder=3)
            ax_d.plot([g + dx - 0.12, g + dx + 0.12], [v.mean(), v.mean()], color="k", lw=1.3, zorder=4)
    ax_d.axhline(0.5, color="k", lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax_d.set_xticks(range(3)); ax_d.set_xticklabels(lab3); ax_d.set_xlim(-0.5, 2.5); ax_d.set_ylim(-0.02, 1.05)
    ax_d.set_xlabel("Propeller damage", labelpad=1); ax_d.set_ylabel(r"Flight score $\bar P^{\rm d}$", labelpad=1)
    ax_d.tick_params(axis="x", top=False); kgrid(ax_d, "y")
    hand = [Line2D([], [], color=BURNT, ls="--", marker="s", mfc="w", mec=BURNT, ms=4), Line2D([], [], color=NAVY, ls="-", marker="o", mfc=NAVY, mec=NAVY, ms=4)]
    frame_legend(fig.legend(hand, ["Instantaneous", "Temporal"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1 - 0.02 / H),
                            handlelength=2.4, columnspacing=1.4))
    sublabel(fig, [ax_a, ax_b], yt - 0.62, ["(a) Instantaneous variant", "(b) Temporal variant"], fontsize=7.6)
    sublabel(fig, [ax_c, ax_d], yb - 0.62, ["(c) ROC of the flight score", "(d) Flight scores by damage"], fontsize=7.6)
    return fig


def auroc(neg, pos):
    neg = np.asarray(neg); pos = np.asarray(pos)
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def roc(neg, pos):
    s = np.r_[neg, pos]; y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    th = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
    return np.array([[(s[y == 0] >= t).mean(), (s[y == 1] >= t).mean()] for t in th])


FIGS = {"fig_isolation": (fig_isolation, W2), "fig_fingerprint": (fig_fingerprint, WC), "fig_online": (fig_online, W2),
        "fig_episodes": (fig_episodes, W2), "fig_theory": (fig_theory, W2), "fig_ablation": (fig_ablation, W2),
        "fig_uavfd": (fig_uavfd, WC)}

FIGNUM = {"fig_theory": 3, "fig_isolation": 4, "fig_fingerprint": 5, "fig_online": 6, "fig_episodes": 7, "fig_ablation": 8,
          "fig_uavfd": 9}

if __name__ == "__main__":
    for name, (fn, _) in FIGS.items():
        f = fn(); path = save(f, name); plt.close(f)
        print(f"Fig. {FIGNUM[name]}: {path}")
