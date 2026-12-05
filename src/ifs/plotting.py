"""Figures. One style, a colour-blind-safe palette, PNG (200 dpi) and PDF.

Style, palette and the save helper are adapted from the author's earlier
``pcm-heatsink-surrogate`` project. Every data figure carries a footer naming
the source of its data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cc2"
RED = "#c23b3b"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
GEOM_COLOR = {"R": BLUE, "T": ORANGE, "S": AQUA}
GEOM_LABEL = {"R": "rectangular", "T": "triangular", "S": "semicircular"}
NOTE_DATA = (
    "Lift data: DNS of Su et al. (2021), as used by Ward-Bond et al. (2026). Models: this work."
)
NOTE_SURR = (
    "Surrogate predictions (this work), not DNS-verified. Training data: Su et al. (2021) DNS."
)
DPI = 200


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(fig: plt.Figure, out: Path, name: str, note: str = NOTE_DATA) -> list[Path]:
    """Add the provenance footer and write ``name``.png and ``name``.pdf into ``out``."""
    if note:
        fig.text(0.01, -0.02, note, fontsize=7, color=MUTED, ha="left", va="top")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=DPI, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return paths


def _ellipse(ax, mean, cov, c2, **kw) -> None:
    vals, vecs = np.linalg.eigh(np.asarray(cov))
    vals = np.maximum(vals, 0)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * np.sqrt(c2 * vals[1]), 2 * np.sqrt(c2 * vals[0])
    ax.add_patch(Ellipse(mean, w, h, angle=ang, **kw))


# ---------------------------------------------------------------- pipeline


def fig_pipeline(out: Path) -> list[Path]:
    fig = plt.figure(figsize=(10.0, 2.0))
    ax = fig.add_axes((0.0, 0.08, 1.0, 0.9))
    ax.axis("off")
    steps = [
        ("cross-section", "polygon or spline"),
        ("duct flow", "Poisson solver:\nw, first and second\nderivatives"),
        ("local features", "Re_p, w_x a/w, ...\n(geometry-free)"),
        ("lift field", "ensemble of MLPs:\nC_L and its spread"),
        ("focusing", "zeros of the lift,\nstability, 90 % regions"),
        ("design", "Bayesian optimisation\nwith applicability check"),
    ]
    n = len(steps)
    for i, (t, s) in enumerate(steps):
        x = i / n
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.01, 0.15),
                1 / n - 0.03,
                0.7,
                boxstyle="round,pad=0.01",
                fc="#f3f2ee",
                ec=MUTED,
                lw=0.8,
            )
        )
        ax.text(x + 0.5 / n - 0.005, 0.72, t, ha="center", va="center", fontsize=8, weight="bold")
        ax.text(x + 0.5 / n - 0.005, 0.42, s, ha="center", va="center", fontsize=6.5, color=MUTED)
        if i < n - 1:
            ax.annotate(
                "",
                ((i + 1) / n + 0.008, 0.5),
                ((i + 1) / n - 0.022, 0.5),
                arrowprops={"arrowstyle": "->", "color": INK},
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return save(fig, out, "fig1_pipeline", note="Schematic.")


# ---------------------------------------------------------------- E0


def fig_e0(e0: dict[str, Any], out: Path) -> list[Path]:
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.2), gridspec_kw={"wspace": 0.35})
    r0 = e0["r0"]
    paper = r0["paper"]
    labels = ["paper", "ours\npaper protocol", "ours\nstrict"]
    keys = [None, "ours_paper_protocol", "ours_strict"]
    gate = r0["gate"]
    split = r0.get("posthoc_split_variability")
    for ax, m, unit in ((axs[0], "angle50", "deg"), (axs[1], "mag50", "%")):
        vals = [paper[m]] + [r0[k][m] for k in keys[1:]]
        sds = [0] + [r0[k][f"{m}_sd"] for k in keys[1:]]
        ax.bar(range(3), vals, yerr=sds, color=[MUTED, BLUE, AQUA], capsize=3, width=0.6)
        lo, hi = gate["angle_target" if m == "angle50" else "mag_target"]
        ax.axhspan(lo, hi, color=YELLOW, alpha=0.3, lw=0, label="gate band")
        if split:
            v = split["per_seed"][m]
            ax.plot([3] * len(v), v, "o", color=ORANGE, ms=4, label="post hoc: 5 splits")
            labels_m = [*labels, "ours\n5 splits"]
        else:
            labels_m = labels
        ax.set_xticks(range(len(labels_m)), labels_m, fontsize=7)
        ax.set_xlabel(
            f"not shown: ours with Nesterov SGD, {r0['ours_nesterov'][m]:.1f} {unit}",
            fontsize=6.5,
            color=MUTED,
        )
        ax.set_ylabel(f"median {'angle' if m == 'angle50' else 'magnitude'} error ({unit})")
        ax.set_title(f"r0 test set, median {'angle' if m == 'angle50' else 'magnitude'} error")
        ax.legend(loc="upper left", fontsize=6.5)
    ax = axs[2]
    sol = e0["solver"]
    mk = {"rectangle_AR2": "o", "circle": "s", "triangle": "^"}
    for case in ("rectangle_AR2", "circle", "triangle"):
        lv = sol[case]["levels"]
        h = np.array([r["n_cells"] for r in lv])
        for k, c in (("w", BLUE), ("wx", ORANGE), ("wxx", AQUA), ("wxy", PURPLE)):
            ax.loglog(
                h,
                [r[k] for r in lv],
                marker=mk[case],
                color=c,
                ms=3.5,
                lw=1.0,
                label=k if case == "rectangle_AR2" else None,
            )
    ax.loglog(h, 0.5 * (h / h[0]) ** -2.0, color=MUTED, ls="--", lw=0.8, label="slope -2")
    ax.axhline(0.005, color=BLUE, ls=":", lw=0.8)
    ax.axhline(0.02, color=ORANGE, ls=":", lw=0.8)
    ax.set_xticks(h, [str(int(v)) for v in h])
    ax.minorticks_off()
    ax.set_xlabel("grid cells across the section")
    ax.set_ylabel("max relative error")
    ax.set_title("duct solver against analytic solutions")
    ax.legend(fontsize=6.5, ncol=2, title="o rect  s circle  ^ triangle", title_fontsize=6.5)
    return save(fig, out, "fig2_e0_reproduction")


def fig_e0_table(e0: dict[str, Any], out: Path) -> list[Path]:
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.0), gridspec_kw={"wspace": 0.3})
    rows = ["R", "RT", "RTS"]
    for ax, (m, i, unit) in zip(axs, (("angle50", 0, "deg"), ("mag50", 2, "%")), strict=True):
        w = 0.13
        for j, g in enumerate(("R", "T", "S")):
            ours = [e0["table"][r][g][m] for r in rows]
            paper = [e0["table_paper"][r][g][i] for r in rows]
            x = np.arange(3) + (j - 1) * 2.2 * w
            ax.bar(x - w / 2, paper, w, color=GEOM_COLOR[g], alpha=0.35)
            ax.bar(x + w / 2, ours, w, color=GEOM_COLOR[g], label=f"test {GEOM_LABEL[g]}")
        ax.set_xticks(range(3), ["train {R}", "train {R,T}", "train {R,T,S}"])
        ax.set_ylabel(f"median {'angle' if m == 'angle50' else 'magnitude'} error ({unit})")
        ax.set_title("Table S5 without P: paper (light), ours (dark)")
        ax.legend(fontsize=7)
    return save(fig, out, "fig2b_e0_generalisation")


# ---------------------------------------------------------------- E1


def fig_e1(e1: dict[str, Any], out: Path) -> list[Path]:
    fig, axs = plt.subplots(1, 4, figsize=(14.0, 3.2), gridspec_kw={"wspace": 0.38})
    ax = axs[0]
    for label, c, ls in (("in_dist", BLUE, "-"), ("hetero", ORANGE, "--")):
        rel = e1[label]["all"]["reliability"]
        cov = np.array(rel["coverage"])
        lv = np.array(rel["levels"])
        ax.plot(
            lv,
            cov[:, 0],
            color=c,
            ls=ls,
            marker="o",
            ms=3,
            label=f"{'ensemble' if label == 'in_dist' else 'heteroscedastic'} C_Lx",
        )
        ax.plot(lv, cov[:, 1], color=c, ls=ls, marker="s", ms=3, alpha=0.6, label="C_Ly")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("observed coverage")
    ax.set_title("reliability (in-distribution test)")
    ax.legend(fontsize=6.5)
    ax = axs[1]
    sel = e1["in_dist"]["all"]["selective"]
    ax.plot(sel["fractions"], sel["angle50"], color=BLUE, marker="o", ms=3, label="ranked by sd")
    ph = e1.get("posthoc")
    if ph:
        ax.plot(
            ph["selective_fractions"],
            ph["selective_angle50_by_urel"],
            color=ORANGE,
            ls="--",
            marker="s",
            ms=3,
            label="ranked by sd / |C_L| (post hoc)",
        )
    ax.set_ylim(bottom=0)
    ax.set_xlabel("fraction of points kept (least uncertain first)")
    ax.set_ylabel("median angle error (deg)")
    ax.set_title("selective prediction")
    ax.legend(fontsize=6.5)
    ax = axs[2]
    bins = e1["in_dist"]["all"]["bins"]
    mids = [np.sqrt(b["lo"] * b["hi"]) for b in bins]
    ax.loglog(mids, [b["u_rel50"] for b in bins], color=BLUE, marker="o", label="median sd / |C_L|")
    ax.loglog(
        mids,
        [b["err_rel50"] for b in bins],
        color=ORANGE,
        marker="s",
        label="median |error| / |C_L|",
    )
    ax.set_xlabel("|C_L| bin")
    ax.set_title("uncertainty and error against |C_L|")
    ax.legend(fontsize=7)
    ax = axs[3]
    lg = e1["logo"]
    gs = ["R", "T", "S"]
    ax.bar(
        range(3),
        [lg[g]["ratio"] for g in gs],
        color=[GEOM_COLOR[g] for g in gs],
        label="uncertainty ratio (gated)",
    )
    err_ratio = [
        lg[g]["out"]["metrics"]["mag50"] / e1["in_dist"][g]["metrics"]["mag50"] for g in gs
    ]
    ax.plot(range(3), err_ratio, "D", color=INK, ms=5, label="magnitude-error ratio, unseen / seen")
    ax.axhline(e1["gate"]["threshold"], color=RED, ls="--", lw=1, label="gate")
    ax.axhline(1.0, color=MUTED, lw=0.6)
    ax.set_xticks(range(3), [f"{g} held out" for g in gs], fontsize=7.5)
    ax.set_ylim(0, 1.45 * max(max(err_ratio), *(lg[g]["ratio"] for g in gs)))
    ax.set_ylabel("ratio")
    ax.set_title("leave one geometry out")
    ax.legend(fontsize=6.5, loc="upper left")
    return save(fig, out, "fig3_e1_uncertainty")


# ---------------------------------------------------------------- E2


def fig_e2(e2: dict[str, Any], out: Path) -> list[Path]:
    best = e2["best"]
    subsets = ["R", "T", "S", "RT", "RS", "TS", "RTS"]
    fig, axs = plt.subplots(
        1, 4, figsize=(16.0, 3.6), gridspec_kw={"wspace": 0.62, "width_ratios": [1, 1, 1.1, 1.1]}
    )
    mats = {
        v: np.array([[e2["matrix"][v][s][g]["angle50"] for g in "RTS"] for s in subsets])
        for v in ("B", best)
    }
    vmax = max(float(np.nanmax(m)) for m in mats.values())
    for ax, v in zip(axs[:2], ["B", best], strict=True):
        M = mats[v]
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{M[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if M[i, j] > 0.6 * vmax else INK,
                )
        ax.set_xticks(range(3), ["test R", "test T", "test S"])
        ax.set_yticks(range(len(subsets)), [f"train {{{','.join(s)}}}" for s in subsets])
        ax.set_title(f"median angle error (deg): {v}")
        ax.grid(False)
        plt.colorbar(im, ax=ax, shrink=0.8)
    ax = axs[2]
    lc = e2["learning_curves"]
    # distinct DNS training points at each fraction (the un-augmented EQ sets)
    n_pts = {p["fraction"]: p["n_train"] for p in lc.get("EQ", [])}
    for v, c in (("B", BLUE), ("EQ", ORANGE)):
        pts = lc.get(v, [])
        if not pts:
            continue
        n = [n_pts.get(p["fraction"], np.nan) for p in pts]
        ang = [np.mean([p[g]["angle50"] for g in "RTS"]) for p in pts]
        ax.semilogx(n, ang, marker="o", color=c, label=f"{v} (mean over R, T, S)")
        for x, y, p in zip(n, ang, pts, strict=True):
            ax.annotate(
                f"{p['seconds'] / 60:.1f} min",
                (x, y),
                textcoords="offset points",
                xytext=(3, 4),
                fontsize=5.5,
                color=c,
            )
    ph = e2.get("posthoc")
    if ph and n_pts:
        y = np.mean([ph["B_long_RTS"][g]["angle50"] for g in "RTS"])
        ax.plot(
            [max(n_pts.values())],
            [y],
            "s",
            color=BLUE,
            mfc="none",
            ms=7,
            label="B, longer training (post hoc)",
        )
        ax.annotate(
            f"{np.mean(ph['seconds']) / 60:.1f} min",
            (max(n_pts.values()), y),
            textcoords="offset points",
            xytext=(-38, 5),
            fontsize=5.5,
            color=BLUE,
        )
        ax.legend(fontsize=6.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("DNS training points (wall time per model annotated)")
    ax.set_ylabel("median angle error (deg)")
    ax.set_title("learning curves")
    ax.legend(fontsize=7)
    ax = axs[3]
    for v, c in (("B", BLUE), ("LM", PURPLE), ("EQ", AQUA), (best, ORANGE)):
        rows = e2["cl_bins"].get(v)
        if not rows:
            continue
        mids = [np.sqrt(r["lo"] * r["hi"]) for r in rows]
        ax.loglog(mids, [r["mag50"] for r in rows], marker="o", color=c, label=v)
    ax.set_xlabel("|C_L| bin")
    ax.set_ylabel("median magnitude error (%)")
    ax.set_title("error against |C_L| (test, train {R,T,S})")
    ax.legend(fontsize=7)
    return save(fig, out, "fig4_e2_fixes")


# ---------------------------------------------------------------- E3


def _focus_ax(ax, case: dict[str, Any], lit: dict[str, list] | None, title: str) -> None:
    v = np.asarray(case["poly"]) * 1e6
    ax.add_patch(Polygon(v, closed=True, fc="none", ec=INK, lw=1.0))
    if "field" in case:
        g = np.asarray(case["field"]["grid"]) * 1e6
        F = np.asarray(case["field"]["force_mean"])
        n = np.linalg.norm(F, axis=1) + 1e-30
        step = max(1, len(g) // 500)
        ax.quiver(
            g[::step, 0],
            g[::step, 1],
            (F[:, 0] / n)[::step],
            (F[:, 1] / n)[::step],
            color=MUTED,
            alpha=0.45,
            scale=40,
            width=0.003,
        )
    for c in case.get("clusters", []):
        pts = np.asarray(c["member_points"]).reshape(-1, 2) * 1e6
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=6, color=BLUE, alpha=0.5, zorder=3, label="members")
        if "cov" in c:
            _ellipse(
                ax,
                np.asarray(c["member_mean"]) * 1e6,
                np.asarray(c["cov"]) * 1e12,
                c["chi2"],
                fc=BLUE,
                alpha=0.18,
                ec=BLUE,
                lw=0.8,
            )
    st = np.asarray(case.get("stable_mean_field", [])).reshape(-1, 2) * 1e6
    if len(st):
        ax.scatter(st[:, 0], st[:, 1], marker="x", s=40, color=RED, zorder=4, label="ensemble mean")
    dns = [p for p in case.get("dns", []) if p["stable"]]
    if dns:
        d = np.array([p["x"] for p in dns]) * 1e6
        ax.scatter(
            d[:, 0],
            d[:, 1],
            marker="D",
            s=22,
            fc="none",
            ec=AQUA,
            lw=1.2,
            zorder=5,
            label="DNS zeros (Su data)",
        )
    lit = lit or {}
    for k, (a, b) in enumerate(lit.get("segments", [])):
        a, b = np.asarray(a) * 1e6, np.asarray(b) * 1e6
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=YELLOW,
            lw=5,
            alpha=0.8,
            solid_capstyle="butt",
            zorder=2,
            label="literature range" if k == 0 else None,
        )
    lp = np.asarray(lit.get("points", [])).reshape(-1, 2) * 1e6
    if len(lp):
        ax.scatter(
            lp[:, 0],
            lp[:, 1],
            marker="*",
            s=70,
            color=YELLOW,
            ec=INK,
            lw=0.4,
            zorder=6,
            label="literature position",
        )
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("x (um)")
    ax.grid(False)


TITLES = {
    "square": "square",
    "rect_AR2": "rectangle, aspect ratio 2",
    "triangle": "equilateral triangle (unseen)",
    "semicircle": "semicircle (Su shape)",
    "triangle_su": "isosceles triangle (Su shape)",
}


def _sweep_ax(ax, rows: list[dict[str, Any]], key: str, xlabel: str) -> None:
    x = [r[key] for r in rows]
    med = [np.median(r["normalised"]) if r["normalised"] else np.nan for r in rows]
    lo = [
        np.median([np.quantile(m, 0.05) for m in r["normalised_members"] if len(m)])
        if r["normalised_members"]
        else np.nan
        for r in rows
    ]
    hi = [
        np.median([np.quantile(m, 0.95) for m in r["normalised_members"] if len(m)])
        if r["normalised_members"]
        else np.nan
        for r in rows
    ]
    dns = [np.median(r["dns_normalised"]) if r["dns_normalised"] else np.nan for r in rows]
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.2, lw=0, label="members, 90 %")
    ax.plot(x, med, color=RED, marker="x", label="ensemble mean")
    ax.plot(x, dns, color=AQUA, marker="D", ms=4, mfc="none", ls="--", label="DNS zeros (median)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("distance from centre / half-side")
    ax.legend(fontsize=6)


def fig_e3(e3: dict[str, Any], lit_points: dict[str, Any], out: Path) -> list[Path]:
    names = [
        n
        for n in ("square", "rect_AR2", "triangle", "circle", "semicircle", "triangle_su")
        if n in e3["cases"]
    ]
    fig, axs = plt.subplots(2, 4, figsize=(13.0, 6.4), gridspec_kw={"wspace": 0.35, "hspace": 0.4})
    axs = axs.ravel()
    sw = e3.get("sweeps", {})
    if "kappa" in sw:
        _sweep_ax(axs[6], sw["kappa"], "kappa", "kappa = a / L (square, Re 100)")
        axs[6].set_title("square: particle size", fontsize=8.5)
    if "Re" in sw:
        _sweep_ax(axs[7], sw["Re"], "Re", "Re (square, kappa 0.2)")
        axs[7].set_title("square: Reynolds number", fontsize=8.5)
    for ax in axs[len(names) : 6]:
        ax.axis("off")
    for ax, n in zip(axs[: len(names)], names, strict=True):
        c = e3["cases"][n]
        if n == "circle":
            prof = c["radial_profile"]
            r = np.asarray(prof["r_over_R"])
            for fm in np.asarray(prof["Fr_members"]):
                ax.plot(r, fm * 1e9, color=BLUE, alpha=0.3, lw=0.8)
            ax.plot(r, np.asarray(prof["Fr_mean"]) * 1e9, color=RED, lw=1.5, label="ensemble mean")
            ax.axhline(0, color=MUTED, lw=0.6)
            lo, hi = lit_points.get("circle_range", (0.6, 0.6))
            ax.axvspan(lo, hi, color=YELLOW, alpha=0.3, label="literature range")
            ax.set_xlabel("r / R")
            ax.set_ylabel("radial lift (nN)")
            ax.set_title("circle: radial lift", fontsize=8.5)
            ax.legend(fontsize=6.5)
            continue
        _focus_ax(ax, c, lit_points.get(n), TITLES.get(n, n))
    handles: dict[str, Any] = {}
    for ax in axs[: len(names)]:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(lab, h)
    handles.pop("members, 90 %", None)
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="upper center",
        ncol=len(handles),
        fontsize=7,
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
    )
    return save(fig, out, "fig5_e3_focusing", note=NOTE_SURR)


# ---------------------------------------------------------------- E4


def fig_e4(e4: dict[str, Any], out: Path) -> list[Path]:
    spaces = list(e4["spaces"])
    fig, axs = plt.subplots(
        2,
        len(spaces),
        figsize=(4.2 * len(spaces), 6.6),
        gridspec_kw={"hspace": 0.45, "wspace": 0.35},
    )
    axs = np.atleast_2d(axs)
    if axs.shape[0] != 2:
        axs = axs.T
    for j, sp in enumerate(spaces):
        for i, variant in enumerate(("naive", "aware")):
            ax = axs[i, j]
            r = e4["spaces"][sp][variant]
            if "best_poly" not in r:
                ax.axis("off")
                continue
            v = np.asarray(r["best_poly"]) * 1e6
            ax.add_patch(Polygon(v, closed=True, fc="none", ec=INK, lw=1.0))
            for label, col in (("small", BLUE), ("large", ORANGE)):
                m = r["maps"][label]
                g = np.asarray(m["grid"]) * 1e6
                ins = np.asarray(m["inside"], dtype=bool)
                if (~ins).any():
                    ax.scatter(g[~ins, 0], g[~ins, 1], s=2, color=RED, alpha=0.25, zorder=1)
                for c in m["clusters"]:
                    if "cov" in c:
                        _ellipse(
                            ax,
                            np.asarray(c["member_mean"]) * 1e6,
                            np.asarray(c["cov"]) * 1e12,
                            c["chi2"],
                            fc=col,
                            alpha=0.2,
                            ec=col,
                            lw=0.8,
                        )
                    pts = np.asarray(c["member_points"]).reshape(-1, 2) * 1e6
                    if len(pts):
                        ax.scatter(pts[:, 0], pts[:, 1], s=5, color=col, alpha=0.5)
                st = np.asarray(m["stable_mean"]).reshape(-1, 2) * 1e6
                if len(st):
                    ax.scatter(
                        st[:, 0],
                        st[:, 1],
                        marker="x",
                        s=45,
                        color=col,
                        zorder=4,
                        label=f"a = {e4['kappas'][label]:.2f} H0" if "kappas" in e4 else label,
                    )
            inf = r["best_info"]
            flag = ", FLAGGED" if inf.get("flagged") else ""
            ax.set_title(
                f"{sp}, {variant}{flag}\nseparation: mean field {inf.get('sep_mean', 0):.2f} H0,"
                f" members {inf.get('sep_members_mean', 0):.2f} H0",
                fontsize=7.5,
            )
            ax.set_aspect("equal")
            ax.grid(False)
            ax.autoscale_view()
            ax.set_xlabel("x (um)", fontsize=7)
    h, lab = axs[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc="upper center", ncol=len(h), fontsize=7.5, frameon=False)
    return save(
        fig,
        out,
        "fig6_e4_design",
        note=NOTE_SURR + " Red dots: candidate centres outside the applicability domain.",
    )
