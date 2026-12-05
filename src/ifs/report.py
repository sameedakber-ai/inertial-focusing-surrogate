"""Report: figures, results/summary.json, README.md and docs/RESULTS_SUMMARY.md.

The two documents are rendered from Jinja templates in docs/templates/ with
results/summary.json as the only source of numbers. ``check_docs`` re-renders
both and fails if either file differs, and scans the templates for numbers
typed outside placeholders (the References section is exempt). Pattern
adapted from the author's earlier ``pcm-heatsink-surrogate`` project.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import jinja2
import numpy as np

from ifs import plotting
from ifs.config import REPO, Cfg
from ifs.experiments.common import RESULTS, read_json, write_json

log = logging.getLogger(__name__)

TEMPLATES = {"README.md": "README.md.j2", "docs/RESULTS_SUMMARY.md": "RESULTS_SUMMARY.md.j2"}
NUM_RE = re.compile(r"(?<![\w.{])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w}])")
FIG = RESULTS / "figures"
# numbers that are labels, not results: list markers, numbered headings, and
# references such as "Figure 2", "Table S5", "E1", "Section 3"
STRUCTURAL_RE = re.compile(
    r"(?m)^\s*\d+\.\s|^#+\s*\d+\.?|\b(?:Figure|Fig\.|Table|Section|eqn)\s*S?\d+[a-z]?"
    r"|\b90 ?%|\b90th"  # the fixed 90 % interval / percentile of the metrics
    r"|\b(?:19|20)\d\d\b|arXiv:\d+\.\d+|GPL-3\.0|SHA-256"  # citations and names
)


def _maybe(name: str) -> Any:
    p = RESULTS / name / "summary.json"
    return read_json(p) if p.exists() else None


def gate(id_: str, name: str, target: str, value: str, passed: bool | None) -> dict[str, Any]:
    return {"id": id_, "name": name, "target": target, "value": value, "passed": passed}


def _timings() -> dict[str, float]:
    p = RESULTS / "timings.txt"
    out: dict[str, float] = {}
    if p.exists():
        for line in p.read_text().splitlines():
            k, v = line.split("\t")
            out[k] = float(v)  # last run of each step wins
    return out


def build_summary(cfg: Cfg) -> dict[str, Any]:
    e0, e1, e2, e3, e4 = (_maybe(n) for n in ("e0", "e1", "e2", "e3", "e4"))
    s: dict[str, Any] = {
        "gates": [],
        "timings_min": {k: v / 60 for k, v in _timings().items()},
        "config": cfg.to_dict(),
    }
    G = s["gates"]
    if e0:
        sol = e0["solver"]
        G.append(
            gate(
                "E0a",
                "duct solver, max velocity error",
                "<= 0.5 %",
                f"{100 * sol['gate_w']['value']:.3f} %",
                sol["gate_w"]["value"] <= sol["gate_w"]["target"],
            )
        )
        G.append(
            gate(
                "E0b",
                "duct solver, max derivative error",
                "<= 2 %",
                f"{100 * sol['gate_deriv']['value']:.3f} %",
                sol["gate_deriv"]["value"] <= sol["gate_deriv"]["target"],
            )
        )
        g = e0["r0"]["gate"]
        G.append(
            gate(
                "E0c",
                "r0 median angle error",
                f"{g['angle_target'][0]:.1f} to {g['angle_target'][1]:.1f} deg",
                f"{g['angle50']:.2f} deg",
                g["angle_target"][0] <= g["angle50"] <= g["angle_target"][1],
            )
        )
        G.append(
            gate(
                "E0d",
                "r0 median magnitude error",
                f"{g['mag_target'][0]:.1f} to {g['mag_target'][1]:.1f} %",
                f"{g['mag50']:.2f} %",
                g["mag_target"][0] <= g["mag50"] <= g["mag_target"][1],
            )
        )
        t = e0["table_trends"]
        n_ok = sum(v["passed"] for k, v in t.items() if isinstance(v, dict))
        G.append(
            gate(
                "E0e",
                "generalisation trends of Table S5",
                "4 of 4 qualitative trends",
                f"{n_ok} of 4",
                t["passed"],
            )
        )
        s["e0"] = e0
        tp = e0.get("table_trends_on_paper_table", {})
        s["e0_trends_match_paper"] = bool(tp) and all(
            v["passed"] == tp[k]["passed"] for k, v in t.items() if isinstance(v, dict)
        )
    if e1:
        g = e1["gate"]
        G.append(
            gate(
                "E1",
                "out-of-distribution uncertainty ratio",
                f"> {g['threshold']:g} for {g['required']} of 3 held-out geometries",
                ", ".join(f"{k} {v:.2f}" for k, v in g["ratios"].items()),
                g["passed"],
            )
        )
        s["e1"] = {k: v for k, v in e1.items() if k != "members"}
        ph = RESULTS / "e1" / "posthoc.json"
        if ph.exists():
            s["e1"]["posthoc"] = read_json(ph)
    if e2:
        s["e2"] = e2
        ph = RESULTS / "e2" / "posthoc.json"
        if ph.exists():
            s["e2"]["posthoc"] = read_json(ph)
            # post hoc: share of the B-to-best gap (angle50, train RTS) closed by longer training
            b, best = e2["ablation"]["B"]["RTS"], e2["ablation"][e2["best"]]["RTS"]
            bl = s["e2"]["posthoc"]["B_long_RTS"]
            s["e2"]["budget_share"] = {
                g: (b[g]["angle50"] - bl[g]["angle50"]) / (b[g]["angle50"] - best[g]["angle50"])
                for g in ("R", "T", "S")
            }
    if e3:
        g = e3["gate"]
        for name in cfg.e3.gate_cases:
            v = g[name]
            G.append(
                gate(
                    f"E3-{name}",
                    f"focusing, {name.replace('_', ' ')}",
                    f"{v['expected']} stable, location in literature range or 90 % region",
                    f"{v['n_stable']} stable; " + ", ".join(f"{x:.2f}" for x in v["normalised"]),
                    v["passed"],
                )
            )
        keep = (
            "n_stable",
            "normalised",
            "member_n_stable",
            "height_fraction",
            "credible90",
            "r_eq_mean_field",
            "p_exist",
            "Re",
            "kappa",
        )
        s["e3"] = {
            "gate": e3["gate"],
            "sweeps": e3["sweeps"],
            "cases": {
                n: {
                    **{k: c[k] for k in keep if k in c},
                    "p_exist_points": [
                        cl["p_exist"] for cl in c.get("clusters", []) if cl["from_mean_field"]
                    ],
                    "dns_stable": [p["x"] for p in c.get("dns", []) if p["stable"]],
                }
                for n, c in e3["cases"].items()
            },
        }
    if e4:
        s["e4"] = _e4_brief(e4)
        ph = RESULTS / "e4" / "posthoc.json"
        if ph.exists():
            s["e4"]["posthoc"] = read_json(ph)
    s["all_gates_passed"] = all(g["passed"] for g in G if g["passed"] is not None)
    return s


def _e4_brief(e4: dict[str, Any]) -> dict[str, Any]:
    out = {"doa_threshold": e4["doa_threshold"], "spaces": {}}
    for sp, r in e4["spaces"].items():
        out["spaces"][sp] = {
            v: {
                k: r[v][k]
                for k in (
                    "best_value",
                    "best_info",
                    "n_evaluated",
                    "n_feasible",
                    "n_flagged",
                    "best_flagged",
                )
            }
            for v in ("naive", "aware")
        }
    return out


def make_figures(cfg: Cfg) -> list[Path]:
    plotting.style()
    paths = plotting.fig_pipeline(FIG)
    e0, e1, e2, e3, e4 = (_maybe(n) for n in ("e0", "e1", "e2", "e3", "e4"))
    if e0:
        paths += plotting.fig_e0(e0, FIG) + plotting.fig_e0_table(e0, FIG)
    if e1:
        ph = RESULTS / "e1" / "posthoc.json"
        if ph.exists():
            e1["posthoc"] = read_json(ph)
        paths += plotting.fig_e1(e1, FIG)
    if e2:
        ph = RESULTS / "e2" / "posthoc.json"
        if ph.exists():
            e2["posthoc"] = read_json(ph)
        paths += plotting.fig_e2(e2, FIG)
    if e3:
        from ifs.experiments.e3_focusing import literature_marks

        lit: dict[str, Any] = {}
        for n, L in cfg.e3.literature.to_dict().items():
            if n == "circle":
                lit["circle_range"] = tuple(L["groups"][0]["range"])
            else:
                lit[n] = literature_marks(n, L, cfg.physics.H)
        paths += plotting.fig_e3(e3, lit, FIG)
    if e4:
        e4["kappas"] = {"small": cfg.e4.kappa_small, "large": cfg.e4.kappa_large}
        paths += plotting.fig_e4(e4, FIG)
    return paths


def _env() -> jinja2.Environment:
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(REPO / "docs" / "templates")),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def f(x: Any, nd: int = 2) -> str:
        return "n/a" if x is None else f"{float(x):.{nd}f}"

    def pct(x: Any, nd: int = 1) -> str:
        return "n/a" if x is None else f"{100 * float(x):.{nd}f}"

    def sci(x: Any, nd: int = 2) -> str:
        return "n/a" if x is None else f"{float(x):.{nd}e}"

    env.filters.update(
        {
            "f": f,
            "pct": pct,
            "sci": sci,
            "mean": lambda v: float(np.mean(v)),
            "median": lambda v: float(np.median(v)) if len(v) else None,
        }
    )
    return env


def render_docs(s: dict[str, Any]) -> dict[str, str]:
    env = _env()
    return {out: env.get_template(tpl).render(s=s) for out, tpl in TEMPLATES.items()}


def run(cfg: Cfg) -> dict[str, Any]:
    s = build_summary(cfg)
    write_json(RESULTS / "summary.json", s)
    make_figures(cfg)
    s = read_json(RESULTS / "summary.json")
    for rel, text in render_docs(s).items():
        (REPO / rel).write_text(text)
    return s


def check_docs() -> list[str]:
    """Problems found; empty if the generated documents match results/summary.json."""
    problems = []
    sp = RESULTS / "summary.json"
    if not sp.exists():
        return ["results/summary.json does not exist; run `make report` first"]
    s = read_json(sp)
    for rel, text in render_docs(s).items():
        p = REPO / rel
        if not p.exists():
            problems.append(f"{rel} is missing")
        elif p.read_text() != text:
            problems.append(f"{rel} differs from its rendering with results/summary.json")
    tdir = REPO / "docs" / "templates"
    for tp in sorted(tdir.glob("*.j2")):
        tpl = tp.name
        body = tp.read_text().split("## References")[0]
        stripped = re.sub(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", " ", body, flags=re.S)
        stripped = re.sub(r"\]\([^)]*\)", "]", stripped)
        stripped = re.sub(r"`[^`]*`", " ", stripped)
        stripped = re.sub(r"<!--.*?-->", " ", stripped, flags=re.S)
        stripped = STRUCTURAL_RE.sub(" ", stripped)
        for line in stripped.splitlines():
            for m in NUM_RE.finditer(line):
                problems.append(
                    f"{tpl}: number '{m.group()}' typed outside a placeholder: {line.strip()[:90]}"
                )
    return problems
