"""Command line: ``uv run ifs <command>``. Each experiment writes results/<exp>/."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import typer

from ifs.config import REPO, load

app = typer.Typer(add_completion=False, no_args_is_help=True)
CONFIG = typer.Option(None, "--config", help="YAML config (default configs/default.yaml)")
WORKERS = typer.Option(None, "--workers", help="parallel training processes (default: threads)")


def _setup(config: Path | None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return load(config)


def _timed(name: str, fn) -> None:
    t = time.perf_counter()
    fn()
    dt = time.perf_counter() - t
    timing = REPO / "results" / "timings.txt"
    timing.parent.mkdir(exist_ok=True)
    with timing.open("a") as f:
        f.write(f"{name}\t{dt:.0f}\n")


@app.command()
def data(config: Path | None = CONFIG) -> None:
    """Build data/processed/lift_dataset.csv from the downloaded Su et al. databases."""
    from ifs.data.build import build

    cfg = _setup(config)

    def go():
        df = build(cfg, REPO / cfg.data.raw_dir)
        out = REPO / cfg.data.processed
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    _timed("data", go)


@app.command()
def e0(
    config: Path | None = CONFIG,
    workers: int | None = WORKERS,
    reuse_runs: bool = typer.Option(False, help="Recompute the summary from runs.json."),
) -> None:
    """Solver verification and reproduction."""
    from ifs.experiments import e0_reproduce

    cfg = _setup(config)
    _timed(
        "e0_reuse" if reuse_runs else "e0",
        lambda: e0_reproduce.run(cfg, workers or cfg.threads, reuse_runs),
    )


@app.command()
def e1(config: Path | None = CONFIG, workers: int | None = WORKERS) -> None:
    """Uncertainty: deep ensembles, calibration, out-of-distribution test."""
    from ifs.experiments import e1_uncertainty

    cfg = _setup(config)
    _timed("e1", lambda: e1_uncertainty.run(cfg, workers or cfg.threads))


@app.command("e1-posthoc")
def e1_posthoc(config: Path | None = CONFIG) -> None:
    """Post hoc E1 analysis from the saved test predictions (no training)."""
    from ifs.experiments import e1_uncertainty

    e1_uncertainty.posthoc(_setup(config))


@app.command()
def e2(config: Path | None = CONFIG, workers: int | None = WORKERS) -> None:
    """Targeted fixes and the drift matrix."""
    from ifs.experiments import e2_fixes

    cfg = _setup(config)
    _timed("e2", lambda: e2_fixes.run(cfg, workers or cfg.threads))


@app.command("e2-posthoc")
def e2_posthoc(config: Path | None = CONFIG, workers: int | None = WORKERS) -> None:
    """Post hoc E2: drift recomputed from the summary, and B with a longer budget."""
    from ifs.experiments import e2_fixes

    cfg = _setup(config)
    e2_fixes.resummarise(cfg)
    _timed("e2_posthoc", lambda: e2_fixes.posthoc(cfg, workers or cfg.threads))


@app.command()
def e3(config: Path | None = CONFIG) -> None:
    """Focusing positions with uncertainty."""
    from ifs.experiments import e3_focusing

    cfg = _setup(config)
    _timed("e3", lambda: e3_focusing.run(cfg))


@app.command()
def e4(config: Path | None = CONFIG) -> None:
    """Uncertainty-aware inverse design."""
    from ifs.experiments import e4_design

    cfg = _setup(config)
    _timed("e4", lambda: e4_design.run(cfg))


@app.command("e4-posthoc")
def e4_posthoc(config: Path | None = CONFIG) -> None:
    """Post hoc E4: re-score the evaluated designs by the members' own separations."""
    from ifs.experiments import e4_design

    e4_design.posthoc(_setup(config))


@app.command()
def report(config: Path | None = CONFIG) -> None:
    """Figures, results/summary.json, README and RESULTS_SUMMARY."""
    from ifs import report as rep

    cfg = _setup(config)
    rep.run(cfg)


@app.command("check-docs")
def check_docs(config: Path | None = CONFIG) -> None:
    """Fail if README or RESULTS_SUMMARY numbers differ from results/summary.json."""
    from ifs import report as rep

    _setup(config)
    problems = rep.check_docs()
    for p in problems:
        typer.echo(p)
    if problems:
        raise typer.Exit(1)
    typer.echo("docs match results/summary.json")


if __name__ == "__main__":
    app()
