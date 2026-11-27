"""Publication-ready figures for the pitching-moment constraint study.

The functions in this module only consume the tidy tables produced by
:mod:`src.optimization.constraint_study`.  They do not run XFOIL and they do
not depend on notebook state, so the same figures can be regenerated from the
checked-in CSV files at any time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LEVEL_COLORS = ("#4C72B0", "#DD8452", "#C44E52", "#55A868", "#8172B3")
METHOD_LABELS = {"bo": "Bayesian optimization", "random": "Random search"}


def format_cm_limit(cm_min: float) -> str:
    """Format a pitching-moment limit without trailing zeros."""
    text = f"{float(cm_min):.3f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def constraint_label(cm_min: float) -> str:
    return f"Cm >= {format_cm_limit(cm_min)}"


def _ordered_levels(values: Iterable[float]) -> list[float]:
    """Return limits from the loosest (baseline) to the tightest (stress)."""
    return sorted({float(value) for value in values})


def _level_colors(levels: Sequence[float]) -> Dict[float, str]:
    return {
        level: LEVEL_COLORS[index % len(LEVEL_COLORS)]
        for index, level in enumerate(levels)
    }


def _valid_history_rows(histories: pd.DataFrame) -> pd.DataFrame:
    required = {"method", "Cm", "xfoil_ok", "alpha_ok", "obj"}
    missing = required.difference(histories.columns)

    if missing:
        raise ValueError(f"histories is missing columns: {sorted(missing)}")

    valid = histories.loc[
        histories["xfoil_ok"].astype(bool)
        & histories["alpha_ok"].astype(bool)
        & np.isfinite(histories["Cm"])
        & np.isfinite(histories["obj"])
    ].copy()

    if "L_over_D" in valid.columns:
        lift_to_drag = valid["L_over_D"].to_numpy(dtype=float)
        fallback = -valid["obj"].to_numpy(dtype=float)
        valid["ld"] = np.where(np.isfinite(lift_to_drag), lift_to_drag, fallback)
    else:
        valid["ld"] = -valid["obj"].to_numpy(dtype=float)

    return valid


def plot_constraint_tradeoff(
    aggregate: pd.DataFrame,
    path: Path,
    incumbent_ld: Optional[float] = None,
    phase_labels: Optional[Dict[float, str]] = None,
) -> Path:
    """Mean best feasible L/D versus the tightening Cm limit."""
    required = {"cm_min", "method", "mean", "std", "n_seeds"}
    missing = required.difference(aggregate.columns)

    if missing:
        raise ValueError(f"aggregate is missing columns: {sorted(missing)}")

    levels = _ordered_levels(aggregate["cm_min"])
    colors = _level_colors(levels)
    x = np.arange(len(levels), dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))

    for method, marker, linestyle in (
        ("bo", "o", "-"),
        ("random", "s", "--"),
    ):
        means = []
        stds = []

        for level in levels:
            row = aggregate.loc[
                (aggregate["method"] == method)
                & np.isclose(aggregate["cm_min"], level)
            ]

            if len(row) != 1:
                raise ValueError(
                    f"Expected exactly one aggregate row for {method} at {level}"
                )

            means.append(float(row["mean"].iloc[0]))
            stds.append(float(row["std"].iloc[0]))

        ax.errorbar(
            x,
            means,
            yerr=stds,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.8,
            markersize=6.5,
            capsize=4.0,
            color="#333333" if method == "random" else "#1F4E79",
            markerfacecolor="white" if method == "random" else "#1F4E79",
            label=METHOD_LABELS[method],
        )

        for xpos, mean, std in zip(x, means, stds):
            upper = mean + (std if np.isfinite(std) else 0.0)
            ax.annotate(
                f"{mean:.2f}",
                xy=(xpos, upper),
                xytext=(0.0, 4.0 if method == "bo" else -4.0),
                textcoords="offset points",
                ha="center",
                va="bottom" if method == "bo" else "top",
                fontsize=8.5,
                color="#1F4E79" if method == "bo" else "#333333",
            )

    if incumbent_ld is not None and np.isfinite(incumbent_ld):
        ax.axhline(
            float(incumbent_ld),
            color="#777777",
            linestyle=":",
            linewidth=1.2,
            label="DOE incumbent",
        )

    tick_labels = []

    for level in levels:
        base = constraint_label(level)
        phase = (phase_labels or {}).get(level)
        tick_labels.append(f"{base}\n{phase}" if phase else base)

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Pitching-moment constraint")
    ax.set_ylabel("Best feasible L/D (mean $\\pm$ s.d.)")
    ax.set_title("Cost of tightening the pitching-moment constraint")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    all_means = aggregate["mean"].to_numpy(dtype=float)
    all_stds = aggregate["std"].to_numpy(dtype=float)
    lower = float(np.nanmin(all_means - all_stds))
    upper = float(np.nanmax(all_means + all_stds))

    if incumbent_ld is not None and np.isfinite(incumbent_ld):
        lower = min(lower, float(incumbent_ld))

    padding = max(0.8, 0.08 * (upper - lower))
    ax.set_ylim(lower - padding, upper + padding)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_constraint_convergence(
    curves: pd.DataFrame,
    path: Path,
    incumbent_ld: Optional[float] = None,
) -> Path:
    """Best-so-far feasible L/D for BO and random search at every limit."""
    required = {"cm_min", "method", "iteration", "best_ld"}
    missing = required.difference(curves.columns)

    if missing:
        raise ValueError(f"curves is missing columns: {sorted(missing)}")

    levels = _ordered_levels(curves["cm_min"])
    colors = _level_colors(levels)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.0, 4.6),
        sharey=True,
    )

    for ax, method in zip(axes, ("bo", "random")):
        for level in levels:
            group = curves.loc[
                (curves["method"] == method)
                & np.isclose(curves["cm_min"], level)
            ]

            if len(group) == 0:
                continue

            stats = group.groupby("iteration")["best_ld"].agg(
                ["mean", "min", "max"]
            )
            ax.plot(
                stats.index,
                stats["mean"],
                color=colors[level],
                linewidth=2.0,
                label=constraint_label(level),
            )
            ax.fill_between(
                stats.index,
                stats["min"],
                stats["max"],
                color=colors[level],
                alpha=0.15,
                linewidth=0.0,
            )

        if incumbent_ld is not None and np.isfinite(incumbent_ld):
            ax.axhline(
                float(incumbent_ld),
                color="#777777",
                linestyle=":",
                linewidth=1.2,
                label="DOE incumbent",
            )

        ax.set_title(METHOD_LABELS[method])
        ax.set_xlabel("XFOIL evaluation")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Best feasible L/D")
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

    random_rows = curves.loc[curves["method"] == "random"]

    if (
        incumbent_ld is not None
        and np.isfinite(incumbent_ld)
        and len(random_rows) > 0
        and float(random_rows["best_ld"].max()) <= float(incumbent_ld) + 1e-9
    ):
        axes[1].text(
            0.5,
            0.45,
            "Random proposals never beat\n"
            "the DOE incumbent at any limit",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=9.0,
            color="#555555",
        )

    fig.suptitle("Best-so-far convergence (mean, min–max band)", y=1.02)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ld_vs_cm(
    histories: pd.DataFrame,
    doe_cm: Iterable[float],
    doe_ld: Iterable[float],
    path: Path,
    primary_limit: float = -0.03,
) -> Path:
    """L/D-Cm trade-off with the baseline and constrained BO clouds."""
    valid = _valid_history_rows(histories)
    levels = _ordered_levels(valid["cm_min"])
    colors = _level_colors(levels)
    doe_cm = np.asarray(list(doe_cm), dtype=float)
    doe_ld = np.asarray(list(doe_ld), dtype=float)
    doe_mask = np.isfinite(doe_cm) & np.isfinite(doe_ld)

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    x_values = valid["Cm"].to_numpy(dtype=float)
    x_min = min(float(np.nanmin(x_values)), float(primary_limit)) - 0.003
    x_max = max(float(np.nanmax(x_values)), 0.0) + 0.002

    ax.axvspan(
        x_min,
        float(primary_limit),
        color="#C44E52",
        alpha=0.07,
        linewidth=0.0,
        label="Infeasible for primary limit",
    )

    random_rows = valid.loc[valid["method"] == "random"]

    if len(random_rows) > 0:
        ax.scatter(
            random_rows["Cm"],
            random_rows["ld"],
            marker="^",
            s=24,
            color="#9A9A9A",
            alpha=0.35,
            linewidth=0.0,
            label="Random search (all limits)",
            zorder=1,
        )

    for level in levels:
        group = valid.loc[
            (valid["method"] == "bo")
            & np.isclose(valid["cm_min"], level)
        ]

        if len(group) == 0:
            continue

        ax.scatter(
            group["Cm"],
            group["ld"],
            marker="o",
            s=42,
            color=colors[level],
            edgecolor="white",
            linewidth=0.5,
            alpha=0.9,
            label=f"BO, {constraint_label(level)}",
            zorder=3,
        )

    if np.any(doe_mask):
        ax.scatter(
            doe_cm[doe_mask],
            doe_ld[doe_mask],
            marker="D",
            s=30,
            color="#111111",
            edgecolor="white",
            linewidth=0.4,
            label="DOE samples",
            zorder=2,
        )

    for level in levels:
        ax.axvline(
            level,
            color=colors[level],
            linestyle=":",
            linewidth=1.1,
            alpha=0.9,
        )

    baseline = valid.loc[
        (valid["method"] == "bo")
        & np.isclose(valid["cm_min"], levels[0])
    ]

    if len(baseline) > 0:
        mean_cm = float(np.mean(baseline["Cm"]))
        mean_ld = float(np.mean(baseline["ld"]))
        ax.annotate(
            "Baseline BO drifts\ninto the infeasible region",
            xy=(mean_cm, mean_ld),
            xytext=(0.28, 0.97),
            textcoords="axes fraction",
            ha="left",
            va="top",
            fontsize=8.5,
            color="#333333",
            arrowprops={
                "arrowstyle": "->",
                "color": "#555555",
                "linewidth": 0.9,
            },
        )

    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Pitching moment coefficient, $C_m$")
    ax.set_ylabel("Lift-to-drag ratio, $L/D$")
    ax.set_title("Evaluated designs in the L/D–$C_m$ plane")
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc="lower left",
        fontsize=7.6,
        frameon=True,
        ncol=2,
    )

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_constraint_activation(
    activation: pd.DataFrame,
    summary: pd.DataFrame,
    path: Path,
    thresholds: Sequence[float],
) -> Path:
    """Show that the tighter limits bind on BO proposals, not just on the DOE."""
    required = {"source", "cm_min", "feasible_rate"}
    missing = required.difference(activation.columns)

    if missing:
        raise ValueError(f"activation is missing columns: {sorted(missing)}")

    summary_required = {"cm_min", "method", "n_feasible", "n_evaluations"}
    summary_missing = summary_required.difference(summary.columns)

    if summary_missing:
        raise ValueError(
            f"summary is missing columns: {sorted(summary_missing)}"
        )

    thresholds = [float(value) for value in thresholds]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    ax = axes[0]
    x = np.arange(len(thresholds), dtype=float)
    sources = (
        ("doe", "DOE", "#4C72B0", "D", (-12.0, 8.0)),
        ("baseline_bo", "Baseline BO", "#DD8452", "o", (0.0, -16.0)),
        ("baseline_random", "Baseline random", "#55A868", "s", (12.0, 24.0)),
    )

    for source, label, color, marker, offset in sources:
        values = []

        for threshold in thresholds:
            row = activation.loc[
                (activation["source"] == source)
                & np.isclose(activation["cm_min"], threshold)
            ]

            if len(row) != 1:
                raise ValueError(
                    f"Expected one activation row for {source} at {threshold}"
                )

            values.append(float(row["feasible_rate"].iloc[0]))

        ax.plot(
            x,
            values,
            marker=marker,
            markersize=6.0,
            linewidth=1.8,
            color=color,
            label=label,
        )

        for xpos, value in zip(x, values):
            ax.annotate(
                f"{value:.0%}",
                xy=(xpos, value),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="bottom" if offset[1] > 0.0 else "top",
                fontsize=7.8,
                color=color,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([constraint_label(value) for value in thresholds])
    ax.set_ylim(-0.08, 1.12)
    ax.set_ylabel("Fraction of evaluations feasible")
    ax.set_title("(a) Activation of each proposed limit")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="center left", fontsize=8.0, frameon=True)

    ax = axes[1]
    levels = _ordered_levels(summary["cm_min"])
    x = np.arange(len(levels), dtype=float)
    width = 0.36

    for index, method in enumerate(("bo", "random")):
        values = []

        for level in levels:
            group = summary.loc[
                (summary["method"] == method)
                & np.isclose(summary["cm_min"], level)
            ]
            total_evaluations = float(group["n_evaluations"].sum())
            total_feasible = float(group["n_feasible"].sum())
            values.append(
                total_feasible / total_evaluations
                if total_evaluations > 0.0
                else np.nan
            )

        bars = ax.bar(
            x + (index - 0.5) * width,
            values,
            width=width,
            color="#1F4E79" if method == "bo" else "#9A9A9A",
            label=METHOD_LABELS[method],
        )

        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    value + 0.02,
                    f"{value:.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([constraint_label(level) for level in levels])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Feasible fraction")
    ax.set_title("(b) Feasibility under each study's own limit")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_fixed_cl_polar(
    polars: Dict[str, pd.DataFrame],
    target_cl: float,
    path: Path,
) -> Path:
    """Drag polars and the fixed-lift operating point.

    ``polars`` maps a display label to a DataFrame with ``CL``, ``CD`` and
    ``CM`` columns.  The target lift coefficient is the DOE incumbent's design
    lift coefficient, so the comparison represents a fixed-weight cruise.
    """
    if not polars:
        raise ValueError("At least one polar is required")

    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    colors = ("#111111", "#4C72B0", "#DD8452", "#C44E52", "#55A868")

    for index, (label, polar) in enumerate(polars.items()):
        required = {"CL", "CD"}
        missing = required.difference(polar.columns)

        if missing:
            raise ValueError(
                f"Polar {label!r} is missing columns: {sorted(missing)}"
            )

        valid = polar.loc[
            np.isfinite(polar["CL"]) & np.isfinite(polar["CD"])
        ].sort_values("CL")

        if len(valid) < 2:
            continue

        color = colors[index % len(colors)]
        ax.plot(
            valid["CL"],
            valid["CD"],
            color=color,
            linewidth=2.0 if index > 0 else 1.5,
            linestyle="--" if index == 0 else "-",
            label=label,
        )

        if valid["CL"].min() <= target_cl <= valid["CL"].max():
            cd_target = float(np.interp(target_cl, valid["CL"], valid["CD"]))
            ax.scatter(
                [target_cl],
                [cd_target],
                color=color,
                s=42,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )

    ax.axvline(
        float(target_cl),
        color="#666666",
        linestyle=":",
        linewidth=1.2,
        label=f"Fixed-lift target $C_l$ = {target_cl:.4f}",
    )
    ax.set_xlabel("Lift coefficient, $C_l$")
    ax.set_ylabel("Drag coefficient, $C_d$")
    ax.set_title("Fixed-lift drag polars")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    finite = [
        polar.loc[np.isfinite(polar["CL"]) & np.isfinite(polar["CD"])]
        for polar in polars.values()
    ]
    all_cl = np.concatenate([frame["CL"].to_numpy() for frame in finite])
    all_cd = np.concatenate([frame["CD"].to_numpy() for frame in finite])
    x_low = max(0.0, float(np.nanmin(all_cl)) - 0.02)
    x_high = min(1.2, float(np.nanmax(all_cl)) + 0.02)
    y_low = max(0.0, float(np.nanmin(all_cd)) - 0.0005)
    y_high = float(np.nanpercentile(all_cd, 80)) + 0.0005
    ax.set_xlim(target_cl - 0.18, target_cl + 0.18)
    ax.set_ylim(y_low, y_high)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_endurance_sensitivity(
    endurance: pd.DataFrame,
    path: Path,
) -> Path:
    """Battery-endurance gain versus the profile-drag share of total drag."""
    required = {
        "constraint_label",
        "cm_min",
        "profile_drag_fraction",
        "endurance_gain_fixed_alpha_pct",
        "endurance_gain_fixed_cl_pct",
    }
    missing = required.difference(endurance.columns)

    if missing:
        raise ValueError(f"endurance is missing columns: {sorted(missing)}")

    levels = _ordered_levels(endurance["cm_min"])
    colors = _level_colors(levels)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

    panels = (
        ("endurance_gain_fixed_alpha_pct", "Fixed-angle design point"),
        ("endurance_gain_fixed_cl_pct", "Fixed-lift cruise"),
    )

    for ax, (column, title) in zip(axes, panels):
        for level in levels:
            group = endurance.loc[
                np.isclose(endurance["cm_min"], level)
            ].sort_values("profile_drag_fraction")

            if len(group) == 0:
                continue

            ax.plot(
                group["profile_drag_fraction"],
                group[column],
                marker="o",
                markersize=6.0,
                linewidth=2.0,
                color=colors[level],
                label=constraint_label(level),
            )

        ax.set_xlabel("Profile-drag share of total drag")
        ax.set_ylabel("Battery-endurance gain (%)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.35, 0.65)

    axes[0].legend(loc="upper left", fontsize=8.0, frameon=True)
    fig.suptitle(
        "Battery-endurance sensitivity to the aircraft drag budget",
        y=1.02,
    )
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path
