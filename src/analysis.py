from __future__ import annotations

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import FIGURES_DIR, HISTORY_DIR, RESULTS_DIR  # noqa: E402


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_rows(path: Path) -> list[dict]:
    """Read runs.csv; convert numeric columns to float."""
    rows: list[dict] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            parsed = dict(row)
            for key in (
                "train_accuracy", "train_mse", "val_accuracy", "val_mse",
                "test_accuracy", "test_mse", "test_precision", "test_recall",
                "test_f1", "violation_rate", "time_s",
            ):
                parsed[key] = float(row[key]) if row.get(key, "") != "" else float("nan")
            parsed["seed"] = int(row["seed"])
            parsed["evaluations"] = int(row["evaluations"])
            parsed["expected_evaluations"] = int(row["expected_evaluations"])
            rows.append(parsed)
    return rows


def group_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Group rows by (exp_id, level)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["exp_id"], row["level"])].append(row)
    return dict(groups)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Compute the 95% bootstrap CI of the mean."""
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = rng.choice(values, size=values.size, replace=True).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarise(groups: dict[tuple[str, str], list[dict]], metric: str) -> list[dict]:
    """Summarise each level: mean, SD, median, IQR and bootstrap CI."""
    out: list[dict] = []
    for (exp_id, level), items in sorted(groups.items()):
        values = np.array([r[metric] for r in items if math.isfinite(r[metric])])
        if values.size == 0:
            continue
        lo, hi = bootstrap_ci(values)
        q1, q3 = np.percentile(values, [25, 75])
        out.append(
            {
                "exp_id": exp_id,
                "level": level,
                "n": int(values.size),
                f"{metric}_mean": float(values.mean()),
                f"{metric}_sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                f"{metric}_median": float(np.median(values)),
                f"{metric}_iqr": float(q3 - q1),
                f"{metric}_ci_low": lo,
                f"{metric}_ci_high": hi,
            }
        )
    return out


def evaluations_to_99(history_dir: Path, exp_id: str, level: str, seed: int) -> float:
    """Find the first evaluation where best-so-far accuracy reaches 0.99."""
    path = history_dir / f"{exp_id}__{level}__seed{seed}.csv"
    if not path.exists():
        return float("nan")
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if float(row["best_accuracy"]) >= 0.99 - 1e-12:
                return float(row["evaluations"])
    return float("nan")


def summarise_all(
    groups: dict[tuple[str, str], list[dict]],
    history_dir: Path | None = None,
) -> list[dict]:
    """Summarise all metrics and add success rate and evals-to-99."""
    base = summarise(groups, "val_accuracy")
    by_key = {(r["exp_id"], r["level"]): r for r in base}
    for metric in ("train_accuracy", "train_mse", "violation_rate", "time_s"):
        for row in summarise(groups, metric):
            by_key[(row["exp_id"], row["level"])][f"{metric}_mean"] = row[f"{metric}_mean"]
            by_key[(row["exp_id"], row["level"])][f"{metric}_sd"] = row[f"{metric}_sd"]
    for row in base:
        items = groups[(row["exp_id"], row["level"])]
        row["success_rate"] = float(
            np.mean([r["train_accuracy"] >= 0.999999 for r in items])
        )
        if history_dir is not None:
            values = np.array(
                [
                    evaluations_to_99(
                        history_dir, row["exp_id"], row["level"], int(r["seed"])
                    )
                    for r in items
                ]
            )
            finite = values[np.isfinite(values)]
            row["evals_to_99_mean"] = float(finite.mean()) if finite.size else float("nan")
            row["evals_to_99_median"] = (
                float(np.median(finite)) if finite.size else float("nan")
            )
    return base


def dunn_test(groups: list[np.ndarray], labels: list[str]) -> tuple[list[dict], float]:
    """Run Dunn's pairwise test and Kruskal-Wallis.

    Returns Holm-corrected pairwise p-values and the Kruskal-Wallis p.
    """
    all_values = np.concatenate(groups)
    n_total = all_values.size
    ranks = stats.rankdata(all_values)
    _, tie_counts = np.unique(all_values, return_counts=True)
    tie_sum = float(np.sum(tie_counts**3 - tie_counts))
    tie_correction = 1.0 - tie_sum / (n_total**3 - n_total) if n_total > 1 else 1.0

    offsets = np.cumsum([0] + [g.size for g in groups])
    mean_ranks = [
        ranks[offsets[i] : offsets[i + 1]].mean() for i in range(len(groups))
    ]
    pairs: list[dict] = []
    for i, j in itertools.combinations(range(len(groups)), 2):
        denom = math.sqrt(
            (n_total * (n_total + 1) / 12.0)
            * tie_correction
            * (1.0 / groups[i].size + 1.0 / groups[j].size)
        )
        z = (mean_ranks[i] - mean_ranks[j]) / denom if denom > 0 else 0.0
        p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
        pairs.append({"a": labels[i], "b": labels[j], "z": z, "p_raw": p})

    # Holm correction.
    order = sorted(range(len(pairs)), key=lambda k: pairs[k]["p_raw"])
    m = len(pairs)
    running = 0.0
    for rank, idx in enumerate(order):
        adjusted = min(1.0, (m - rank) * pairs[idx]["p_raw"])
        running = max(running, adjusted)
        pairs[idx]["p_holm"] = running
    for pair in pairs:
        pair["cliffs_delta"] = cliffs_delta(
            groups[labels.index(pair["a"])], groups[labels.index(pair["b"])]
        )

    if len(groups) >= 2:
        try:
            kw = stats.kruskal(*groups)
            kw_p = float(kw.pvalue)
        except ValueError:
            kw_p = float("nan")
    else:
        kw_p = float("nan")
    return pairs, kw_p


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cliff's delta effect size."""
    if a.size == 0 or b.size == 0:
        return float("nan")
    gt = sum(float(np.sum(a_i > b)) for a_i in a)
    lt = sum(float(np.sum(a_i < b)) for a_i in a)
    return (gt - lt) / (a.size * b.size)


def write_normality(groups: dict[tuple[str, str], list[dict]], out_dir: Path) -> None:
    """Write Shapiro-Wilk and Levene test results."""
    rows: list[dict] = []
    for exp_id in sorted({key[0] for key in groups}):
        levels = sorted(
            [level for (e, level) in groups if e == exp_id],
            key=lambda level: level_sort_key(exp_id, level),
        )
        arrays = [
            np.array([r["val_accuracy"] for r in groups[(exp_id, level)]])
            for level in levels
        ]
        try:
            levene_p = float(stats.levene(*arrays).pvalue)
        except (ValueError, ZeroDivisionError):
            levene_p = float("nan")
        for level, values in zip(levels, arrays):
            if values.size >= 3:
                try:
                    result = stats.shapiro(values)
                    w, p = float(result.statistic), float(result.pvalue)
                except ValueError:
                    w, p = float("nan"), float("nan")
            else:
                w, p = float("nan"), float("nan")
            rows.append(
                {
                    "exp_id": exp_id,
                    "level": level,
                    "n": int(values.size),
                    "shapiro_w": w,
                    "shapiro_p": p,
                    "levene_p": levene_p,
                }
            )
    write_csv(out_dir / "normality.csv", rows)


def write_final_test_summary(
    test_groups: dict[tuple[str, str], list[dict]], out_dir: Path
) -> None:
    """Write mean/SD test metrics and the summed confusion matrix."""
    rows: list[dict] = []
    for (exp_id, level), items in sorted(test_groups.items()):
        row = {"exp_id": exp_id, "level": level, "n": len(items)}
        for metric in ("test_accuracy", "test_precision", "test_recall", "test_f1"):
            values = np.array([r[metric] for r in items if math.isfinite(r[metric])])
            row[f"{metric}_mean"] = float(values.mean()) if values.size else float("nan")
            row[f"{metric}_sd"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
        for key in ("test_tp", "test_tn", "test_fp", "test_fn"):
            total = 0
            for r in items:
                raw = str(r.get(key, "")).strip()
                if raw not in {"", "nan"}:
                    total += int(float(raw))
            row[f"{key}_sum"] = total
        rows.append(row)
    write_csv(out_dir / "final_test_summary.csv", rows)
    if not rows:
        return
    lines = [
        "% generated by src.analysis - do not edit by hand",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Level & $n$ & Acc. & Prec. & Rec. & F1 & TP/TN/FP/FN \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{_tex_escape(row['level'])} & {row['n']} & "
            f"{_fmt(row['test_accuracy_mean'])} & {_fmt(row['test_precision_mean'])} & "
            f"{_fmt(row['test_recall_mean'])} & {_fmt(row['test_f1_mean'])} & "
            f"{row['test_tp_sum']}/{row['test_tn_sum']}/"
            f"{row['test_fp_sum']}/{row['test_fn_sum']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (out_dir / "final_test_summary.tex").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of dicts as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def level_sort_key(exp_id: str, level: str):
    """Return a readable sort key for a level."""
    if exp_id == "E1_architecture":
        return tuple(int(x) for x in level[1:].split("x"))
    if exp_id in {"E3_allocation", "E12_budget"}:
        return int(level.split("_")[0][1:])
    if exp_id == "E5_alpha":
        return float(level.replace("alpha", ""))
    if exp_id == "E6_epsilon":
        return float(level.replace("eps", ""))
    if exp_id == "E8_informants":
        k, mode = level.split("_")
        return (int(k[1:]), mode)
    if exp_id == "E4_coefficients":
        b, g, d = (float(part[1:]) for part in level.split("_"))
        return (b, g, d)
    return level


def _tex_escape(text: str) -> str:
    """Escape level names such as N5_T100 / k5_fixed for LaTeX text mode."""
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _fmt(value: float, digits: int = 4) -> str:
    """Format a float to 4 decimals, or -- for NaN."""
    return "--" if not math.isfinite(value) else f"{value:.{digits}f}"


def write_booktabs(path: Path, exp_id: str, rows: list[dict]) -> None:
    """Write a booktabs summary table."""
    lines = [
        "% generated by src.analysis - do not edit by hand",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Level & Mean & SD & Median & 95\\% CI \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{_tex_escape(row['level'])} & {_fmt(row['val_accuracy_mean'])} & "
            f"{_fmt(row['val_accuracy_sd'])} & {_fmt(row['val_accuracy_median'])} & "
            f"[{_fmt(row['val_accuracy_ci_low'])}, {_fmt(row['val_accuracy_ci_high'])}] \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_test_table(path: Path, pairs: list[dict], kw_p: float) -> None:
    """Write a booktabs table of Dunn results."""
    lines = [
        "% generated by src.analysis - do not edit by hand",
        f"% Kruskal-Wallis p = {kw_p:.4g}",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "A & B & $p_{\\mathrm{Holm}}$ & Cliff's $\\delta$ \\\\",
        "\\midrule",
    ]
    for pair in pairs:
        lines.append(
            f"{_tex_escape(pair['a'])} & {_tex_escape(pair['b'])} & "
            f"{pair['p_holm']:.4g} & {pair['cliffs_delta']:+.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _save(fig, figures_dir: Path, name: str) -> None:
    """Save each figure as PDF and PNG."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_boxplots(groups, figures_dir: Path) -> None:
    """Plot one box plot per experiment."""
    by_exp: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for (exp_id, level), items in groups.items():
        values = np.array([r["val_accuracy"] for r in items])
        by_exp[exp_id].append((level, values))
    for exp_id, levels in sorted(by_exp.items()):
        levels.sort(key=lambda pair: level_sort_key(exp_id, pair[0]))
        fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(levels) + 2), 4))
        ax.boxplot([v for _, v in levels], tick_labels=[l for l, _ in levels])
        ax.set_ylabel("Validation accuracy")
        ax.set_title(exp_id)
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        _save(fig, figures_dir, f"{exp_id}_box")


def plot_convergence(figures_dir: Path, exp_id: str = "E3_allocation") -> None:
    """Plot best-so-far accuracy against evaluations for E3."""
    paths = sorted(HISTORY_DIR.glob(f"{exp_id}__*.csv"))
    if not paths:
        return
    series: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for path in paths:
        level = path.stem.split("__")[1]
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        evals = np.array([int(r["evaluations"]) for r in rows])
        acc = np.array([float(r["best_accuracy"]) for r in rows])
        series[level].append((evals, acc))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for level, runs in sorted(series.items()):
        # All runs of a level share the same evaluation grid.
        grid = runs[0][0]
        stacked = np.vstack([acc for _, acc in runs if acc.size == grid.size])
        if stacked.size == 0:
            continue
        mean = stacked.mean(axis=0)
        sd = stacked.std(axis=0, ddof=1) if stacked.shape[0] > 1 else np.zeros_like(mean)
        ax.plot(grid, mean, label=level)
        ax.fill_between(grid, mean - sd, mean + sd, alpha=0.15)
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Best training accuracy so far")
    ax.set_title(exp_id)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    _save(fig, figures_dir, f"{exp_id}_convergence")


def plot_architecture(groups, figures_dir: Path) -> None:
    """Plot E1 accuracy against parameter count."""
    rows = [
        (level, np.array([r["val_accuracy"] for r in items]))
        for (exp_id, level), items in groups.items()
        if exp_id == "E1_architecture"
    ]
    if not rows:
        return

    def n_params(level: str) -> int:
        hidden = [int(x) for x in level[1:].split("x")]
        return sum((n_in + 1) * n_out for n_in, n_out in zip([4] + hidden, hidden + [1]))

    rows.sort(key=lambda r: n_params(r[0]))
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [n_params(level) for level, _ in rows]
    means = [v.mean() for _, v in rows]
    sds = [v.std(ddof=1) if v.size > 1 else 0.0 for _, v in rows]
    ax.errorbar(xs, means, yerr=sds, fmt="o-", capsize=3)
    for (level, _), x, y in zip(rows, xs, means):
        ax.annotate(level, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("E1: architecture vs capacity")
    fig.tight_layout()
    _save(fig, figures_dir, "E1_architecture_vs_params")


def plot_boundary(groups, figures_dir: Path) -> None:
    """Plot E7 accuracy and violation rate."""
    rows = [
        (level, items)
        for (exp_id, level), items in groups.items()
        if exp_id == "E7_boundary"
    ]
    if not rows:
        return
    rows.sort()
    labels = [level for level, _ in rows]
    means = [np.mean([r["val_accuracy"] for r in items]) for _, items in rows]
    viol = [np.mean([r["violation_rate"] for r in items]) for _, items in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    axes[0].bar(labels, means)
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("E7: boundary handler")
    axes[1].bar(labels, viol, color="tab:orange")
    axes[1].set_ylabel("Mean bound-violation rate")
    axes[1].set_title("How often the bounds bind")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    _save(fig, figures_dir, "E7_boundary")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Run the analysis CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(RESULTS_DIR / "runs.csv"))
    parser.add_argument("--out", default=str(RESULTS_DIR))
    parser.add_argument("--figures", default=str(FIGURES_DIR))
    parser.add_argument("--history", default=None,
                        help="history directory (default: next to --out)")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    runs_path = Path(args.runs)
    if not runs_path.exists():
        raise SystemExit(f"no results file at {runs_path}; run src.experiments first")
    rows = load_rows(runs_path)
    groups = group_rows(rows)
    out_dir = Path(args.out)
    figures_dir = Path(args.figures)
    out_dir.mkdir(parents=True, exist_ok=True)

    history_dir = Path(args.history) if args.history else Path(args.out) / "history"
    summary = summarise_all(groups, history_dir=history_dir)
    write_csv(out_dir / "summary.csv", summary)
    write_normality(groups, out_dir)

    # One summary table and one test table per experiment.
    by_exp: dict[str, list[dict]] = defaultdict(list)
    for row in summary:
        by_exp[row["exp_id"]].append(row)
    for exp_id, exp_rows in sorted(by_exp.items()):
        exp_rows.sort(key=lambda r: level_sort_key(exp_id, r["level"]))
        write_booktabs(out_dir / f"{exp_id}_summary.tex", exp_id, exp_rows)

        levels = [r["level"] for r in exp_rows]
        arrays = [np.array([x["val_accuracy"] for x in groups[(exp_id, level)]]) for level in levels]
        pairs, kw_p = dunn_test(arrays, levels)
        write_test_table(out_dir / f"{exp_id}_tests.tex", pairs, kw_p)
        write_csv(
            out_dir / f"{exp_id}_tests.csv",
            [
                {
                    "a": p["a"], "b": p["b"], "z": p["z"],
                    "p_raw": p["p_raw"], "p_holm": p["p_holm"],
                    "cliffs_delta": p["cliffs_delta"], "kruskal_p": kw_p,
                }
                for p in pairs
            ],
        )

    # Test rows only exist with --evaluate-test.
    test_groups = {
        key: [r for r in items if math.isfinite(r["test_accuracy"])]
        for key, items in groups.items()
    }
    test_groups = {k: v for k, v in test_groups.items() if v}
    if test_groups:
        write_csv(out_dir / "summary_test.csv", summarise(test_groups, "test_accuracy"))
        write_final_test_summary(test_groups, out_dir)

    if not args.no_figures:
        plot_boxplots(groups, figures_dir)
        plot_convergence(figures_dir)
        plot_architecture(groups, figures_dir)
        plot_boundary(groups, figures_dir)

    print(f"Wrote summary to {out_dir}")
    print(f"Figures in {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
