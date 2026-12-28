"""Rank complete configurations by mean validation accuracy.

Reads results/runs.csv, keeps groups with at least --min-runs runs, ranks by
mean val_accuracy (ties: lower train_mse), writes results/final_selection.csv,
and prints the exact one-shot test command.

    python -m src.select_final
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from .config import RESULTS_DIR


def load_rows(path: Path) -> list[dict]:
    """Read exp_id, level, seed, val_accuracy, train_mse; skip bad rows."""
    rows: list[dict] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                val = float(row["val_accuracy"])
                mse = float(row["train_mse"])
            except (KeyError, ValueError):
                continue
            if not (math.isfinite(val) and math.isfinite(mse)):
                continue
            rows.append(
                {
                    "exp_id": row["exp_id"],
                    "level": row["level"],
                    "seed": int(row["seed"]),
                    "val_accuracy": val,
                    "train_mse": mse,
                }
            )
    return rows


def select(rows: list[dict], min_runs: int = 30) -> list[dict]:
    """Group by (exp_id, level); rank complete groups by mean val_accuracy."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["exp_id"], row["level"])].append(row)

    ranked: list[dict] = []
    for (exp_id, level), items in groups.items():
        if len(items) < min_runs:
            continue
        values = [r["val_accuracy"] for r in items]
        mses = [r["train_mse"] for r in items]
        mean = sum(values) / len(values)
        # Sample standard deviation.
        sd = (
            math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
            if len(values) > 1
            else 0.0
        )
        ranked.append(
            {
                "exp_id": exp_id,
                "level": level,
                "n": len(values),
                "val_accuracy_mean": mean,
                "val_accuracy_sd": sd,
                "train_mse_mean": sum(mses) / len(mses),
            }
        )
    # Higher mean first; on a tie, lower training MSE.
    ranked.sort(key=lambda r: (-r["val_accuracy_mean"], r["train_mse_mean"]))
    return ranked


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of dicts as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Run the selection CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(RESULTS_DIR / "runs.csv"))
    parser.add_argument("--out", default=str(RESULTS_DIR / "final_selection.csv"))
    parser.add_argument("--min-runs", type=int, default=30)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)

    runs_path = Path(args.runs)
    if not runs_path.exists():
        raise SystemExit(
            f"no results at {runs_path}; run the 30-run sweep first "
            "(python -m src.experiments --suite all --runs 30 --workers 4)"
        )
    rows = load_rows(runs_path)
    ranked = select(rows, min_runs=args.min_runs)
    if not ranked:
        raise SystemExit(
            f"no configuration has at least {args.min_runs} complete runs; "
            "finish the sweep before selecting"
        )

    write_csv(Path(args.out), ranked)
    print(f"{'rank':>4}  {'exp_id':22s} {'level':28s} {'n':>3}  "
          f"{'val mean':>9} {'val SD':>8} {'train MSE':>10}")
    for rank, row in enumerate(ranked[: args.top], start=1):
        print(
            f"{rank:>4}  {row['exp_id']:22s} {row['level']:28s} {row['n']:>3}  "
            f"{row['val_accuracy_mean']:>9.4f} {row['val_accuracy_sd']:>8.4f} "
            f"{row['train_mse_mean']:>10.5f}"
        )

    best = ranked[0]
    print("\nFrozen final configuration (by mean validation accuracy):")
    print(f"  exp_id = {best['exp_id']}")
    print(f"  level  = {best['level']}")
    print(f"  mean validation accuracy = {best['val_accuracy_mean']:.4f} "
          f"(SD {best['val_accuracy_sd']:.4f}, n={best['n']})")
    print("\nNow evaluate the test set ONCE with exactly this command:")
    print(
        "  python -m src.experiments --suite all "
        f"--only-exp {best['exp_id']} --only-level {best['level']} "
        "--runs 30 --workers 4 --evaluate-test "
        "--out results/final_test/runs.csv"
    )
    print("\nDo not rerun it or change the configuration after seeing the test result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
