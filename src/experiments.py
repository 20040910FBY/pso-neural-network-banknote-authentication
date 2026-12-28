from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import (
    ANNConfig,
    DATA_PATH,
    PSOConfig,
    RESULTS_DIR,
    RunSpec,
    baseline_spec,
)
from .data import Datasets, load_datasets
from .fitness import FitnessEvaluator, SolutionCodec, classification_metrics
from .pso import PSO


# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------
def _clone(
    base: RunSpec,
    exp_id: str,
    level: str,
    *,
    ann: ANNConfig | None = None,
    pso: PSOConfig | None = None,
    standardise: bool | None = None,
    notes: str = "",
) -> RunSpec:
    """Copy the baseline and change one field."""
    spec = copy.deepcopy(base)
    spec.exp_id = exp_id
    spec.level = level
    if ann is not None:
        spec.ann = ann
    if pso is not None:
        spec.pso = pso
    if standardise is not None:
        spec.standardise = standardise
    spec.notes = notes
    spec.validate()
    return spec


def _level_hidden(hidden: list[int]) -> str:
    """Build a level name such as h4 or h8x8."""
    return "h" + "x".join(str(h) for h in hidden)


def build_specs(suite: str) -> list[RunSpec]:
    """Return the RunSpec list for a suite."""
    base = baseline_spec()
    specs: list[RunSpec] = []
    if suite == "baseline":
        return [base]

    if suite in {"must", "all"}:
        # E1 - architecture: hidden widths (tanh)
        for hidden in ([4], [8], [16], [32], [8, 8], [16, 16]):
            specs.append(
                _clone(
                    base,
                    "E1_architecture",
                    _level_hidden(hidden),
                    ann=ANNConfig(
                        hidden_layers=list(hidden),
                        hidden_activations=["tanh"] * len(hidden),
                    ),
                )
            )
        # E2 - hidden activation at the baseline width
        for act in ("logistic", "tanh", "relu"):
            specs.append(
                _clone(
                    base,
                    "E2_activation",
                    act,
                    ann=ANNConfig(hidden_layers=[8], hidden_activations=[act]),
                )
            )
        # E3 - evaluation budget allocation (500 evaluations)
        for n, t in ((5, 100), (10, 50), (25, 20), (50, 10), (100, 5)):
            specs.append(
                _clone(
                    base,
                    "E3_allocation",
                    f"N{n}_T{t}",
                    pso=replace(base.pso, swarm_size=n, iterations=t),
                )
            )
        # E4 - beta/gamma/delta. The constriction level (sum 2.9889) is a
        # separate control; the rest follow the lecture's sum-to-4 rule.
        combos = [
            (2.0, 2.0, 0.0),            # classic c1 = c2 = 2
            (1.49445, 1.49445, 0.0),    # constriction baseline
            (2.0, 1.0, 1.0),
            (1.0, 2.0, 1.0),
            (1.0, 1.0, 2.0),
            (0.0, 4.0, 0.0),
            (4.0, 0.0, 0.0),
            (0.0, 0.0, 4.0),
            (1.333, 1.333, 1.333),
            (2.0, 0.0, 2.0),
            (0.0, 2.0, 2.0),
        ]
        for b, g, d in combos:
            specs.append(
                _clone(
                    base,
                    "E4_coefficients",
                    f"b{b:g}_g{g:g}_d{d:g}",
                    pso=replace(base.pso, beta=b, gamma=g, delta=d),
                )
            )
        # E5 - inertia weight
        for alpha in (0.4, 0.6, 0.729, 0.9):
            specs.append(
                _clone(
                    base,
                    "E5_alpha",
                    f"alpha{alpha:g}",
                    pso=replace(base.pso, alpha=alpha),
                )
            )
        # E6 - step size
        for eps in (0.5, 1.0, 1.5):
            specs.append(
                _clone(
                    base,
                    "E6_epsilon",
                    f"eps{eps:g}",
                    pso=replace(base.pso, epsilon=eps),
                )
            )

    if suite in {"should", "all"}:
        # E7 - boundary handling
        for boundary in ("clamp", "reject", "reflect", "reset"):
            specs.append(
                _clone(
                    base,
                    "E7_boundary",
                    boundary,
                    pso=replace(base.pso, boundary=boundary),
                )
            )
        # E8 - number of informants and selection mode
        for k in (1, 3, 5, 8, 24):
            for mode in ("fixed", "resample"):
                specs.append(
                    _clone(
                        base,
                        "E8_informants",
                        f"k{k}_{mode}",
                        pso=replace(base.pso, n_informants=k, informant_mode=mode),
                    )
                )
        # E9 - initialisation range
        init_levels = [
            ("uniform", 1.0, "uniform_pm1"),
            ("uniform", 0.5, "uniform_pm0.5"),
            ("xavier", 1.0, "xavier"),
        ]
        for kind, bound, level in init_levels:
            specs.append(
                _clone(
                    base,
                    "E9_initialisation",
                    level,
                    pso=replace(base.pso, init_kind=kind, init_bound=bound),
                )
            )
        # E10 - input standardisation
        for std in (True, False):
            specs.append(
                _clone(
                    base,
                    "E10_standardisation",
                    "on" if std else "off",
                    standardise=std,
                )
            )
        # E11 - activation-function encoding (one hidden layer => one gene).
        # Keeping the baseline width makes this a true one-factor change.
        for enc in (False, True):
            specs.append(
                _clone(
                    base,
                    "E11_activation_encoding",
                    "encoded" if enc else "fixed",
                    ann=ANNConfig(
                        hidden_layers=[8],
                        hidden_activations=["tanh"],
                        activation_encoding=enc,
                    ),
                )
            )

    if suite in {"nice", "all"}:
        # E12 - budget robustness
        for n, t in ((25, 10), (25, 20), (25, 40)):
            specs.append(
                _clone(
                    base,
                    "E12_budget",
                    f"N{n}_T{t}",
                    pso=replace(base.pso, swarm_size=n, iterations=t),
                )
            )

    if not specs:
        raise ValueError(f"unknown suite: {suite}")
    return specs


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
_BASE: Datasets | None = None


def _worker_init(data_path: str) -> None:
    """Load the shared datasets in each worker process."""
    global _BASE
    _BASE = load_datasets(data_path, standardise=False)


def _standardise(ds: Datasets) -> Datasets:
    """Standardise with z = (x - mean)/std fitted on the fit rows."""
    mean = ds.X_fit.mean(axis=0)
    std = ds.X_fit.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return Datasets(
        X_fit=(ds.X_fit - mean) / std,
        y_fit=ds.y_fit,
        X_val=(ds.X_val - mean) / std,
        y_val=ds.y_val,
        X_test=(ds.X_test - mean) / std,
        y_test=ds.y_test,
        scaler_mean=mean,
        scaler_std=std,
    )


def run_one(args: tuple[dict, int, bool, bool, str]) -> dict:
    """Run one (spec, seed); top-level for Windows pickling."""
    spec_dict, seed, evaluate_test, save_theta, data_path = args
    global _BASE
    if _BASE is None:
        _BASE = load_datasets(data_path, standardise=False)
    spec = RunSpec.from_dict(spec_dict)
    spec.pso.seed = seed
    ds = _standardise(_BASE) if spec.standardise else _BASE

    codec = SolutionCodec(
        spec.ann,
        x_min=spec.pso.x_min,
        x_max=spec.pso.x_max,
        init_kind=spec.pso.init_kind,
        init_bound=spec.pso.init_bound,
    )
    evaluator = FitnessEvaluator(ds.X_fit, ds.y_fit, codec)
    pso = PSO(
        spec.pso,
        dimensions=codec.dimensions,
        lower=codec.lower,
        upper=codec.upper,
        init_lower=codec.init_lower,
        init_upper=codec.init_upper,
    )

    t0 = time.perf_counter()
    best_position, best_score, history = pso.run(evaluator)
    elapsed = time.perf_counter() - t0

    val_eval = FitnessEvaluator(ds.X_val, ds.y_val, codec)
    val_acc, val_mse = val_eval(best_position)

    row = {
        "exp_id": spec.exp_id,
        "level": spec.level,
        "seed": seed,
        "train_accuracy": best_score[0],
        "train_mse": best_score[1],
        "val_accuracy": val_acc,
        "val_mse": val_mse,
        "test_accuracy": float("nan"),
        "test_mse": float("nan"),
        "test_precision": float("nan"),
        "test_recall": float("nan"),
        "test_f1": float("nan"),
        "test_tp": "",
        "test_tn": "",
        "test_fp": "",
        "test_fn": "",
        "evaluations": pso.evaluations,
        "expected_evaluations": pso.expected_evaluations(),
        "violation_rate": pso.violation_rate,
        "time_s": elapsed,
        "history": history.tolist(),
        "eval_history": pso.eval_history,
        "theta_path": "",
    }

    if evaluate_test:
        mlp = codec.decode(best_position)
        metrics = classification_metrics(mlp, ds.X_test, ds.y_test)
        row.update(
            {
                "test_accuracy": metrics.accuracy,
                "test_mse": metrics.mse,
                "test_precision": metrics.precision,
                "test_recall": metrics.recall,
                "test_f1": metrics.f1,
                "test_tp": metrics.tp,
                "test_tn": metrics.tn,
                "test_fp": metrics.fp,
                "test_fn": metrics.fn,
            }
        )

    if save_theta:
        theta_dir = RESULTS_DIR / "theta"
        theta_dir.mkdir(parents=True, exist_ok=True)
        path = theta_dir / f"{spec.exp_id}__{spec.level}__seed{seed}.npy"
        np.save(path, best_position)
        row["theta_path"] = str(path)
    return row


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _run_id(row: dict) -> str:
    """Build the unique run id used for history files."""
    return f"{row['exp_id']}__{row['level']}__seed{row['seed']}"


def _write_history(row: dict, history_dir: Path) -> None:
    """Write iteration, evaluations, best_accuracy for one run."""
    history_dir.mkdir(parents=True, exist_ok=True)
    path = history_dir / f"{_run_id(row)}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["iteration", "evaluations", "best_accuracy"])
        for i, (evals, acc) in enumerate(
            zip(row["eval_history"], row["history"]), start=1
        ):
            writer.writerow([i, evals, acc])


def main(argv: list[str] | None = None) -> int:
    """Run the experiment CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="must",
                        choices=["baseline", "must", "should", "nice", "all"])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=0,
                        help="first seed; runs use seeds SEEDS..SEEDS+RUNS-1")
    parser.add_argument("--out", default=str(RESULTS_DIR / "runs.csv"))
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--evaluate-test", action="store_true",
                        help="score the frozen final config on the test set")
    parser.add_argument("--save-theta", action="store_true",
                        help="save the best parameter vector for every run")
    parser.add_argument("--limit", type=int, default=0,
                        help="only the first N specs (smoke testing)")
    parser.add_argument("--only-exp", default=None,
                        help="run only this experiment id (e.g. E5_alpha)")
    parser.add_argument("--only-level", default=None,
                        help="run only this level within --only-exp")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    specs = build_specs(args.suite)
    if args.only_exp is not None:
        specs = [s for s in specs if s.exp_id == args.only_exp]
    if args.only_level is not None:
        specs = [s for s in specs if s.level == args.only_level]
    if not specs:
        raise SystemExit("no specs match the requested --only-exp/--only-level")
    if args.evaluate_test:
        if len(specs) != 1:
            raise SystemExit(
                "--evaluate-test must be used for exactly ONE configuration; "
                "pass --only-exp and --only-level"
            )
        if args.runs != 30:
            raise SystemExit(
                "--evaluate-test must use --runs 30 for the frozen final configuration"
            )
    if args.limit:
        specs = specs[: args.limit]
    jobs = []
    for spec in specs:
        for seed in range(args.seeds, args.seeds + args.runs):
            jobs.append((spec.to_dict(), seed, args.evaluate_test,
                         args.save_theta, args.data))

    if args.dry_run:
        print(f"{len(specs)} specs x {args.runs} runs = {len(jobs)} runs")
        for spec in specs:
            print(f"  {spec.exp_id:24s} {spec.level}")
        return 0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # History and metadata follow --out, so a custom output never overwrites
    # the main run's history.
    history_dir = out_path.parent / "history"
    last_run_path = out_path.parent / "last_run.json"

    fields = [
        "exp_id", "level", "seed",
        "train_accuracy", "train_mse", "val_accuracy", "val_mse",
        "test_accuracy", "test_mse", "test_precision", "test_recall", "test_f1",
        "test_tp", "test_tn", "test_fp", "test_fn",
        "evaluations", "expected_evaluations", "violation_rate", "time_s",
        "theta_path",
    ]

    # history/eval_history go to separate files, not the main CSV.
    def csv_row(row: dict) -> dict:
        return {key: row[key] for key in fields}

    n_done = 0
    t_start = time.perf_counter()
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        if args.workers <= 1:
            _worker_init(args.data)
            for job in jobs:
                row = run_one(job)
                _write_history(row, history_dir)
                writer.writerow(csv_row(row))
                fh.flush()
                n_done += 1
                _progress(n_done, len(jobs), t_start, row)
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_worker_init,
                initargs=(args.data,),
            ) as pool:
                futures = {pool.submit(run_one, job): job for job in jobs}
                for future in as_completed(futures):
                    row = future.result()
                    _write_history(row, history_dir)
                    writer.writerow(csv_row(row))
                    fh.flush()
                    n_done += 1
                    _progress(n_done, len(jobs), t_start, row)

    with last_run_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "suite": args.suite,
                "runs": args.runs,
                "specs": len(specs),
                "total": len(jobs),
                "out": str(out_path),
                "evaluate_test": args.evaluate_test,
            },
            fh,
            indent=2,
        )
    print(f"\nWrote {out_path} ({n_done} rows)")
    return 0


def _progress(done: int, total: int, start: float, row: dict) -> None:
    """Print a progress line every 25 runs."""
    elapsed = time.perf_counter() - start
    rate = done / elapsed if elapsed else 0.0
    if done == total or done % 25 == 0:
        print(
            f"[{done:5d}/{total}] {row['exp_id']}/{row['level']} "
            f"seed={row['seed']} val={row['val_accuracy']:.4f} "
            f"({rate:.1f} runs/s)"
        )


if __name__ == "__main__":
    raise SystemExit(main())
