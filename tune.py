"""Select neural-network training settings using validation data only.

Run this module from the EpiLab workspace root so the sibling component
packages are importable::

    python -m neural_network.tune --seeds 3346 3347 3348

Test feature values and beta targets are never accessed by the candidate
evaluation function. A selected configuration can be written for a later,
separately declared test run.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from data.dataset import OutbreakDataset, generate_dataset
from neural_network.model import BetaEstimator
from neural_network.run_experiment import load_settings, validate_settings, write_json


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainingCandidate:
    """One predeclared set of optimization settings."""

    epochs: int
    batch_size: int
    learning_rate: float
    patience: int

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "patience"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")


def resolve_from_root(path: str | Path) -> Path:
    """Resolve command-line paths relative to the shared workspace root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def make_candidates(
    epochs: int,
    learning_rates: list[float],
    batch_sizes: list[int],
    patiences: list[int],
) -> list[TrainingCandidate]:
    """Return a deterministic grid with duplicate candidates removed."""
    candidates = {
        TrainingCandidate(epochs, batch_size, learning_rate, patience)
        for learning_rate in learning_rates
        for batch_size in batch_sizes
        for patience in patiences
    }
    if not candidates:
        raise ValueError("At least one training candidate is required")
    return sorted(
        candidates,
        key=lambda item: (item.learning_rate, item.batch_size, item.patience, item.epochs),
    )


def evaluate_candidate(
    dataset: OutbreakDataset,
    candidate: TrainingCandidate,
    seed: int,
) -> dict:
    """Fit on training rows and score on validation rows without using test values."""
    train = dataset.split == "train"
    validation = dataset.split == "validation"
    if not np.any(train) or not np.any(validation):
        raise ValueError("Dataset must contain nonempty training and validation splits")

    model = BetaEstimator(input_size=dataset.counts.shape[1], hidden_size=32, seed=seed)
    history = model.fit(
        dataset.counts[train],
        dataset.beta[train],
        dataset.counts[validation],
        dataset.beta[validation],
        **asdict(candidate),
    )
    predictions = model.predict(dataset.counts[validation])
    errors = predictions - dataset.beta[validation]
    return {
        "seed": seed,
        "n_training": int(np.sum(train)),
        "n_validation": int(np.sum(validation)),
        "validation_mae": float(np.mean(np.abs(errors))),
        "validation_rmse": float(np.sqrt(np.mean(errors**2))),
        "best_epoch": model.best_epoch,
        "epochs_run": len(history["train_mse"]),
        "best_validation_mse": float(min(history["validation_mse"])),
    }


def aggregate_candidate(candidate: TrainingCandidate, runs: list[dict]) -> dict:
    """Summarize one candidate across tuning seeds using population deviations."""
    validation_mae = np.asarray([run["validation_mae"] for run in runs])
    validation_rmse = np.asarray([run["validation_rmse"] for run in runs])
    return {
        "training": asdict(candidate),
        "mean_validation_mae": float(validation_mae.mean()),
        "std_validation_mae": float(validation_mae.std()),
        "mean_validation_rmse": float(validation_rmse.mean()),
        "std_validation_rmse": float(validation_rmse.std()),
        "runs": runs,
    }


def rank_candidates(results: list[dict]) -> list[dict]:
    """Rank by mean validation MAE, then variability and stable setting values."""
    return sorted(
        results,
        key=lambda result: (
            result["mean_validation_mae"],
            result["std_validation_mae"],
            result["training"]["learning_rate"],
            result["training"]["batch_size"],
            result["training"]["patience"],
            result["training"]["epochs"],
        ),
    )


def tune(
    settings: dict,
    seeds: list[int],
    candidates: list[TrainingCandidate],
) -> list[dict]:
    """Generate fixed seeded datasets and rank all candidates on validation rows."""
    config = validate_settings(settings)
    datasets = {
        seed: generate_dataset(
            n_outbreaks=settings["num_outbreaks"],
            seed=seed,
            config=config,
            beta_range=tuple(settings["beta_bounds"]),
        )
        for seed in seeds
    }
    results = []
    for index, candidate in enumerate(candidates, 1):
        print(
            f"Candidate {index}/{len(candidates)}: "
            f"lr={candidate.learning_rate:g}, batch={candidate.batch_size}, "
            f"patience={candidate.patience}, epochs={candidate.epochs}"
        )
        runs = [evaluate_candidate(datasets[seed], candidate, seed) for seed in seeds]
        aggregate = aggregate_candidate(candidate, runs)
        print(f"  Mean validation MAE: {aggregate['mean_validation_mae']:.6f}")
        results.append(aggregate)
    return rank_candidates(results)


def parse_seeds(values: list[int], name: str) -> list[int]:
    """Validate a nonempty list of distinct nonnegative integer seeds."""
    if not values or any(value < 0 for value in values) or len(set(values)) != len(values):
        raise ValueError(f"{name} must contain distinct nonnegative integers")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--num-outbreaks", type=int, help="Override dataset size for tuning")
    parser.add_argument("--seeds", type=int, nargs="+", default=[3346, 3347, 3348])
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[0.0005, 0.001, 0.002])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--patiences", type=int, nargs="+", default=[30])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/alan_validation_tuning/results.json"),
    )
    parser.add_argument("--selected-config", type=Path)
    parser.add_argument("--selected-seeds", type=int, nargs="+")
    parser.add_argument("--selected-output-dir", type=str)
    args = parser.parse_args(argv)

    settings = load_settings(resolve_from_root(args.config))
    if args.num_outbreaks is not None:
        settings["num_outbreaks"] = args.num_outbreaks
    seeds = parse_seeds(args.seeds, "seeds")
    candidates = make_candidates(
        args.epochs,
        args.learning_rates,
        args.batch_sizes,
        args.patiences,
    )
    ranked = tune(settings, seeds, candidates)
    selected = ranked[0]

    selected_config_path = None
    if args.selected_config is not None:
        selected_settings = deepcopy(settings)
        selected_settings["training"] = deepcopy(selected["training"])
        if args.selected_seeds is not None:
            selected_settings["seeds"] = parse_seeds(args.selected_seeds, "selected_seeds")
        if args.selected_output_dir is not None:
            if not args.selected_output_dir.strip():
                raise ValueError("selected_output_dir must be nonempty")
            selected_settings["output_dir"] = args.selected_output_dir
        validate_settings(selected_settings)
        selected_config_path = resolve_from_root(args.selected_config)
        write_json(selected_config_path, selected_settings)

    payload = {
        "selection_status": "validation-selected; test features and targets not accessed",
        "selection_rule": (
            "Lowest mean validation MAE across seeds; ties use validation MAE standard "
            "deviation followed by deterministic setting values"
        ),
        "source_config": str(resolve_from_root(args.config)),
        "num_outbreaks": settings["num_outbreaks"],
        "tuning_seeds": seeds,
        "split_usage": {
            "train": "fit weights and preprocessing statistics",
            "validation": "early stopping and candidate ranking",
            "test": "feature values and beta targets not accessed",
        },
        "selected": selected,
        "ranked_candidates": ranked,
        "selected_config": str(selected_config_path) if selected_config_path else None,
    }
    output_path = resolve_from_root(args.output)
    write_json(output_path, payload)
    print(f"Selected settings: {selected['training']}")
    print(f"Saved tuning evidence to {output_path}")
    if selected_config_path:
        print(f"Saved selected configuration to {selected_config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
