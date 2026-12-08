"""Run the proposal's synthetic-data experiment across the sibling component repositories."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np

from baseline.sir_fitting import SIRFitter
from data.dataset import generate_dataset, save_dataset
from evaluation.metrics import evaluate_estimator, subgroup_metrics
from neural_network.model import BetaEstimator
from simulator.sir import SIRConfig


ROOT = WORKSPACE_ROOT
DEFAULT_CONFIG = ROOT / "configs" / "default.json"
if not DEFAULT_CONFIG.exists():
    DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "default.json"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_settings(path: Path) -> dict:
    settings = json.loads(path.read_text(encoding="utf-8"))
    required = {"num_outbreaks", "seeds", "beta_bounds", "simulation", "training", "evaluation", "output_dir"}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError(f"Configuration must have exactly these keys: {sorted(required)}")
    return settings


def validate_settings(settings: dict) -> SIRConfig:
    n = settings["num_outbreaks"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 20:
        raise ValueError("num_outbreaks must be an integer of at least 20")
    seeds = settings["seeds"]
    if not isinstance(seeds, list) or not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds
    ) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a nonempty list of distinct nonnegative integers")
    bounds = np.asarray(settings["beta_bounds"], dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or not 0 <= bounds[0] < bounds[1]:
        raise ValueError("beta_bounds must contain two finite, increasing, nonnegative values")
    config = SIRConfig(**settings["simulation"])
    settings["simulation"] = asdict(config)
    if config.days != 21:
        raise ValueError("The proposed model requires simulation.days = 21")
    if config.reporting_probability <= 0:
        raise ValueError("Training reporting_probability must be greater than zero")
    evaluation = settings["evaluation"]
    if set(evaluation) != {"sensitivity_reporting_probability", "low_case_threshold"}:
        raise ValueError("evaluation requires sensitivity_reporting_probability and low_case_threshold")
    sensitivity = evaluation["sensitivity_reporting_probability"]
    if not np.isfinite(sensitivity) or not 0 <= sensitivity <= config.reporting_probability:
        raise ValueError("Sensitivity reporting probability must be between zero and the training probability")
    threshold = evaluation["low_case_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError("low_case_threshold must be a nonnegative integer")
    training = settings["training"]
    if set(training) != {"epochs", "batch_size", "learning_rate", "patience"}:
        raise ValueError("training requires epochs, batch_size, learning_rate, and patience")
    for key in ("epochs", "batch_size", "patience"):
        if isinstance(training[key], bool) or not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if not np.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0:
        raise ValueError("training.learning_rate must be finite and positive")
    if not isinstance(settings["output_dir"], str) or not settings["output_dir"].strip():
        raise ValueError("output_dir must be a nonempty path")
    return config


def evaluate_condition(model, baseline, counts, beta, outbreak_ids, reporting_probability, settings):
    predictions = {"neural_network": model.predict(counts), "baseline": baseline.predict(counts)}
    results = {}
    for name, estimator in (("neural_network", model), ("baseline", baseline)):
        results[name] = evaluate_estimator(estimator, counts, beta)
        results[name]["by_outbreak_size"] = subgroup_metrics(
            beta, predictions[name], counts,
            low_case_threshold=settings["evaluation"]["low_case_threshold"],
        )
    baseline_mae = results["baseline"]["mae"]
    improvement = 100 * (baseline_mae - results["neural_network"]["mae"]) / baseline_mae if baseline_mae else None
    results.update({
        "actual_reporting_probability": reporting_probability,
        "estimator_reporting_assumption": settings["simulation"]["reporting_probability"],
        "mae_improvement_percent": improvement,
        "tentative_10_percent_goal_met": improvement is not None and improvement >= 10,
    })
    rows = [
        {
            "outbreak_id": str(outbreak_ids[i]),
            "reporting_probability": reporting_probability,
            "total_reported_cases": int(counts[i].sum()),
            "true_beta": float(beta[i]),
            "neural_network_beta": float(predictions["neural_network"][i]),
            "baseline_beta": float(predictions["baseline"][i]),
        }
        for i in range(len(beta))
    ]
    return results, rows, predictions


def run_seed(settings: dict, config: SIRConfig, seed: int, output: Path, make_plots: bool) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    dataset = generate_dataset(
        n_outbreaks=settings["num_outbreaks"], seed=seed, config=config,
        beta_range=tuple(settings["beta_bounds"]),
    )
    save_dataset(dataset, output / "dataset.csv")
    train, validation, test = (dataset.split == split for split in ("train", "validation", "test"))
    model = BetaEstimator(input_size=config.days, hidden_size=32, seed=seed)
    history = model.fit(
        dataset.counts[train], dataset.beta[train],
        dataset.counts[validation], dataset.beta[validation], **settings["training"],
    )
    model.save(output / "model.npz")
    write_json(output / "history.json", history)
    baseline = SIRFitter(config=config, beta_bounds=tuple(settings["beta_bounds"]))
    test_counts, test_beta = dataset.counts[test], dataset.beta[test]
    sensitivity = settings["evaluation"]["sensitivity_reporting_probability"]
    conditions = [("standard", config.reporting_probability, test_counts)]
    if sensitivity < config.reporting_probability:
        # Thinning preserves the same held-out outbreaks and true beta values.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 500]))
        reduced = rng.binomial(test_counts.astype(np.int64), sensitivity / config.reporting_probability)
        conditions.append(("reduced_reporting", sensitivity, reduced))
    results, prediction_rows = {}, []
    for name, probability, counts in conditions:
        metrics, rows, predictions = evaluate_condition(
            model, baseline, counts, test_beta, dataset.outbreak_id[test], probability, settings,
        )
        results[name] = metrics
        prediction_rows.extend({"condition": name, **row} for row in rows)
        if make_plots:
            from visualization.plots import save_figures
            save_figures(test_beta, predictions["neural_network"], predictions["baseline"], history, output / "figures" / name)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    result = {"seed": seed, "epochs_run": len(history["train_mse"]), "conditions": results}
    write_json(output / "metrics.json", result)
    return result


def aggregate_results(runs: list[dict]) -> dict:
    aggregate = {}
    for condition in runs[0]["conditions"]:
        aggregate[condition] = {}
        for method in ("neural_network", "baseline"):
            aggregate[condition][method] = {}
            for metric in ("mae", "rmse", "inference_ms_per_outbreak"):
                values = [run["conditions"][condition][method][metric] for run in runs]
                aggregate[condition][method][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        neural_mae = aggregate[condition]["neural_network"]["mae"]["mean"]
        baseline_mae = aggregate[condition]["baseline"]["mae"]["mean"]
        aggregate[condition]["mae_improvement_percent"] = 100 * (baseline_mae - neural_mae) / baseline_mae if baseline_mae else None
    return aggregate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--num-outbreaks", type=int, help="Override dataset size (minimum 20)")
    parser.add_argument("--epochs", type=int, help="Override maximum training epochs")
    parser.add_argument("--seeds", type=int, nargs="+", help="Independent dataset/training seeds")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config)
        if args.num_outbreaks is not None:
            settings["num_outbreaks"] = args.num_outbreaks
        if args.epochs is not None:
            settings["training"]["epochs"] = args.epochs
        if args.seeds is not None:
            settings["seeds"] = args.seeds
        if args.output_dir is not None:
            settings["output_dir"] = str(args.output_dir)
        config = validate_settings(settings)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_settings.json", {
        "settings": settings,
        "versions": {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "scipy", "matplotlib")}},
        "evaluation_protocol": {
            "split_fractions": {"train": 0.7, "validation": 0.15, "test": 0.15},
            "feature_scaling": "log1p then standardize using training data only",
            "sensitivity": "Thin the same held-out reports; keep both estimators calibrated to training reporting probability",
            "timing": "One warmed batch prediction, divided by number of test outbreaks; excludes training, imports and file I/O",
            "mae_units": "beta per day",
            "low_cases": f"Total observed cases at most {settings['evaluation']['low_case_threshold']}",
            "across_seed_std": "Population standard deviation; zero for a single seed",
        },
    })
    runs = []
    for seed in settings["seeds"]:
        print(f"Running seed {seed} ({settings['num_outbreaks']} outbreaks)...", flush=True)
        run = run_seed(settings, config, seed, output / f"seed_{seed}", not args.no_plots)
        runs.append(run)
        standard = run["conditions"]["standard"]
        print(f"  Test MAE: NN={standard['neural_network']['mae']:.5f}; SIR={standard['baseline']['mae']:.5f}", flush=True)
    write_json(output / "summary.json", {"n_seeds": len(runs), "aggregate": aggregate_results(runs), "runs": runs})
    print(f"Saved experiment outputs to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
