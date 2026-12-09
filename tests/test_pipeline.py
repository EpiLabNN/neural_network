"""Scientific invariants and integration checks; run with unittest discovery."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from baseline.sir_fitting import SIRFitter
from data.dataset import OutbreakDataset, generate_dataset, load_dataset, save_dataset
from evaluation.metrics import mean_absolute_error, root_mean_squared_error, subgroup_metrics
from neural_network.model import BetaEstimator
from neural_network.tune import TrainingCandidate, evaluate_candidate, rank_candidates
from neural_network.run_experiment import ROOT, aggregate_results, load_settings, run_seed, validate_settings
from simulator.sir import SIRConfig, expected_reports, simulate_sir


class SimulationTests(unittest.TestCase):
    def test_population_conservation_and_reporting(self):
        config = SIRConfig()
        first = simulate_sir(0.3, config, np.random.default_rng(7))
        second = simulate_sir(0.3, config, np.random.default_rng(7))
        np.testing.assert_array_equal(first.reported_cases, second.reported_cases)
        np.testing.assert_array_equal(first.susceptible + first.infected + first.recovered, config.population)
        for compartment in (first.susceptible, first.infected, first.recovered):
            self.assertTrue(np.all(compartment >= 0))
        self.assertTrue(np.all(first.reported_cases <= first.new_infections))
        np.testing.assert_array_equal(-np.diff(first.susceptible), first.new_infections)
        np.testing.assert_array_equal(np.diff(first.recovered), first.recoveries)

    def test_zero_transmission_and_reporting(self):
        self.assertEqual(simulate_sir(0, rng=np.random.default_rng(8)).new_infections.sum(), 0)
        zero_reporting = replace(SIRConfig(), reporting_probability=0)
        self.assertEqual(simulate_sir(0.4, zero_reporting, np.random.default_rng(8)).reported_cases.sum(), 0)
        np.testing.assert_allclose(expected_reports(0.2, replace(SIRConfig(), reporting_probability=0.35)), expected_reports(0.2) / 2)

    def test_invalid_compartments_and_parameters(self):
        for parameters in ({"gamma": -1}, {"days": 0}, {"population": 5}, {"reporting_probability": 1.1}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                SIRConfig(**parameters)


class DatasetTests(unittest.TestCase):
    def test_reproducible_split_and_roundtrip(self):
        first, second = generate_dataset(100, 42), generate_dataset(100, 42)
        np.testing.assert_array_equal(first.counts, second.counts)
        np.testing.assert_array_equal(first.split, second.split)
        self.assertEqual(first.metadata["split_sizes"], {"train": 70, "validation": 15, "test": 15})
        self.assertEqual(len(set(first.outbreak_id)), 100)
        with tempfile.TemporaryDirectory() as directory:
            restored = load_dataset(save_dataset(first, Path(directory) / "dataset.csv"))
        np.testing.assert_array_equal(restored.counts, first.counts)
        np.testing.assert_array_equal(restored.beta, first.beta)
        self.assertEqual(restored.metadata, first.metadata)

    def test_invalid_dataset_rejected(self):
        with self.assertRaises(ValueError):
            OutbreakDataset(np.array([[0.5]]), np.array([0.2]), np.array(["train"]), np.array(["a"]))


class EstimatorTests(unittest.TestCase):
    def test_baseline_recovers_deterministic_beta_including_bounds(self):
        truth = np.array([0.08, 0.15, 0.3, 0.45])
        predictions = SIRFitter().predict(np.stack([expected_reports(beta) for beta in truth]))
        np.testing.assert_allclose(predictions, truth, atol=1e-6)

    def test_model_learns_uses_train_statistics_and_roundtrips(self):
        rng = np.random.default_rng(9)
        X = rng.poisson(8, size=(160, 21))
        y = 0.1 + 0.03 * np.log1p(X[:, 0]) + 0.02 * np.log1p(X[:, 1])
        model = BetaEstimator(seed=9)
        history = model.fit(X[:120], y[:120], X[120:], y[120:], epochs=100, patience=20, batch_size=32)
        self.assertLess(min(history["train_mse"]), history["train_mse"][0] / 2)
        np.testing.assert_allclose(model.feature_mean, np.log1p(X[:120]).mean(axis=0))
        validation_mse = float(np.mean((model.predict(X[120:]) - y[120:]) ** 2))
        self.assertAlmostEqual(validation_mse, min(history["validation_mse"]))
        with tempfile.TemporaryDirectory() as directory:
            loaded = BetaEstimator.load(model.save(Path(directory) / "model.npz"))
        np.testing.assert_array_equal(loaded.predict(X), model.predict(X))

    def test_validation_does_not_set_scaling(self):
        train = np.ones((10, 21))
        model = BetaEstimator()
        model.fit(train, np.full(10, 0.2), np.full((3, 21), 10000), np.full(3, 0.3), epochs=2)
        np.testing.assert_allclose(model.feature_mean, np.log(2))
        np.testing.assert_array_equal(model.feature_scale, np.ones(21))
        self.assertEqual(model.target_mean, 0.2)

    def test_metrics_and_empty_subgroups(self):
        self.assertAlmostEqual(mean_absolute_error([0.1, 0.3], [0.2, 0.3]), 0.05)
        self.assertAlmostEqual(root_mean_squared_error([0.1, 0.3], [0.2, 0.3]), np.sqrt(0.005))
        grouped = subgroup_metrics([0.1], [0.2], [[0, 1]])
        self.assertEqual(grouped["low_cases"]["n_outbreaks"], 1)
        self.assertIsNone(grouped["other_cases"]["mae"])
        with self.assertRaises(ValueError):
            mean_absolute_error([0.1], [float("nan")])


class TuningTests(unittest.TestCase):
    def test_candidate_evaluation_does_not_read_test_rows(self):
        dataset = generate_dataset(40, 17)
        altered = OutbreakDataset(
            dataset.counts.copy(), dataset.beta.copy(), dataset.split.copy(),
            dataset.outbreak_id.copy(), {},
        )
        test = altered.split == "test"
        altered.counts[test] = 99999
        altered.beta[test] = 99
        candidate = TrainingCandidate(epochs=3, batch_size=16, learning_rate=0.001, patience=2)
        first = evaluate_candidate(dataset, candidate, seed=17)
        second = evaluate_candidate(altered, candidate, seed=17)
        self.assertEqual(first, second)

    def test_candidates_rank_by_validation_mae(self):
        first = {
            "training": {"epochs": 10, "batch_size": 64, "learning_rate": 0.001, "patience": 3},
            "mean_validation_mae": 0.02,
            "std_validation_mae": 0.003,
        }
        second = {
            "training": {"epochs": 10, "batch_size": 32, "learning_rate": 0.002, "patience": 3},
            "mean_validation_mae": 0.01,
            "std_validation_mae": 0.004,
        }
        self.assertIs(rank_candidates([first, second])[0], second)


class IntegrationTests(unittest.TestCase):
    def test_small_experiment_writes_model_and_paired_test_predictions(self):
        settings = load_settings(ROOT / "configs" / "default.json")
        settings["num_outbreaks"] = 40
        settings["training"]["epochs"] = 3
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = run_seed(settings, validate_settings(settings), 3346, output, make_plots=False)
            dataset = load_dataset(output / "dataset.csv")
            model = BetaEstimator.load(output / "model.npz")
            test_beta = dataset.beta[dataset.split == "test"]
            expected_mae = mean_absolute_error(test_beta, model.predict(dataset.counts[dataset.split == "test"]))
            self.assertAlmostEqual(result["conditions"]["standard"]["neural_network"]["mae"], expected_mae)
            self.assertEqual(result["conditions"]["standard"]["neural_network"]["n_outbreaks"], 6)
            self.assertEqual(result["conditions"]["reduced_reporting"]["actual_reporting_probability"], 0.5)
            self.assertTrue((output / "predictions.csv").is_file())
            json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(aggregate_results([result])["standard"]["neural_network"]["mae"]["std"], 0)


if __name__ == "__main__":
    unittest.main()
