# Alan Lu Neural Network and Integration Work Log

**Updated:** December 5, 2026
**Status:** Validation-selected candidate evaluated; team review pending

This log records the neural-network and integration work prepared for Alan Lu's component. Alan should review the implementation and evidence before using this as an individual contribution record.

## Completed work

1. Reviewed the Group 28 proposal and confirmed Alan's responsibility for neural-network development and integration.
2. Verified the initial 21-input, 32-hidden-unit, one-output NumPy network, train-only preprocessing, Adam backpropagation, early stopping, and model persistence.
3. Ran the initial three-seed baseline on seeds 3346 to 3348. The network achieved mean standard-condition MAE 0.01436 versus 0.01800 for SIR fitting, a 20.2% improvement.
4. Added `tune.py`, which fits on training rows and ranks candidates using validation MAE without accessing test feature values or beta targets.
5. Added two shared tests: one replaces all test counts and labels to prove candidate results do not change, and one verifies validation-MAE ranking.
6. Ran a nine-candidate grid across tuning seeds 3346 to 3348. Learning rate 0.002 and batch size 32 ranked first with mean validation MAE 0.014363.
7. Froze the selected settings and confirmation seeds 4346 to 4348 in `configs/alan_candidate.json` before reading their test results.
8. Ran the confirmation experiment. The selected network achieved mean standard-condition MAE 0.01443 versus 0.01784 for SIR fitting, a 19.1% improvement. The 10% goal was met on all three confirmation seeds.
9. Confirmed all 12 automated tests pass and generated models, histories, metrics, predictions, settings, and figures for every confirmation seed.
10. Added teammate-specific handoff files in the simulator, data, baseline, visualization, and documentation folders.

## Selected settings

| Setting | Selected value |
| --- | ---: |
| Architecture | 21 inputs, 32 tanh hidden units, 1 linear output |
| Learning rate | 0.002 |
| Batch size | 32 |
| Maximum epochs | 300 |
| Early-stopping patience | 30 |
| Tuning seeds | 3346, 3347, 3348 |
| Confirmation seeds | 4346, 4347, 4348 |

The setting improvement was modest: mean validation MAE was approximately 0.8% lower than the initial learning-rate 0.001 and batch-size 64 configuration. The architecture was not changed.

## Scientific safeguards

- Candidate fitting reads only training rows, while early stopping and ranking use validation rows.
- Test feature values and beta targets are not accessed by `evaluate_candidate`; this is enforced by an automated mutation test.
- Confirmation seeds and settings were written before their test results were observed.
- The original 3346 to 3348 test results remain labeled as baseline evidence, not tuning evidence.
- Any model change after reviewing confirmation results requires a new predeclared evaluation plan.

## Confirmation findings

| Condition | Network MAE | SIR MAE | Improvement |
| --- | ---: | ---: | ---: |
| 70% standard reporting | 0.01443 +/- 0.00006 | 0.01784 +/- 0.00005 | 19.1% |
| 50% reporting sensitivity | 0.01557 +/- 0.00018 | 0.02427 +/- 0.00024 | 35.9% |

Low-case outbreaks remain the main weakness. Under standard reporting, network MAE averaged 0.01805 for outbreaks with at most 20 reports and 0.01396 for other outbreaks. None of the 4,500 confirmation predictions across both reporting conditions fell outside the simulated beta interval.

## Reproduction commands

Run from the EpiLab workspace root:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m neural_network.tune --seeds 3346 3347 3348 --selected-config configs/alan_candidate.json --selected-seeds 4346 4347 4348 --selected-output-dir artifacts/alan_candidate_final
.\venv\Scripts\python.exe run_experiment.py --config configs/alan_candidate.json
```

## Resources for the team

| Resource | Location |
| --- | --- |
| Full neural-network report | `neural_network/BASELINE_REPORT.md` |
| Tuning implementation | `neural_network/tune.py` |
| Validation evidence | `artifacts/alan_validation_tuning/results.json` |
| Frozen candidate settings | `configs/alan_candidate.json` |
| Confirmation summary | `artifacts/alan_candidate_final/summary.json` |
| Effective settings and versions | `artifacts/alan_candidate_final/run_settings.json` |
| Per-seed models and predictions | `artifacts/alan_candidate_final/seed_<seed>/` |
| Shared checks | `tests/test_pipeline.py` |

The workspace root is not a Git repository. The configuration, runner, shared
tests, validation record, requirements, and frozen confirmation artifacts are now
packaged in the `neural_network` repository on Alan's integration branch.

## Pending team decisions

- Approve or revise the fixed simulator and dataset assumptions.
- Decide whether `configs/alan_candidate.json` and its confirmation outputs will be the submitted final experiment.
- Select the final figures and captions.
- Review the low-case and reporting-mismatch limitations.
- Record each member's actual contributions and approve the final report.
