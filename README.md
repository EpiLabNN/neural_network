# Neural network and integration

**Coordinator: Alan Lu.** This directory learns beta from 21 days of reported
new infections. Alan also coordinates the root experiment runner and checks that
all components work together. The selected network, validation record, confirmation
evidence, shared checks, and reproducibility inputs are now versioned together.

## Files and interface

| File or interface | Purpose |
| --- | --- |
| `model.py` | NumPy network, preprocessing, backpropagation, Adam, and persistence |
| `run_experiment.py` | Versioned end-to-end runner that connects all sibling components |
| `configs/` | Starter and validation-selected experiment settings |
| `artifacts/alan_validation_tuning/results.json` | Validation-only candidate ranking and selection record |
| `artifacts/alan_candidate_final/` | Frozen three-seed confirmation evidence and trained models |
| `tests/test_pipeline.py` | Portable scientific and integration test suite |
| `requirements.txt` | Shared Python runtime dependencies |
| `__init__.py` | Exposes `BetaEstimator` for other components |
| `BetaEstimator(input_size=21, hidden_size=32, seed=3346)` | Creates the proposed model |
| `fit(X_train, y_train, X_validation, y_validation, ...)` | Trains and restores the best validation-MSE weights |
| `predict(X)` | Converts shape `(n_outbreaks, 21)` counts into beta estimates |
| `save(path)` / `BetaEstimator.load(path)` | Saves/restores weights and preprocessing in `.npz` |

The architecture is 21 inputs -> 32 tanh hidden neurons -> one linear output.
Features use `log1p` and training-only standardization; targets use training-only
standardization too. Predictions are returned in beta per day and are unbounded,
so inspect negative or out-of-range estimates rather than silently hiding them.

## What Alan should do next

- [ ] Review forward propagation, gradients, and Adam updates; be ready to explain
  how supervised backpropagation estimates beta from noisy observations.
- [ ] Confirm the saved preprocessing statistics come only from training outbreaks.
  Keep the test split out of normalization, early stopping, and setting selection.
- [ ] Compare learning rate, batch size, epoch limit, and patience using training
  and validation evidence. Record the choice and freeze it before final testing.
- [ ] Keep the proposed 21/32/1 architecture unless the team explicitly records
  and justifies a change. Defaults currently use Adam at 0.001 and batch size 64.
- [ ] Check that training reduces loss, validation selects saved weights, and
  save/load gives identical predictions. Investigate implausible beta estimates.
- [ ] Coordinate shared interfaces and [configuration](../configs/README.md), then
  run the agreed full experiment across repeated seeds with both methods.
- [ ] Review 50% reporting and low-case errors with the team. The current sensitivity
  test uses the original model without retraining or recalibrating it.
- [ ] Give Nicolas the chosen settings, learning curves, model artifact, limitations,
  and explanation of results. Package root setup files, runner, configs, and tests
  alongside the seven component repositories for the final handoff.

## Inputs, outputs, and handoffs

Hassan's [data component](../data/README.md) supplies counts, beta targets, and
fixed split labels. Training and validation are passed separately to `fit`; its
history has `train_mse` and `validation_mse` lists in squared beta units.
`best_epoch` records the selected epoch, using one-based numbering.

The versioned [run_experiment.py](run_experiment.py) connects this model with
Kaining's [baseline](../baseline/README.md), shared
[evaluation](../evaluation/README.md), and Nicolas's
[plots](../visualization/README.md). It saves `model.npz`, `history.json`, predictions,
metrics, settings, and figures under the chosen output directory. Preserve input
shapes and per-day output units, or coordinate any interface change with dependents.
The workspace-root `run_experiment.py` remains a compatibility entry point.
If the workspace-level `configs/` directory is unavailable, the runner falls
back to the versioned settings in this repository.

## Run and check

Keep all component directories together and run from the **EpiLab workspace root**.
Follow the [main README](../README.md) to install dependencies first.

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m unittest discover -s neural_network/tests -v
.\venv\Scripts\python.exe -m pip install -r neural_network/requirements.txt
.\venv\Scripts\python.exe run_experiment.py --num-outbreaks 200 --epochs 20 --output-dir artifacts/network_review
.\venv\Scripts\python.exe -m neural_network.run_experiment --num-outbreaks 200 --epochs 20 --output-dir artifacts/network_review
```

After settings are frozen, use the agreed seeds for the full run; for example:

```powershell
.\venv\Scripts\python.exe run_experiment.py --seeds 3346 3347 3348 --output-dir artifacts/repeated
```

Alan's handoff should include the validation-based settings rationale, a loadable
model with its preprocessing, and the exact settings/seeds needed to reproduce
the shared results. The 10% MAE improvement is a goal to assess, not an assumption;
report negative findings too. See the [project plan](../docs/PROJECT_PLAN.md).
