# Frozen confirmation artifacts

This directory is the evidence bundle generated from `configs/alan_candidate.json`
after validation-only tuning. It contains confirmation seeds 4346, 4347, and 4348.
The selection record is preserved separately at
`artifacts/alan_validation_tuning/results.json`.

Each seed directory contains the generated dataset and metadata, trained `.npz`
model, training history, held-out predictions and metrics, and figures for standard
and reduced reporting. `summary.json` aggregates the three confirmation runs, while
`run_settings.json` records the effective settings, package versions, and evaluation
protocol.

These are frozen results, not editable source data. To reproduce them from an EpiLab
workspace containing all sibling component repositories, run:

```powershell
.\venv\Scripts\python.exe -m neural_network.run_experiment --config neural_network/configs/alan_candidate.json --output-dir neural_network/artifacts/alan_candidate_final
```
