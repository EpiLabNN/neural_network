# Shared experiment settings

**Shared responsibility, coordinated through Alan Lu's integration work.** Jaden,
Hassan, and Kaining review simulation/data/baseline assumptions; all five members
agree on the final experiment settings. This directory contains settings read by
the versioned integration runner.

## What is here

[default.json](default.json) is the runnable starter configuration. The runner also
accepts another file with `--config`. Keep the same top-level keys and training /
evaluation fields as the starter file.

| Setting | Meaning and who should review it |
| --- | --- |
| `num_outbreaks`, `seeds` | Dataset size and reproducible run seeds; Hassan and the team. |
| `simulation` | Population, starting compartments, gamma, days, and reporting probability; Jaden, Hassan, and Kaining. |
| `beta_bounds` | Generated beta range and baseline search bounds; Hassan and Kaining. |
| `training` | Epochs, batch size, learning rate, and patience; Alan using training/validation evidence. |
| `evaluation` | Sensitivity reporting probability and low-case threshold; the whole team. |
| `output_dir` | Where artifacts are saved; use a distinct directory for each experiment to preserve. |

## What to do next

- [ ] Review the starter numbers in the docs repository's `PROJECT_PLAN.md` and
  record the team's decisions before final experiments.
- [ ] Use training and validation results to select training settings.
- [ ] Choose repeated random seeds and freeze the full configuration before final
  held-out evaluation. Share that exact file with every teammate.
- [ ] For a new experiment, copy the JSON to a clearly named file in this folder,
  change the intended settings, and explain the change in the project notes.
- [ ] Preserve each run's `run_settings.json`, including CLI overrides and versions,
  and send it to Nicolas for the reproducibility appendix.

## How to use it

From the EpiLab workspace root after the [shared setup](../README.md):

```powershell
.\venv\Scripts\python.exe -m neural_network.run_experiment --config neural_network/configs/default.json --num-outbreaks 200 --epochs 20 --output-dir artifacts/config-check
```

CLI overrides take precedence over the file. The saved `run_settings.json` contains
the effective settings. Running again in the same output directory overwrites
artifacts for the selected seeds.

Keep `simulation.days` at 21 for the proposed network. Sensitivity reporting must
be between zero and the training reporting probability because the runner uses
thinning. The runner uses fixed 70/15/15 splits and a 32-neuron hidden layer;
these are set in code rather than configured in this file. Coordinate changes
with the data, network, and evaluation owners.

The settings are ready for handoff when the team can identify the exact configuration
used for each result and explain each methodological choice. This copy is versioned
with Alan's neural-network and integration work so the exact settings can be shared.
