# EpiLab Neural Network Validation and Integration Report

**Author:** Alan Lu
**Course:** CS3346A, Group 28
**Date:** December 5, 2026
**Status:** Validation-selected candidate with confirmation evidence

## Executive summary

EpiLab estimates the daily epidemic transmission parameter beta from 21 days of partially reported new infections. The neural-network component uses the proposed 21-input, 32-hidden-unit, one-output architecture and is integrated with the shared stochastic SIR simulator, synthetic dataset generator, classical SIR fitting method, evaluation metrics, and visualizations.

Nine training configurations were compared using training and validation rows only. The selected candidate retained the proposed architecture and used a learning rate of 0.002, batch size of 32, maximum of 300 epochs, and early-stopping patience of 30. Its mean validation MAE was **0.01436 per day**, approximately 0.8% lower than the initial learning-rate 0.001 and batch-size 64 settings on the same tuning seeds.

The settings and new confirmation seeds were frozen before test evaluation. Across confirmation seeds 4346, 4347, and 4348, the network achieved a mean held-out beta MAE of **0.01443 per day**, compared with **0.01784 per day** for classical SIR fitting. This is a **19.1% lower MAE**, exceeding the project's tentative 10% goal on every confirmation seed. Under the 50% reporting sensitivity condition, the network achieved an MAE of **0.01557 per day**, compared with **0.02427 per day** for SIR fitting, an improvement of **35.9%**. Low-case outbreaks remain the primary weakness and require explicit discussion in the final report.

## Project scope and Alan Lu's responsibilities

The project proposal assigns Alan Lu responsibility for neural-network development and integration. This includes reviewing and validating the model, coordinating its interfaces with the dataset and evaluation components, selecting training settings using validation evidence, saving reproducible model artifacts, and supporting the final experiment and report.

The minimum project scope is limited to estimating beta from simulated, partially reported outbreaks. Disease diagnosis, real-time forecasting, policy recommendations, and the optional historical COVID-19 case study are outside this baseline.

## Neural network method

### Inputs and output

Each input is a vector of 21 nonnegative daily reported-infection counts. The model returns one continuous estimate of beta in units of inverse days. The implementation rejects inputs with the wrong shape, negative values, or non-finite values.

Counts are transformed with `log1p` to reduce the scale difference between small and large outbreaks. Each transformed feature is then standardized using only the training split's mean and standard deviation. Beta targets are also standardized using training-only statistics during optimization and converted back to beta per day for prediction. Validation and test labels do not influence the preprocessing statistics.

### Architecture and optimization

The feedforward network has one hidden layer:

1. 21 standardized input features.
2. 32 hidden units with the hyperbolic tangent activation function.
3. One linear output representing estimated beta.

The model minimizes mean squared error through supervised backpropagation. Minibatch Adam updates the weights and biases. The output is deliberately unbounded, so predictions can fall outside the simulated beta interval and must be inspected rather than silently clipped.

| Training setting | Initial baseline | Validation-selected candidate |
| --- | ---: | ---: |
| Maximum epochs | 300 | 300 |
| Batch size | 64 | 32 |
| Learning rate | 0.001 | 0.002 |
| Early-stopping patience | 30 epochs | 30 epochs |
| Hidden units | 32 | 32 |
| Weight and shuffle seed | Dataset run seed | Dataset run seed |

After each epoch, the implementation evaluates mean squared error on the validation split. It preserves the weights from the lowest validation loss and stops after 30 consecutive epochs without improvement. Saved `.npz` files contain the selected weights, preprocessing statistics, architecture metadata, seed, best epoch, and training history without using pickle deserialization.

## Integration and evaluation protocol

Each run generates 5,000 independent stochastic SIR outbreaks. Beta is sampled uniformly from 0.08 to 0.45 per day. The population is 100,000, with 10 people initially infected, no one initially recovered, and a recovery rate of 0.1 per day. Each outbreak lasts 21 days, and each new infection is reported independently with probability 0.70.

Outbreaks are assigned to 70% training, 15% validation, and 15% test splits. This produces 3,500 training outbreaks, 750 validation outbreaks, and 750 held-out test outbreaks per seed. The same test outbreaks are supplied to the network and the classical SIR fitting method so the comparison is paired.

The primary metric is mean absolute error in beta per day. Root mean squared error and warmed batch inference time per outbreak are also recorded. The low-case subgroup contains outbreaks with at most 20 total reported cases.

The sensitivity condition independently thins the same held-out reports from a 70% to a marginal 50% reporting probability. Neither estimator is retrained or recalibrated: both retain the original 70% reporting assumption. The condition therefore measures robustness to a reporting-assumption mismatch, not performance after training specifically for 50% reporting.

The comparison method is a bounded, one-parameter least-squares SIR fit. It selects the beta value whose deterministic expected reported infections best match the 21 observed counts while using the known simulation assumptions. This is a mean-field approximation to the stochastic outbreaks.

## Baseline results

### Aggregate results across three seeds

The table reports means and population standard deviations across seeds 3346, 3347, and 3348. Each seed contributes 750 held-out outbreaks.

| Reporting condition | Method | MAE per day | RMSE per day | Inference ms per outbreak |
| --- | --- | ---: | ---: | ---: |
| 70% standard | Neural network | **0.01436 +/- 0.00019** | **0.01941 +/- 0.00076** | **0.00096 +/- 0.00009** |
| 70% standard | SIR fitting | 0.01800 +/- 0.00084 | 0.02358 +/- 0.00127 | 0.55253 +/- 0.05728 |
| 50% sensitivity | Neural network | **0.01577 +/- 0.00065** | **0.02152 +/- 0.00125** | **0.00094 +/- 0.00005** |
| 50% sensitivity | SIR fitting | 0.02434 +/- 0.00086 | 0.03119 +/- 0.00142 | 0.60466 +/- 0.02623 |

The neural network reduced mean absolute error by **20.2%** under the standard condition and **35.2%** under reduced reporting. Its warmed batch prediction time was also substantially lower than iterative SIR fitting. These timings exclude model loading, imports, training, and file input/output, and they should be interpreted only for the recorded hardware and batch evaluation protocol.

### Results by seed

| Seed | Best epoch | Epochs run | Network MAE | SIR MAE | Network improvement |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3346 | 113 | 143 | 0.01433 | 0.01824 | 21.4% |
| 3347 | 134 | 164 | 0.01460 | 0.01888 | 22.7% |
| 3348 | 117 | 147 | 0.01414 | 0.01687 | 16.2% |

All three standard-condition runs exceeded the tentative 10% improvement target. The best validation epochs occurred between epochs 113 and 134. Training continued for exactly the 30-epoch patience window after each best checkpoint, confirming that the early-stopping rule selected and restored an earlier model rather than the final epoch's weights.

### Low-case outbreaks and prediction range

Under standard 70% reporting, the network's mean absolute error averaged **0.01920** for low-case outbreaks and **0.01381** for other outbreaks. The low-case error was therefore approximately **39.1% higher**. SIR fitting showed the same direction of difficulty, with mean errors of 0.02161 for low-case outbreaks and 0.01759 for other outbreaks.

Under reduced reporting, the network's mean error averaged 0.01945 for low-case outbreaks and 0.01516 for other outbreaks, a 28.3% difference. These findings support the proposal's concern that beta is harder to identify when few infections are observed.

The network output is unbounded, but its observed range was generally consistent with the simulated beta interval. Among 2,250 standard test predictions, one estimate exceeded the upper bound of 0.45, reaching approximately 0.45497; none fell below 0.08. No reduced-reporting prediction fell outside the interval. The largest individual absolute errors were approximately 0.118 under standard reporting and 0.132 under reduced reporting.

## Validation-only tuning and confirmation results

### Candidate selection

The tuning study compared learning rates 0.0005, 0.001, and 0.002 with batch sizes 32, 64, and 128. Every candidate used a maximum of 300 epochs and patience of 30. For each candidate, the network trained on 3,500 outbreaks and was ranked by mean validation MAE across seeds 3346, 3347, and 3348. The tuning function does not access test count values or beta targets; an automated test confirms this by replacing every test count and target and obtaining identical candidate results.

| Rank | Learning rate | Batch size | Mean validation MAE | Population SD |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.002** | **32** | **0.014363** | 0.000315 |
| 2 | 0.002 | 128 | 0.014393 | 0.000354 |
| 3 | 0.001 | 32 | 0.014412 | 0.000395 |
| 4 | 0.002 | 64 | 0.014434 | 0.000341 |
| 5 | 0.001 | 128 | 0.014452 | 0.000349 |
| 6 | 0.0005 | 64 | 0.014461 | 0.000317 |
| 7 | 0.0005 | 32 | 0.014476 | 0.000374 |
| 8 | 0.001 | 64 | 0.014481 | 0.000341 |
| 9 | 0.0005 | 128 | 0.014514 | 0.000307 |

The absolute differences between candidates are small. The selected candidate improved mean validation MAE by approximately 0.8% relative to the initial setting, so the evidence supports a modest optimization improvement rather than a change in the underlying model capability.

### Confirmation evaluation on frozen seeds

Seeds 4346, 4347, and 4348 were written to `configs/alan_candidate.json` before the confirmation test was run. Each seed again generated 5,000 outbreaks with 750 held-out test cases.

| Reporting condition | Method | MAE per day | RMSE per day | MAE improvement |
| --- | --- | ---: | ---: | ---: |
| 70% standard | Neural network | **0.01443 +/- 0.00006** | **0.01925 +/- 0.00019** | **19.1%** |
| 70% standard | SIR fitting | 0.01784 +/- 0.00005 | 0.02338 +/- 0.00012 | -- |
| 50% sensitivity | Neural network | **0.01557 +/- 0.00018** | **0.02096 +/- 0.00027** | **35.9%** |
| 50% sensitivity | SIR fitting | 0.02427 +/- 0.00024 | 0.03108 +/- 0.00027 | -- |

| Seed | Best epoch | Epochs run | Network MAE | SIR MAE | Network improvement |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4346 | 66 | 96 | 0.01449 | 0.01783 | 18.7% |
| 4347 | 42 | 72 | 0.01435 | 0.01778 | 19.3% |
| 4348 | 92 | 122 | 0.01447 | 0.01790 | 19.2% |

For the standard confirmation condition, low-case network MAE averaged 0.01805, compared with 0.01396 for other outbreaks, a 29.3% increase. Under reduced reporting, low-case MAE averaged 0.01876, compared with 0.01492 for other outbreaks, a 25.7% increase. None of the 4,500 network predictions across both confirmation conditions fell outside the simulated interval from 0.08 to 0.45.

## Verification evidence

The complete automated suite passed **12 of 12 tests**. The checks cover:

- reproducible simulation and dataset generation;
- SIR population conservation and reporting bounds;
- exact 70/15/15 split sizes and dataset round trips;
- network learning and train-only preprocessing statistics;
- restoration of the lowest-validation-loss weights;
- identical predictions before and after model saving and loading;
- validation-only candidate evaluation that remains unchanged when test rows are replaced;
- deterministic ranking of training candidates by validation MAE;
- deterministic baseline recovery under noiseless expected reports; and
- end-to-end creation of datasets, models, metrics, predictions, and sensitivity results.

The seed 3346 learning curve shows a rapid initial reduction in both training and validation error followed by slower improvement. The curves remain close, with no large sustained gap suggesting severe overfitting in this run. The held-out parity plot also shows both estimators tracking the identity line, with visibly larger scatter for some low-beta and low-count outbreaks.

## Limitations

The model is trained and evaluated entirely on synthetic outbreaks generated under fixed assumptions. Its performance therefore establishes recovery of beta within this simulator, not validity for real epidemics. Changes in population structure, recovery rate, initial infections, reporting behavior, observation length, or the beta distribution could reduce accuracy.

The network sees training data drawn from the same simulator and parameter range as the held-out data. The classical method also receives the correct simulator assumptions and beta search bounds. This creates a controlled comparison but does not test either method under broad model misspecification.

Low-case outbreaks contain less information about transmission and produce higher errors. The linear output can also generate implausible values outside the training range, although only one slight upper-bound violation occurred in the standard baseline runs. Clipping predictions after observing test outcomes would bias the comparison; any constrained-output alternative should be selected through validation evidence and documented as a separate model choice.

The original seeds 3346 to 3348 remain baseline evidence because their test results were inspected before tuning. Hyperparameters were subsequently selected using only their training and validation rows. Confirmation seeds 4346 to 4348 and the selected settings were frozen before their test results were observed. Any further model change would make the current confirmation results exploratory and would require a new predeclared evaluation plan.

The inference timings are warmed batch averages on one computer and are not single-outbreak latency measurements. They exclude setup and loading costs, so they support a relative implementation comparison rather than a general hardware-independent claim.

## Remaining work for the neural network component

1. Ask the team to review and approve `configs/alan_candidate.json`, including the simulation assumptions, low-case threshold, and confirmation seeds.
2. Review large confirmation errors and cases in which SIR fitting performs better, without changing the frozen model based on test outcomes.
3. Decide with the team whether the confirmation run will serve as the submitted final evidence or remain a candidate run pending another predeclared protocol.
4. Give the documentation coordinator the selected figures, exact result tables, settings, model artifacts, limitations, and work log.
5. Package the root runner, configuration, tests, tuning evidence, and component repositories because the workspace root is not itself a Git repository.
6. Record Alan Lu's actual code, review, experiment, and integration contributions before submission rather than treating component coordination as proof of individual work.

## Reproducibility

Run the following commands from the EpiLab workspace root:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe run_experiment.py --seeds 3346 3347 3348 --output-dir artifacts/alan_repeated_baseline
.\venv\Scripts\python.exe -m neural_network.tune --seeds 3346 3347 3348 --selected-config configs/alan_candidate.json --selected-seeds 4346 4347 4348 --selected-output-dir artifacts/alan_candidate_final
.\venv\Scripts\python.exe run_experiment.py --config configs/alan_candidate.json
```

The recorded environment used Python 3.14.7, NumPy 2.5.4, SciPy 1.18.1, and Matplotlib 3.11.2. Tuning evidence is saved in `artifacts/alan_validation_tuning/results.json`. The confirmation settings and software versions are saved in `artifacts/alan_candidate_final/run_settings.json`. Aggregate metrics are in `summary.json`; each seed directory contains the dataset and metadata, selected `model.npz`, training history, metrics, paired predictions, and figures.

## Evidence locations

- [Neural network implementation](model.py)
- [Neural network component guide](README.md)
- [Experiment runner](../run_experiment.py)
- [Baseline configuration](../configs/default.json)
- [Validation-selected candidate configuration](../configs/alan_candidate.json)
- [Automated tests](../tests/test_pipeline.py)
- [Validation-only tuning evidence](../artifacts/alan_validation_tuning/results.json)
- [Three-seed aggregate results](../artifacts/alan_repeated_baseline/summary.json)
- [Recorded run settings](../artifacts/alan_repeated_baseline/run_settings.json)
- [Confirmation aggregate results](../artifacts/alan_candidate_final/summary.json)
- [Confirmation run settings](../artifacts/alan_candidate_final/run_settings.json)
- [Project proposal](../docs/Project%20Proposal%20%2328%20%281%29.pdf)
