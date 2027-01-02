# Model Card: Turbofan Remaining Useful Life (RUL)

## Overview

| | |
|---|---|
| Task | Predict remaining useful life (operating cycles) of a turbofan engine from its sensor history, with a 90 % prediction interval |
| Production model | XGBoost regressor on regime-normalised rolling-window features |
| Challengers | Ridge regression baseline, two-layer LSTM |
| Companion models | Failure-mode classifier (HPC vs fan degradation), drift monitor |
| Intended users | Reliability engineers and maintenance planners |

## Data

NASA C-MAPSS turbofan degradation simulation (Saxena et al., 2008), four
subsets:

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | HPC |
| FD002 | 260 | 259 | 6 | HPC |
| FD003 | 100 | 100 | 1 | HPC, fan |
| FD004 | 249 | 248 | 6 | HPC, fan |

The target is a piecewise-linear RUL capped at 125 cycles: degradation is not
observable while an engine is healthy.

## Evaluation protocol

- Official test set, scored at each engine's **last observed cycle** (the
  standard benchmark protocol).
- Metrics: RMSE, MAE, the asymmetric PHM08 score (late predictions are
  penalised more), interval coverage and mean width.
- Intervals are calibrated with 5-fold cross-conformal prediction over
  engines.

## Results

| Subset | Model | RMSE | MAE | PHM08 | 90 % coverage | Interval width |
|---|---|---|---|---|---|---|
| FD001 | **XGBoost** | **11.59** | 8.40 | 195 | 0.94 | 37.9 |
| FD001 | LSTM | 14.19 | 10.26 | 320 | - | - |
| FD001 | Linear | 15.43 | 12.57 | 360 | 0.90 | 46.8 |
| FD002 | **XGBoost** | **12.55** | 9.06 | 689 | - | - |
| FD003 | **XGBoost** | **11.93** | 8.22 | 253 | 0.87 | 33.8 |
| FD003 | LSTM | 13.80 | 8.77 | 885 | - | - |
| FD003 | Linear | 16.37 | 13.07 | 631 | 0.89 | 45.3 |
| FD004 | **XGBoost** | **13.59** | 9.06 | 903 | - | - |

For reference, published deep-learning results on FD001 are typically in the
11-16 RMSE range.

Failure-mode diagnosis (FD003/FD004, held-out engines): 100 % agreement with
the unsupervised fault labels at 80, 50 and 20 cycles before failure.

## Limitations

- C-MAPSS is simulated data; real fleets have maintenance history, sensor
  faults and censoring that the simulation does not include.
- Failure-mode labels are recovered without supervision (clustering of
  degradation signatures) and validated against physics, not ground truth.
- Interval coverage holds on average, not for every individual engine.
- The model extrapolates poorly outside the training operating envelope; the
  drift monitor exists to detect this.

## Responsible use

Predictions support, and do not replace, qualified maintenance engineers.
Safety-critical decisions must follow the applicable airworthiness and plant
procedures.
