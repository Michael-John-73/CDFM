# Development-only sensitivity to calibration sample size

The analysis measures how reducing the number of original images used for the
logistic map affects fitted coefficients, downstream probabilities and the
verification quota. We specified the settings in `design.json` before fitting
the sensitivity models. This is a post hoc study of the primary development
data. We did not change the primary or follow-up models, hypotheses, quotas,
thresholds or decisions.

## Reproduction

From the package root, with Python 3.12 and NumPy 2.3.5 installed, run

```powershell
python -I -B -X utf8 reproduce_calibration_size.py --out ../results-calibration-size
```

The command writes to a new or empty folder. A successful run prints
`MATCH`. It computes the full sensitivity analysis and summarizes the recorded
times. The optional `--benchmark` flag also measures the local CPU on the same
schedule and writes separate `local_times.csv` and `local_timing_summary.csv`
files. Absolute wall times depend on the machine and load.

## Inputs and study population

* S includes the starting features, path and frozen GRU prediction. U adds
  seven pre-final margins. We kept the models fitted on 6,000 COCO groups
  fixed and read their parameters from `data/models.npz`.
* The calibration split in `data/development.npz` contains 1,000 separate
  COCO groups. We used its recorded seed-11 feature. We checked both fits on
  all 1,000 groups against `evidence/calibration.csv` within 1e-8.
* We evaluated on the 1,000 other COCO groups in `data/selection.npz`.
  We recomputed the seed-11 feature with the portable NumPy GRU. These
  groups previously supported primary comparator selection. They were
  disjoint from S/U fitting and calibration. They do not constitute a new
  independent test. This study accessed neither test set.
* All ten established paths and both messages stayed together within
  each group. The evaluation split contains 200 path-specific queues of 100
  requests. All 20,000 requests contribute equally to the pooled Brier loss,
  so the six short and four long paths contribute 60% and 40%, respectively.

## Design and estimands

Both methods and all sizes use the same prefix of each draw. Each of 500
permutations without replacement supplies nested subsets of 250 and 500
groups. The unique 1,000-group fit serves as a fixed reference. We separately
generated 500 group bootstrap draws with replacement. Prefixes of 250, 500
and 1,000 group draws give sensitivity to sampling variation on the same
scale at all three sizes. Repeated groups contribute both messages and all
paths each time. The bootstrap sample size counts draws, including repeats.
The runs use separate NumPy PCG64 seeds for permutations, bootstrap draws
and the timing schedule.

Each fit uses the original `refit._calibrate` two-parameter logistic map
with a positive slope. The input is the clipped logit of the raw failure
probability. The script measures the fitted intercept and slope
(`coefficient`), the calibration slope when regressing evaluation labels
on the logit of the calibrated scores (`eval_slope`), Brier losses, and
the mean calibrated probability at rank ten across the 200 queues
(`mean_cutoff`). That last probability summarizes the observed ranking
boundary and does not define a global threshold. The evaluation slope is
diagnostic and does not update forecasts. Each `changed` count compares the
membership of the top ten in every queue with the same method calibrated
on all 1,000 groups. The archived tie order is fixed. Positive monotone
calibration ordinarily preserves order. Numerical clipping or ties can
affect the computed ranking, so we explicitly checked membership.

The 5,002 rows of `fits.csv` include two full references and 5,000 repeated
fits. `summary.csv` reports medians, empirical 2.5th and 97.5th percentiles
and sample standard deviations (ddof = 1). The full reference has no sample
SD. The intervals describe sensitivity conditional on these fitted models,
calibration pool and fixed evaluation groups. They are not confidence limits
for a new source. Changes in speed or score dispersion do not establish an
optimal calibration sample size.

## Timing and numerical checks

On an AMD Ryzen 5 5600X with Windows 11, Python 3.12.0, NumPy 2.3.5 and a single BLAS
thread, we timed only `refit._calibrate` on prepared CPU vectors, including
logit conversion and iterative minimization. Measurements exclude file
access, sample extraction, image processing, network inference, base model
fitting, scoring of the evaluation groups and verification. We used a
monotonic high-resolution clock (`perf_counter_ns`). Every round included
all six method-size pairs in randomized order. They used nested prefixes of
the same random permutation. After five warm-up rounds, we retained all 100
rounds (600 timings) in `measured_times.csv`. The program validates the
schedule and reports quartiles and the median within-round ratio of the
1,000-group time to the time at each size in `timing_summary.csv`.

The replay compares the computed sensitivity summaries with
`expected_summary.csv`. Discrete counts must match exactly. The tolerance for
continuous summaries is 1e-6 to allow small platform differences in the
float32 recurrent calculations. Fresh CPU timings have no match threshold.
