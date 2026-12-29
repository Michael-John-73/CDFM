# Decoder Margins Predict MBRS Failures and Guide Audits Under Repeated JPEG Recompression

This guide covers only the aggregate files in the evidence directory. The package root also contains de-identified measurements, model weights, and code for computing request-level forecasts. See ../README.md for those calculations. We summarized our access-log checks in `pre_final_access_records` in `bit_errors.csv`. Both verification routes use archived data and run without the private logs.

## Running the checks

Extract all files to a single directory. In that directory, run the following command with Python 3.10 or later. The verification code uses the standard library. It runs without a GPU or network access.

```text
python recompute.py
```

The script checks SHA-256 digests, reproduces the 32 paired estimates with their individual t and paired block-bootstrap intervals, checks the Wilson lower bounds from pilot counts and reconciles the tabulated diagnostics and quota totals. A failed check raises an exception. A matching checksum validates the copy against the enclosed file list.

## Scope and units

The test contains 40 blocks of 50 image groups per source, with two payloads per group. Every block contributes 100 requests on each of 20 paths. O and L are the established short and long panels. OP and LP denote the held-out short and long panels. OI denotes Open Images. The binary event is one or more incorrect bits in a 256-bit message. Each request contributes one final label.

- `block_effects.csv` and `contrasts.csv` contain 40 paired block values per contrast and the 32 summaries. Dividing each scaled numerator by its denominator gives a gain in the reported units. The analysis required a reduction greater than 0.005 in mean binary Brier loss or more than five additional failures detected per 1,000 requests. Each hypothesis required every component lower bound to clear its margin.
- H9, H10, H11a and H11b identify the prediction, audit yield, external replication and held-out audit hypotheses, respectively. They include 24 confirmatory contrasts. H11c identifies the eight descriptive probability comparisons on held-out paths. The column `verdict` records the decision under the fixed test sequence. The unadjusted comparison with a margin in `raw_verdict` cannot activate an excluded test.
- `selection.csv`, `power.csv` and `screening.csv` summarize comparator selection, design simulations and source screening. The Wilson check starts from the simulated counts. Missing files and prior exposure can overlap and are only two of the exclusion reasons.
- `state_replacement.csv` gives the sample size, means, sample variances and bounds for the earlier, separate experiment on 4,640 groups. FV and CV compare free rollout and the single-state control with the observed state.
- `quota.csv`, `transitions.csv` and `policy_details.csv` give fixed-quota counts and paired descriptive results. `policy_sensitivity.csv` and `overlap.csv` add quota variants and selection overlap. `top5`, `top10` and `top20` select that many per path and block. `mixed10` selects 200 across all 2,000 requests within the block. All sources and policies have the same total quota for each setting. Only the prespecified contrasts at ten per path entered the audit tests.
- `persistent` means a whole-message failure at both the pre-final and final steps. `new` means pre-final success followed by final failure. These two states do not identify the first erroneous step or the positions of erroneous bits. `selected_both` counts any request checked by both U and the comparator. `caught_both` counts only final failures among those requests. U-only and comparator-only counts describe membership in selected sets.
- `bit_errors.csv` gives BER and transition denominators. Each unique start contributes once to the starting failure count. Final bit counts include each request. The equality check compares the raw bit-change fraction with the reference-based pre-final BER. `checked_end_prefix_pairs` counts matched endpoint and pre-final error counts when a path is the immediate prefix of another. `pre_final_access_records` counts requests with matching prefix and observation depth.
- `panel_scores.csv`, `path_scores.csv` and `reliability.csv` give score and calibration diagnostics. Bin 0 covers [0,0.1), and bin 9 includes 1. A blank mean or rate denotes an empty bin. Squared-error sums are grouped by the calibrated probability bin, including the sums of raw squared errors. The test intercept and slope are archived diagnostic fits. The public code checks their associated aggregates. Re-estimating the fits from scratch requires unbinned records.
- `METHODS.md`, `feature_schema.json` and `calibration.csv` document the calculation, feature order, example tie keys and frozen calibration coefficients.

## Model labels

S is the matched start-only model. U adds seven pre-final decoder margins. DIRECT_REFIT is the refitted recurrent control. B3_MEAN averages five frozen recurrent predictions before calibration. PRE_MIN and PRE_7 use the path plus the minimum margin or seven margins. PRE_29 adds all 29 pre-final state values to S. BIT_DIFF uses the fraction of changed bit decisions. SHUFFLE cyclically reassigns the seven margins to other groups.

## Limits of the evidence

These aggregates support numerical checks of the reported results. Reconstructing request-level ranks, rechecking labels or fitting the predictors requires additional material. We exclude source and watermarked images, group and request identifiers, private payload seeds, reference messages, request-level model predictions, trained model weights and local paths. Block labels index groups of 50 source images. The numerical checks do not constitute an independent test on new images.

## Additional analyses

The same command verifies the development ablation in ABLATION.md and the descriptive paired contrasts and queue reallocations in STRESS.md. The ablation uses development groups. The other checks summarize repeated use of the same test requests. These scripts aggregate the supplied counts and loss sums. They do not refit the models or rescore private files. D denotes BIT_DIFF. The minimum-only path model PRE_MIN differs from S_min, which retains all start features in the development ablation.
