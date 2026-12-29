# Decoder Margins Predict MBRS Failures and Guide Audits Under Repeated JPEG Recompression

## Complete offline analysis

Extract the archive. In Python 3.12, install the dependencies once and run the following commands from the extracted root. Choose a new output directory outside the package.

~~~powershell
python -m pip install -r requirements-followup.txt
python -I -B -X utf8 reproduce_all.py --out ../results
~~~

The driver checks the archive hashes and restores the original queue order of all six aligned follow-up arrays in each source. It runs the primary analysis, the independent study, sample-size planning, calibration sensitivity, post hoc checks, plots and cross-checks. A successful run writes `../results/summary.json` with `status` equal to `PASS`. The default primary engine is portable. The optional CUDA engine also needs the compatible PyTorch environment described below.

The aligned records describe the same 160,000 primary requests and 400,000 follow-up requests already supplied in queue order. They add no new test observations. The archive supports numerical reproduction from measured features, frozen weights and recorded outcomes. It omits original photos, identifiers, payload bit strings, keys and private access logs.

## Post hoc checks

Run these separately from the archive root with unused output filenames, or read the two JSON files produced by the complete analysis.

~~~powershell
python -I -B -X utf8 MBRS_posthoc_reproduction/run.py --json ../posthoc.json
python -I -B -X utf8 MBRS_posthoc_reproduction/verify_article.py --json ../article.json
~~~

The first program compares direct sorting by the minimum unsigned decoder margin with the fitted path-plus-minimum model in Table 3, recomputes the D → S control and evaluates 100 queue reassignments per source. Table 9 adds the minimum margin to the starting model, which includes additional predictors. The second program reconstructs Table 6(a–c), including D → S and D → d₀, and all source-specific estimates and individual paired intervals in Table 13. It also checks group coverage, overlap, rounding sensitivity and worked examples. The comparisons with D → S and D → d₀ and the path-level intervals are exploratory. They do not enter the fixed-sequence decisions.

## Primary analysis

The primary confirmatory results summarize the established and held-out path panels. The Brier loss claim applies to the established panels, and the fixed-quota yield claim applies to the established and held-out panels.

This archive provides Python code, frozen recurrent weights and de-identified measurements for the primary and independent fixed-quota studies. Extract the entire ZIP and run the commands below from its root. The analyses run offline and write results to new or empty directories.

The portable calculation uses Python 3.12 and NumPy 2.3.5. The tested dependency is pinned in requirements.txt. If NumPy is absent, install it in the same Python environment before running the calculation.

```powershell
python -I -B -X utf8 reproduce.py --engine portable --out ../results-portable
```

The PowerShell entry points are `./Run-Reproduction.ps1 -Engine portable` and `./Run-Reproduction.ps1 -Engine cuda`. The wrapper creates a new timestamped output folder alongside the extracted directory. The optional `-Python` parameter selects the interpreter.

The strict GPU calculation also uses PyTorch 2.7.1 with CUDA 12.8. Our test device was an NVIDIA GeForce RTX 5080. This mode requires a compatible PyTorch installation and device.

```powershell
python -I -B -X utf8 reproduce.py --engine cuda --out ../results-cuda
```

A successful run prints MATCH and writes report.json. It checks all 32 contrasts, including 24 confirmatory and eight descriptive contrasts. The strict GPU path recomputes every recurrent scalar used for the main test from the six sets of weights. It checks the recomputed outputs against the archived intermediate values without substituting them. A numerical mismatch stops strict validation. The original model fitting and the recurrent paths used different numerical precisions. Other hardware and PyTorch builds may produce different last digits.

The portable run has two outputs.

1. The fresh subfolder contains a calculation from GRU weights in NumPy, including a new fit of the logistic models, new calibration, all test scores, rankings, contrasts and decisions. No archived test forecasts enter these calculations. Floating-point changes can reorder nearly tied requests.
2. The top-level results use the archived raw recurrent outputs as measured covariates to preserve the original rounding. The five logistic models are fitted again, and the analysis recalculates the score maps, except for the separate refitted GRU control whose recorded calibration pair is retained in this branch. The code recomputes all calibrated forecasts, ranks and selections. It reports the differences from the fresh calculation in report.json under fresh_comparison. MATCH applies to the primary results. The file separately reports how many fresh decisions agree. An exact match of all fresh NumPy ranks is not assumed.

The CUDA run uses the fresh calculation as its primary result. Its predictions and worked queue are in fresh, and all checked summaries are at the output root.

## Figure 5 typography

The complete run plots the recalculated contrasts in Matplotlib. For the original vector layout, the optional command below reads the regenerated CSV and needs ReportLab and the system Arial regular and bold fonts. On other systems, pass `--font-dir` with the directory containing `arial.ttf` and `arialbd.ttf`. Font versions can affect PDF rendering.

~~~powershell
python -m pip install -r requirements-figure5.txt
python -I -B -X utf8 plot_followup.py --contrasts ../results/followup/contrasts.csv --output ../results/figure5.pdf
~~~

## Calculation with no archived result tables

The following independent route does not read the evidence directory, rank checks, stored recurrent predictions or logistic parameters. It generates the models and the 32 paired comparisons from numerical inputs. It is also useful on a different machine when testing arithmetic differences. It does not certify a match by itself.

```powershell
python -I -B -X utf8 core.py --engine cuda --out ../results-independent
```

The option `--engine numpy` runs this calculation on the CPU. Adding `--predict-only` skips opening outcomes.npz. In that mode the files required under data are design.json, models.npz (the program reads only the GRU keys), development.npz (start and previous states, fitting and calibration events and calibration changed-bit counts), test_inputs.npz and order.npz. The core code consists of core.py, effects.py, gru.py, predict.py and refit.py. The optional outcomes.npz contains bit error counts for paired evaluation. This calculation in core.py reads no archived S or U test scores, per-request ranks or selected lists. The separate post hoc checks use reference ranks and measured forecasts to validate recomputed results.

## Which models are fitted again?

The selection and main-test calculations have different inputs. For the 1,000-group COCO selection split, selection.py scores eight start-only and three lightweight candidates. It uses stored calibration maps and the stored PRE_MIN and PRE_7 coefficients. It refits START7 and B1 and recomputes the recurrent outputs. It selects four comparators by metric before checking the reference table. This step reproduces the selection from measured inputs and partly stored coefficients.

For the main test, core.py uses the six frozen GRUs. It refits the five downstream logistic models and estimates the calibration maps from disjoint development groups. It does not read stored test forecasts or the outcome file when scoring. The separate portable replay is described above. Planning starts at the 40-by-16 pilot matrix. The proxy folds excluded a path and its extensions from fitting, calibration and comparator selection. The five GRUs trained in the earlier study stayed fixed.

## What can be inferred from paired paths?

For each forecast, S and U use the permitted inputs for that request only. Neither uses bit-change counts or observations from another path. A short endpoint can be the penultimate image of more than one longer path. The 80,000 paired checks cover 56,000 distinct endpoint requests on seven paths. All primary starting payloads decoded correctly, so in the primary study the bit-change count of a longer path equals the error count at its penultimate step. Joining the paths retrospectively can therefore reveal shorter-path outcomes, including 20,674 failures. Withholding the outcome file does not make all outcomes impossible to infer. The code never uses such a join to score S or U.

The following optional check recomputes S and U one path at a time with the seed-11 GRU weights, fresh downstream fits, starting states, planned path and tie priorities. Only U adds the seven quantiles of that path's unsigned pre-final margins. It never loads bitdiff or the test outcome file. It reads the corresponding fresh predictions for comparison after scoring. On our test machine, we reproduced all 160,000 ranks for each policy. A different numerical implementation may give a different last digit.

~~~powershell
python -I -B -X utf8 check_path_inputs.py ../results-portable --engine numpy
python -I -B -X utf8 check_path_inputs.py ../results-cuda --engine cuda
~~~

Run the line corresponding to the completed calculation. To check core.py output directly, use its output directory and the same engine as that run.

## Which requests entered through ties?

After evaluation, reproduce.py writes boundary_checks.json and the same fields under boundaries in report.json. The endpoint_prefix section gives the pair and distinct-endpoint counts. The queues section counts ties across ranks 10 and 11. D had such ties in 699 of 800 COCO queues and 664 of 800 Open Images queues. All 327 and 364 newly failed messages caught by D, respectively, entered through zero-change ties resolved by the fixed priority. Neither S nor U tied across this cutoff. New means success at the penultimate step followed by failure at the final step. The diagnostics have no effect on fitting, selection or testing.

To audit completed predictions separately, run the following command. Use ../results-cuda for the CUDA result.

~~~powershell
python -I -B -X utf8 audit_boundaries.py ../results-portable
~~~

## Interpreting verification

MATCH covers the calculations from the supplied measurements. We compared the pre-final state hashes and access logs with our private prediction records. The published measurements allow checks of 80,000 endpoint–prefix pairs and 160,000 bit-change fractions. The original access records and identifiers remain private. For this reason the regenerated bit_errors.csv omits the archive-only pre_final_access_records field. The report identifies that exclusion explicitly.

Under fresh_comparison in report.json, different_ranks counts changes at any rank. different_selection_flags counts entries into or exits from the top ten. reordered_selected counts requests that stayed in the top ten but changed position. The list selected_reorders identifies those cases with one-based block and input positions. In our portable run 78 ranks differed, including an exchange of ranks 8 and 9 within one selected set. Membership and all 32 contrast classifications agreed. Results on other computers may differ. DATA.md lists the separate tolerances for the main tables and comparator selection.

## Inspecting one complete queue

The first COCO block on CB contains the 100 requests from Table 11. The file worked_queue.csv gives input order, the 56 feature columns, tie priority, raw and calibrated probabilities, ranks and selection flags. S uses x1 through x49. U uses x1 through x56. The separate file worked_outcomes.csv gives pre-final and final error counts and the credited detections. Each row's position is one-based. In particular, rows 41 and 93 show opposite selection changes.

A separate script using only the Python standard library reads the 100 rows and fitted parameters, evaluates the two logistic models one coefficient at a time, reorders the queue, and checks both policies' detections.

```powershell
python -I -B -X utf8 check_queue.py ../results-portable
```

## Output guide

| Article result | Regenerated evidence |
|---|---|
| Figure 1 and Table 1 | Study protocol and comparison of published tasks, with sources cited in the article. |
| Figure 2 and Table 2 | contrasts.csv and block_effects.csv give all 32 estimates, individual t intervals, bootstrap intervals and fixed-sequence decisions. H9, H10, H11a and H11b map to H_P, H_Q, H_D and H_R. H11c denotes the eight descriptive probability comparisons. |
| Tables 3 and 4, Figure 3 | quota.csv, policy_sensitivity.csv, transitions.csv, overlap.csv, bit_errors.csv, stress_intervals.csv, boundary_checks.json |
| Table 5 and Figure 4 | panel_scores.csv, path_scores.csv, reliability.csv. The test logistic slopes are diagnostic only. |
| Figure 5 and Table 6(a–b) | Independent test. The script reproduce_followup.py writes contrasts.csv, quota.csv, block_effects.csv and followup_tables.tex. The --plot option adds audit_followup.pdf. |
| Tables 3, 6(c) and 13 | MBRS_posthoc_reproduction/run.py and verify_article.py write posthoc.json and article.json with the commands above. |
| Table 7 and Appendix A | state_replacement.csv and exploration.csv. The earlier state-replacement experiment and the 400-group development exploration are separate. |
| Table 8 and sample-size choice | contrasts.csv, power.csv and selection.csv |
| Table 9 | ablation.csv and the fold-level checks in evidence/ABLATION.md |
| Table 10 | policy_sensitivity.csv, stress_queues.csv and stress_queue_summary.csv. The script conditional_results.py also produces quota_contrasts.csv. |
| Table 11 | worked_queue.csv, worked_outcomes.csv and parameters.json |
| Table 12 and Appendix C-D | Calibration sensitivity and fitting cost from reproduce_calibration_size.py. |
| Independent planning, Appendix B | Pilot contrast matrices, power_grid.csv and decision.json from reproduce_followup_power.py. |
| Main test arrays | predictions.npz has raw_, score_ and rank_ arrays keyed by method. The axes are source, block, path and queue position. Use allow_pickle=False when reading NumPy files. |

The primary numerical analysis requires only NumPy. With the packages in requirements-followup.txt, the following commands regenerate Figures 3 and 4 and calculate paired yield differences at the alternative quotas.

```powershell
python -I -B -X utf8 plot_results.py --evidence ../results-portable --output ../plots
python -I -B -X utf8 conditional_results.py --package . --predictions ../results-portable/predictions.npz --output ../primary-conditional
```

## Follow-up sample size and calibration sensitivity

The following commands use the extracted archive offline. Install the versions in requirements-followup.txt for all analyses and plots. For sample-size planning alone, see requirements-followup-power.txt. For the calibration analysis alone, requirements.txt suffices.

~~~powershell
python -I -B -X utf8 reproduce_followup_power.py --out ../results-followup-power
python -I -B -X utf8 reproduce_calibration_size.py --out ../results-calibration-size
~~~

[Follow-up planning](followup_power/README.md) starts with 1,600 pilot queues. It checks 25 pairs of sample sizes under two scenarios, with 10,000 resamples per pair and scenario. The full prespecified design selected 8,000 COCO groups and 2,000 Open Images groups. At that allocation, the conservative Wilson lower bounds on simulated success were 98.63% through H12 and 94.39% through H13.

[Calibration sensitivity](calibration_size/README.md) uses only development data and fixed models. It verifies 5,000 resampled calibrations and the two original full-pool fits, then summarizes 600 recorded CPU times. An optional local benchmark repeats just the solver timing schedule. Its elapsed times vary with hardware and load. The evaluation groups previously served for selection, so these are descriptive results.

~~~powershell
python -I -B -X utf8 reproduce_calibration_size.py --out ../results-calibration-local --benchmark
~~~

## Independent fixed-quota study

From the extracted package root, run the command below in a Python environment with NumPy and SciPy. Install the versions in requirements-followup.txt to reproduce Figure 5 as well. Omit --plot to run without Matplotlib.

~~~powershell
python -I -B -X utf8 reproduce_followup.py --out ../results-followup --plot
~~~

The script reconstructs two million ranks for five policies from 400,000 requests in 200 blocks. H12 evaluates total detections by D → U relative to D and U. H13 evaluates new and persistent detections relative to D. All eight criteria passed at ten checks per 100 requests. The two additional comparisons with D → P are descriptive. The script checks individual Student t intervals, ordinary block bootstrap intervals and circular moving-block sensitivity intervals. Only the t bounds determine the H12 and H13 decisions. It also checks the 5%, 10% and 20% quotas, cutoff ties and path diagnostics. The output includes followup_tables.tex for Table 6(a), quota.csv for Table 6(b) and, with --plot, audit_followup.pdf for Figure 5.

## Scope of the reproduction

The source reconstructs the analysis from observed states, unsigned margin measurements, bit-change counts and evaluation outcomes. It performs inference with frozen recurrent weights, then fits the downstream models. It does not train MBRS or the six GRUs anew. It does not redistribute photographs, watermarked pixels, reference bit strings, payload keys, original identifiers or the MBRS network. Calculating error counts from original images would require those inputs. The package has no access to private data.

The earlier state-replacement study starts from paired raw forecasts and binary events. The primary power simulation starts from the pilot contrast matrix. The optional calibration benchmark measures local solver time. Recomputing the published results uses the original measurements and supplies no new independent test data.

The directory evidence contains the original aggregate supplement as a reference for comparisons. Its README describes that directory alone. The documented article conditions and the worked tie serialization example are in evidence/METHODS.md and evidence/feature_schema.json. See DATA.md for the measurement boundary, ordering, and numeric checks.
