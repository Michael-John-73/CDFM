# Decoder margins and fixed-quota MBRS audits

This folder reproduces the minimum-margin comparison and the post hoc analyses of the independent audit study from recorded measurements. The analysis runs offline on a CPU. It needs neither a separate archive nor the original study directory.

## Quick start

The tested environment uses Python 3.12.0, NumPy 2.3.5 and SciPy 1.17.0. The following commands run from this folder. The first command is only needed if the two dependencies are missing.

~~~text
python -m pip install -r requirements.txt
python -I -B -X utf8 run.py --json results.json
python -I -B -X utf8 verify_article.py --json article.json
~~~

Omit `--json results.json` for console output only. The program preserves existing files, so each saved run needs a fresh filename. Success ends with `PASS`. A checksum, shape, ranking or count mismatch raises an error and returns a nonzero exit code. File hashes detect changes relative to this copy of the manifest.

## What is reproduced

| Location in the paper | Calculation | Source files |
|---|---|---|
| Table 3, Section V-B | Sort minimum pre-final margins directly, reapply the fitted minimum-margin and update models and check all ranks and selected sets | `primary.py`, `data/primary.npz` |
| Section V-D | Pre-final successes only, with separate quartiles for each path and source | `primary.py` |
| Table 6(c), Sections V-G and VI | Reconstruct S and U, select within cutoff ties, count distinct source-image groups and references, and calculate paired differences | `followup.py`, `verify_article.py` |
| Table 13, Appendix C | Recompute paired path contrasts and individual 95% intervals in both sources | `verify_article.py` |
| Sections V-E and V-F, Figure 5 | Check five original policy rankings and ten original paired t intervals, examine uniform tie breaking, candidate counts and variation across paths | `followup.py` |
| Section V-G, Appendix C | Reassign groups 100 times per source and repeat the selection at ten checks | `regroup.py` |

The update U adds seven quantiles of the absolute distance from the bit threshold to the 49 features of the start-only model S. D ranks requests by the number of bit changes. P uses the path and the seven margins. DU, DP and DS resolve ties under D using U, P or S, respectively. DS was constructed after testing. Its comparison is descriptive. It did not enter H12 or H13.

## Expected checks

| Quantity | COCO | Open Images |
|---|---:|---:|
| Identical ranks for direct minimum and fitted minimum | 80,000 | 80,000 |
| Identical top-ten sets | 800 | 800 |
| Primary detections, minimum / U | 5,628 / 5,994 | 5,877 / 6,289 |
| Independent detections, D / DS / DU | 24,033 / 24,997 / 25,462 | 6,182 / 6,476 / 6,562 |
| Independent groups with at least one detected failure, D / DU | 4,201 / 3,732 | 903 / 771 |
| Reassignments with fewer persistent detections for DU than D | 74 / 100 | 16 / 100 |

The detailed JSON includes counts, paired intervals, rank checks, per-path results and reassignment summaries. A direct ordering by increasing minimum margin agrees with the fitted baseline within each path. This check does not equate their probabilities or rankings across paths.

The independent-test check also recomputes the U head only for candidates tied across the tenth position under D. It compares every selected request against full sorting, using 110,522 COCO and 25,973 Open Images scores in the restricted calculation. Both calculations use recorded features. This diagnostic does not estimate end-to-end latency.

## Final article checks

The second command reads the aligned records and independently reconstructs the fixed-quota totals and sensitivity comparisons in Table 6(a–b), the seven policies in Table 6(c) and the 20 paired path differences in each source in Table 13. In article.json, each source has table_6, table_13, cutoff and diagnostic results. DU, DP, DS and Dd0 denote D with ties resolved by U, P, S or the smallest unsigned pre-final margin, respectively. The Dd0 ordering uses smaller absolute margins first.

Group coverage counts each group with at least one detected failure once across all paths and messages. Detection totals count requests. Table 13 uses unadjusted individual intervals for D → U minus D per 1,000 requests. These secondary analyses leave H12 and H13 unchanged. Both checks reject existing output filenames.

## Recorded inputs and units

- `primary.npz` contains separate source and block axes, recorded starting states, GRU outputs, seven pre-final margin quantiles, frozen coefficients, calibration parameters, tie priorities, comparison ranks and binary outcomes. The primary grid has 2 sources, 40 blocks per source, 20 paths and 100 requests per queue. The direct rule uses the recorded minimum at full precision. The two fitted heads use the original state precision. The five individual GRU losses in the output are descriptive checks on the ten established paths.
- `COCO.npz` and `OI.npz` have 160 and 40 blocks, respectively. Each block has 50 groups and 100 starts. Slots 2g and 2g+1 correspond to the two messages of group g. Slot indices start at zero and remain aligned across all 20 paths. For example, start i in block b belongs to anonymous group 50b + floor(i/2) within its source. `state0` has 29 values per start. `b3` is the frozen recurrent output and `margin7` holds seven pre-final absolute margin quantiles per request. `u` and `p` are recorded probabilities, `changes` counts changed decisions, and the three error arrays count wrong bits at the start, pre-final step and final step.
- `heads.npz` contains the S and U means, scales, coefficients including the intercept, and calibration pairs. Each path contributes its length, the final operation and five zero-padded one-hot slots. The last two feature sets use the operator order A, B, C. The head inputs then include the start, recurrent output and, for U, the seven quantiles. The code computes scores without consulting outcomes.
- `design.json` specifies path order, panels and original rank hashes. Ties use the smallest integer in `tie` first. Each path has one permutation of all starts in its source. This preserves relative order when mixing blocks. To match the original rank hashes, the code sorts each original queue into its own tie order, then serializes one-based ranks as little-endian unsigned 16-bit integers.
- Each policy checks ten requests per queue of 100. A final error count above zero defines a failure. A new failure follows a correct pre-final decode. A persistent failure follows an incorrect one. A group counts once if any of its 40 requests has a selected failure. Reference counts instead count each selected group and message pair once across paths.
- Paired differences use 2,000 requests or 50 groups per block. The analysis scales detection differences by 1,000/2,000 and group differences by 100/50. It reports individual two-sided 95% Student intervals across blocks. Group counts and DS comparisons are post hoc. A single PCG64 stream seeded with 20261218 generates 100 permutations of complete groups in COCO followed by 100 in Open Images. Draw 0 is the original allocation and is excluded from the 100-draw summaries.

## Independent checks and limits

`expected/posthoc_blocks.csv` contains paired counts obtained separately from the study records. Block rows are anonymized and reordered. The comparison matches complete row vectors with multiplicity. `expected/ds_rank_sha256.json` records a separate tuple-sort calculation after the trial. `expected/contrasts.csv` supplies the original study estimates and t intervals. The bootstrap columns are retained for context. `expected/regroup_counts.csv` contains the original and reassigned totals from a separate implementation. These checks do not supply scores or choose requests.

The starting point is the recorded features and forecasts. This folder omits original identifiers, images, message bit strings and secret keys. It supports numerical reproduction of the listed analyses. It does not retrain the watermark model, regenerate images, audit private source identities or measure service latency.
