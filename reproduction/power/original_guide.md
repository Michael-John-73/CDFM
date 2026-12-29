# Sample-size planning for the independent tie-breaking study

We used a separate pilot of 2,000 groups from each source before opening the independent test labels. Each source contributed 40 blocks of 50 groups. Two messages and 20 paths per group gave 2,000 requests per block and 80,000 per source. The calculation uses only pilot counts and the prespecified design.

## Reproduction

The offline command runs from the package root with Python 3.12 and the versions in `requirements-followup-power.txt`.

```powershell
python -I -B -X utf8 reproduce_followup_power.py --out ../results-followup-power
```

The program writes to a new or empty results directory. The default implementation uses the multiplicities of the resampled blocks. The optional `--direct` argument expands the same samples explicitly. Both implementations write `planning_inputs.npz`, `power_grid.csv`, `decision.json` and `verification.json`. Any mismatch causes a nonzero exit code.

## Pilot data and reference values

- `pilot_queues.npz` contains the counts of verified new and persistent failures in 1,600 queues. The axes of each array are source (2), block (40), path (20) and policy (5). The policies are D, U, P, DU and DP. DU and DP break ties at the bit-change cutoff using the margin update U and the path-and-margins score P, respectively.
- `design.json` specifies the axes, group counts, quota, random seed, candidate sizes and original inventory and storage constraints. Each of 50 SHA-256 draw fingerprints covers a matrix of zero-based block indices stored in row-major order as unsigned bytes. Its key gives the COCO candidate index, Open Images candidate index and source index, all starting at zero.
- `planning_inputs.npz` holds one 40 × 4 matrix per source. The program reconstructs each matrix from queue counts and checks exact equality.
- `power_grid.csv` provides reference values for all 25 pairs under both scenarios. The program independently recalculates the 100 cumulative H12 and H13 success counts and 50 full-design qualification flags. It checks counts and flags exactly and probabilities and Wilson limits to an absolute tolerance of 1e-12. It compares the final allocation with `decision.json` after searching the grid.

## Fixed-quota comparisons

Each policy checks 10 of the 100 requests on each path. New failures were correct immediately before the last recompression and incorrect afterward. Persistent failures were incorrect at both steps. Dividing the sum of the 20 queue counts by two gives the number of captured failures per 1,000 requests. Each contrast subtracts the comparator rate from the DU rate.

| Component | Hypothesis | Failures | Comparator | Required lower bound |
|---|---|---|---|---:|
| E1 | H12 | Total | D | > 0 |
| E2 | H12 | Total | U | > 0 |
| E3 | H13 | New | D | > 0 |
| E4 | H13 | Persistent | D | > −0.5 |

## Reconstructing the original allocation

The full prespecified design determined the allocation. In addition to E1–E4, the selection rule used four auxiliary inputs. In these pilot data, every auxiliary block value in both source matrices equaled one of the total count differences DU−DP, DU−DP, DU−D and DU−P, in that order. We checked this identity against both original sets of pilot matrices. It is specific to this pilot. The program reconstructs these inputs from the three distinct count differences and tests the duplicate DU−DP inequality once. The auxiliary conditions enter only the allocation calculation. The `full_design_qualifies` column records whether the entire sequence cleared the planning threshold in each scenario.

The observed scenario uses the original block contrasts. The conservative scenario transforms each component with mean μ to μ − 0.25 max(μ, 0) + 1.25(x − μ). For H12, we then set E1 = E3 + E4 to preserve the decomposition of failures. The auxiliary DU−D criterion retains the direct transformation of the total. Both versions enter the original allocation rule.

We paired five candidate sizes per source (2,000, 4,000, 8,000, 12,000 and 16,000 groups). All 25 pairs passed the original inventory and storage checks. For each pair and source, NumPy PCG64 uses a seed sequence consisting of 20261219 and the three indices in the draw key. Each of 10,000 replicates samples n/50 complete blocks with replacement. The two scenarios share the same block indices. All contrasts stay paired within a source. The two sources use independent streams.

Each comparison requires nonzero pilot and resample variance and a one-sided 97.5% Student t lower bound strictly above its margin. The auxiliary comparisons use zero margins. Success through H12 requires E1 and E2 in both sources. Success through H13 requires E1–E4 in both sources. The complete design also requires all auxiliary comparisons in both sources. For each cumulative success rate, we required the two-sided 95% Wilson lower bound to reach 0.80 in both scenarios. We selected the longest qualifying sequence, then minimized the total group count and finally the COCO count.

Fifteen pairs qualified for the complete sequence under both scenarios. The selected pair comprised 8,000 COCO groups and 2,000 Open Images groups. The conservative cumulative success counts were 9,886 through H12 and 9,484 through H13 out of 10,000. The corresponding Wilson lower limits were 98.63% and 94.39%. These limits quantify Monte Carlo uncertainty under the planning assumptions. The independent test outcomes play no role in selection.
