# Independent fixed-quota test

The five policies use the same 400,000 requests on new source groups. At the primary quota, each policy selects ten requests from every queue of 100. The resulting 32,000 COCO checks and 8,000 Open Images checks per policy form Table 6(a). Figure 5 shows differences in failures detected per 1,000 requests, with individual 95% paired Student t intervals across source blocks.

## Reproduction inputs

`COCO.npz` and `OI.npz` contain measurements from the fixed models and JPEG paths of the primary study. Each source block contains 50 groups with two messages per group. All six arrays have axes for block, path and position within a queue. They cover 160 COCO blocks or 40 Open Images blocks, 20 paths and 100 requests per path. Each queue follows its frozen tie order. Positions in these queue-ordered arrays do not link requests across paths. The separate aligned arrays in MBRS_posthoc_reproduction preserve anonymous group membership for Table 6(c) and the path analysis for Table 13.

| Field | Measurement |
|---|---|
| changes | Number of decoder hard decisions that differ between the start and pre-final images. |
| u, p | Frozen scores from the update model and the path-and-margin model. |
| start_errors, pre_errors, final_errors | Counts of incorrect bits in each decoded message. A positive count indicates a message failure. |

`design.json` specifies the path and policy orders, panels, source sizes, margins, block orders and rank digests. The files omit identifiers, images, messages, decoded bit strings and absolute paths. Prediction and selection were sealed before opening the original test labels. The reproduction starts from frozen scores and measured error counts. Recomputing model outputs from images or checking identity and acquisition records requires the original inputs.

## Fixed-quota comparisons

D ranks by decreasing bit changes. U and P rank by decreasing model score. DU and DP use U and P, respectively, to break ties in D. The frozen order resolves any remaining ties. Each comparison subtracts the comparator's yield from that of DU in each block of 2,000 requests.

| Endpoint | Comparison | Interpretation |
|---|---|---|
| E1, E2 | Total detections relative to D and U | H12 requires both lower bounds above zero in each source. |
| E3, E4 | New and persistent detections relative to D | H13 requires lower bounds above zero for new failures and above −0.5 per 1,000 requests for persistent failures in each source. |
| E5 | Total detections relative to DP | Additional descriptive comparison shown below the dashed line in Figure 5. |

The analysis checks H12 first, followed by H13. E5 contributes two source-specific estimates and no hypothesis decision. The three reference files `expected_quota.csv`, `expected_boundary.csv` and `expected_contrasts.csv` verify the independently recomputed counts, boundary ties and effects. The output `followup_tables.tex` contains the Table 6(a) rows. The quota comparisons in Table 6(b) come from `quota.csv`. The `--plot` option generates `audit_followup.pdf` for Figure 5. Results for five and twenty checks and analyses by path or tie type are descriptive.

## Paired sensitivity intervals

For each of the ten contrasts, the program checks two sensitivity intervals against `expected_contrasts.csv`. It resamples blocks jointly across the five contrasts within each source, using 10,000 draws for each scheme. The first scheme samples single blocks. The second samples circular runs of four consecutive blocks in the zero-based schedule in `block_order`. NumPy PCG64 uses the seed sequence `[20261220, source index, scheme index]`, with COCO and single blocks indexed first. Endpoints are the 2.5th and 97.5th percentiles of the means with linear interpolation.
