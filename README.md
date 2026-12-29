# Combining bit changes and decoder margins improves fixed-quota MBRS audit precision

**Which watermarked images should a verifier check before the last JPEG recompression?** We studied a fixed MBRS encoder and decoder with a 256-bit payload. A single wrong bit defined a message failure. We ranked requests without the reference bits and checked ten of every 100 requests per path.

[Source and measurements](./reproduction/) · [Aggregate evidence on Zenodo](https://doi.org/10.5281/zenodo.25762673)

## Main result

We used the number of changed bit decisions (**D**) to rank requests. Within a tie spanning the verification cutoff, we used a score (**U**) that adds seven pre-final decoder margin quantiles to a model of the starting image and JPEG path. The combined policy **D → U** keeps the order between unequal counts.

In the independent study, we tested 400,000 requests from new image groups on 20 fixed paths. Each row below covers one source across all paths.

| Source | Requests | Checks per policy | D | U | D → U | Precision gain over D | Gain over U |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 320,000 | 32,000 | 24,033 | 23,702 | **25,462** | +4.47 pp | +5.50 pp |
| Open Images | 80,000 | 8,000 | 6,182 | 6,319 | **6,562** | +4.75 pp | +3.04 pp |

D, U and D → U columns count failed requests among the selected checks. Precision is the proportion of checks that detected a failure. Gains are in percentage points (pp).

- **Total yield.** D → U found more failures on average across paths than either component alone in each source.
- **Failure types.** Compared with D, the combined policy found 1,427 and 382 more new failures. Persistent detections changed by +2 and −2. The paired lower bounds exceeded the prespecified noninferiority margin of −0.5 detections per 1,000 requests. The actual persistent cases selected could differ.
- **Post hoc controls.** Compared with a tie breaker using only starting information and the path, the gains were 1.45 and 1.08 pp. The combined policy reached 469 and 132 fewer distinct image groups than D. The gain over D was concentrated on six paths. We did not test a policy that switches components by path.

The initial study used a separate 160,000 requests. The margin model detected more new failures but fewer persistent failures than the count rule. This trade-off motivated the independent test. Supplementary Figure S1 shows the initial comparison.

![Initial study showing opposing changes in new and persistent detections](figures/figure-3-failure-types.png)

The experiment addresses verification at a fixed quota for one MBRS checkpoint, image size and payload length. It does not establish universal gains on every path, lower runtime or improved decoding itself.

## Reproduce the results

Clone the repository or open a local copy. The source programs and data are grouped by study. The only external dependencies for the portable analysis are Python 3.12 and the packages in the requirements file.

```powershell
python -m pip install -r reproduction/requirements.txt
python -I -B -X utf8 reproduction/run.py --out ../mbrs-results
```

For an input integrity check only, run `python -I -B -X utf8 reproduction/run.py --check-only`. Each full run needs an unused output directory. Once dependencies are available, the calculation runs offline.

| Folder | Code and measurements |
| --- | --- |
| [Initial study](./reproduction/initial/) | Initial 160,000 requests, model fitting, calibration and comparator selection |
| [Independent study](./reproduction/followup/) | Per-source counts, scores, priorities and outcomes for 400,000 requests |
| [Pilot and power](./reproduction/power/) | Pilot queues, design and allocation checks |
| [Calibration](./reproduction/calibration/) | Calibration sensitivity, measured fit times and fitting code |
| [Post hoc analyses](./reproduction/posthoc/) | Aligned data, tie breakers, source groups and path estimates |
| [Aggregate checks](./reproduction/evidence/) | Independent calculations, block effects and summary tables |
| [Shared workflow](./reproduction/shared/) | Analysis driver and original integrity manifest |

The analysis verifies checksums, reconstructs rankings and outcomes, and computes paired contrasts over blocks of 50 source groups. The final line reports `PASS` on success.

| Result | Files under `mbrs-results/` |
| --- | --- |
| Independent counts and confirmatory contrasts | `manuscript/table1.csv`, `manuscript/figure2.csv` |
| Post hoc path grouping | `manuscript/figure3.csv` |
| Alternative tie breakers and distinct groups | `manuscript/table2.csv`, `manuscript/precision.json` |
| Initial confirmatory contrasts | `manuscript/figure4.csv` |
| Path-specific estimates | `manuscript/table_S10.csv` |
| Figures 2–4 | `manuscript/fig2_contrasts.pdf`, `manuscript/fig3_paths.pdf`, `manuscript/fig4_panels.pdf` |
| Verification and supporting analyses | `summary.json`, `primary/`, `followup/`, `power/`, `calibration/`, `posthoc.json`, `article.json` |

Supplementary Table S11 maps the original study identifiers to the current figures and tables. The original study guides within the folders describe the historical file layout. Use the commands above for this version.

## Input format and scope

Numerical measurements are uncompressed NumPy arrays (`.npy`), CSV tables and JSON metadata. The largest array has separate slices for each source and five-block range. Files within a study use the original input stem followed by a double underscore and the array name. For example, `COCO__changes.npy` in the independent study records bit-change counts. Source 0 is COCO and source 1 is Open Images. All blocks of a given source are kept in their original order.

The entry point uses [layout.json](./reproduction/layout.json) to verify the individual inputs and recreate the original file layout in a temporary directory for the analysis scripts. It checks all 106 reconstructed files against the archived SHA-256 digests before the calculations start. Use Python 3.12 with the standard zlib implementation for byte-level reproduction. Figure file metadata and calibration timings can differ between systems.

The analysis starts from anonymised measurements, recorded outcomes and fixed model parameters. It excludes private identifiers, source photographs and the original MBRS checkpoint. The underlying [MBRS implementation](https://github.com/jzyustc/MBRS), [COCO](https://cocodataset.org/) and [Open Images](https://storage.googleapis.com/openimages/web/index.html) have separate distribution terms.
