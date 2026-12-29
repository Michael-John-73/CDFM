# Combining bit changes and decoder margins improves fixed-quota MBRS audit precision

**Which 10 of 100 verification requests should we check before the last JPEG recompression?** A single wrong bit makes a 256-bit message unusable when exact recovery is required. An average bit error rate cannot tell a verifier which messages will fail. We tested whether the decoder scores already available before the last operation help a verifier spend a fixed number of checks.

Across 20 JPEG paths, combining bit changes with decoder margins found **1,429 additional failures on COCO** and **380 on Open Images** compared with D, which resolves equal counts by a fixed hash order. These totals apply to separate quotas for each path. We used the same number of checks for each policy. The gain concerns which requests we selected. We kept the watermark encoder and decoder fixed.

[Reproduce the results](#reproduce-the-results) · [Source and measurements](./reproduction/) · [Initial aggregate results on Zenodo](https://zenodo.org/records/25762673)

## Reading the article alongside the code

The Introduction states the two hypotheses. Methods defines the ranking rule and the paired tests before Results reports their outcomes. Discussion and Conclusion explain how the allocation of checks affects the types of failures found. The figures and tables follow the references and author statements.

| Question | Where to look in the manuscript PDF | Reproduction output or input |
| --- | --- | --- |
| Which requests enter the audit? | Methods, Eq. (5) and Algorithm 1 (p. 7), Figure 1 (p. 20) | [Frozen scores and change counts](./reproduction/followup/) and the worked example below |
| Does the combined rule outperform each component? | Figure 2 (p. 20) and Table 1 (p. 22) | `figure2.csv` and `table1.csv` |
| Which paths account for the gains? | Figure 3 (p. 21) | `figure3.csv` |
| What motivated combining the signals? | Figure 4 (p. 21) | `figure4.csv` |
| How many distinct images did the checks reach? | Table 2 (p. 22) | `table2.csv` |
| What changes when paths compete for checks? | Table 3 (p. 22) and Supplementary Tables S12–S13 | `table3.csv`, `table_S12.csv` and `table_S13.csv` |
| Which comparisons support the prespecified decisions? | Methods and Supplementary Table S14 (p. S15) | [`table_S14.csv`](./reproduction/evidence/table_S14.csv) |

The CSV files listed here are in the `manuscript/` subfolder of the [full run](#reproduce-the-results). The supplementary material has its own page numbering.

## How the policy works

![Figure 1. Measured changes after embedding and three JPEG operations, followed by a 100-request queue and the error counts for ten selected messages.](./figures/figure-1-protocol.png)

**Figure 1a.** The MBRS encoder embeds a 256-bit payload in a 256 × 256 image. The four maps show how much each pixel changed during embedding and then during JPEG recompression at qualities 70, 95 and 50 (path BAC). Brighter pixels indicate larger changes from the preceding image. These maps illustrate the operations. The ranking uses decoder outputs and the planned path. It needs neither the reference payload nor the final decoded bits. Photograph by [Michael Philip Manheim, US National Archives, 412-DA-5953](https://www.flickr.com/photos/usnationalarchives/3682404656/).

**Figure 1b–c.** A separate example uses the first COCO block of the independent study on path BAC. We selected the requests before comparing the final messages with their reference bits.

1. **Count changes (D).** Compare the 256 hard bit decisions at the start and just before the last JPEG operation. Two requests had one changed bit each. They took the first two places.
2. **Resolve the tie (D → U).** The other 98 requests had zero changes. The model U adds seven quantiles of the distances from the decoder threshold of 0.5 to starting information and the planned path. We took the eight highest scores in this tie. A higher score cannot displace a request with more changes.
3. **Check the selected messages.** After the last JPEG operation, seven of these ten messages contained at least one wrong bit. This is one queue. We measured outcomes for all 400,000 requests after fixing the selections so we could count misses as well.

## Independent results

The two hypotheses in the article are H1 (total detections) and H2 (new detections and persistent-failure noninferiority). The frozen protocol called them H12 and H13, respectively. The outputs preserve these identifiers in `protocol_id`. The initial study motivated the policy. We tested H1 and H2 on separate image groups and fixed the rankings before opening the outcomes. The subsequent comparisons with a joint model and mixed queues reuse these outcomes.

We used 8,000 COCO and 2,000 Open Images source groups, two payloads per group and 20 paths. Each block of 50 groups contributed one 100-request queue per path. Each policy used ten checks in each of 4,000 queues.

**Table 1. Failures found at ten checks per queue on independent images.** A new failure was correct just before the final operation and wrong afterwards. A persistent failure was wrong at both stages. P uses only the path and seven pre-final margin quantiles.

| Source | Policy | Checks | All failures | New | Persistent |
| --- | --- | ---: | ---: | ---: | ---: |
| COCO | D | 32,000 | 24,033 | 1,369 | 22,664 |
| COCO | U | 32,000 | 23,702 | 4,580 | 19,122 |
| COCO | P | 32,000 | 23,421 | 4,117 | 19,304 |
| **COCO** | **D → U** | **32,000** | **25,462** | **2,796** | **22,666** |
| COCO | D → P | 32,000 | 25,072 | 2,443 | 22,629 |
| Open Images | D | 8,000 | 6,182 | 370 | 5,812 |
| Open Images | U | 8,000 | 6,319 | 1,037 | 5,282 |
| Open Images | P | 8,000 | 6,241 | 860 | 5,381 |
| **Open Images** | **D → U** | **8,000** | **6,562** | **752** | **5,810** |
| Open Images | D → P | 8,000 | 6,437 | 626 | 5,811 |

**H1 · Total detections.** The combined policy found failures in 79.57% of checks on COCO and 82.03% on Open Images. Precision rose by 4.47 and 4.75 percentage points over D, and by 5.50 and 3.04 points over U. These are averages over the tested paths in each source.

**H2 · Failure types.** Compared with D, the combined policy found 1,427 and 382 more new failures. Persistent detections changed by +2 and −2. Both lower confidence bounds exceeded the prespecified noninferiority margin of −0.5 detections per 1,000 requests. The intervals included zero. U alone found the most new failures.

![Figure 2. Paired differences in total, new and persistent detections, with the prespecified thresholds.](./figures/figure-2-contrasts.png)

**Figure 2.** Each estimate is a difference per 1,000 requests with an individual 95% paired interval across 160 COCO or 40 Open Images blocks. P and D → P are descriptive comparisons.

### Where the gain occurred

![Figure 3. Post hoc split of the 20 paths into six with zero-change cutoff ties and the other fourteen.](./figures/figure-3-paths.png)

**Figure 3.** In a post hoc analysis, six paths accounted for the gain over D. On the other fourteen, the difference was zero on COCO and −2 on Open Images. Those fourteen paths accounted for most of the gain over U. We used the same ranking rule on every path.

**Table 2. Failed requests and distinct source groups reached at the same quota.** A group counts once if a check found at least one failure among its 40 requests. S uses starting information and the path. The d₀ rule uses the minimum pre-final margin. The group analysis and the D → S and D → d₀ comparisons were post hoc.

| Policy | COCO failures | COCO groups | Open Images failures | Open Images groups |
| --- | ---: | ---: | ---: | ---: |
| D | 24,033 | 4,201 | 6,182 | 903 |
| D → S | 24,997 | 3,579 | 6,476 | 743 |
| D → d₀ | 25,032 | 3,968 | 6,442 | 842 |
| D → P | 25,072 | 3,919 | 6,437 | 819 |
| **D → U** | **25,462** | **3,732** | **6,562** | **771** |

**Trade-off.** D → U found more failed requests but reached 469 fewer distinct COCO groups and 132 fewer Open Images groups than D. The choice depends on whether the goal is to find individual failures or to cover more images. We measured verification yield under a fixed quota. These results do not establish faster processing or gains for other watermarking systems.

## Why combine the signals?

In the initial study of 160,000 separate requests, D and U caught 5,995 and 5,994 failures on COCO. Those nearly identical totals hid a trade-off. U found 829 more new failures and 830 fewer persistent failures than D. On Open Images the corresponding changes were +717 and −609. This motivated the independent test of D → U.

![Figure 4. Loss and detection gains from the pre-final observation relative to start-only predictors in the initial study.](./figures/figure-4-panels.png)

**Figure 4.** The initial study compared U with predictors using only starting information and the path. Each point summarises a path panel. The independent comparison against D and U appears in Figure 2.

## Does the result depend on the ranking rule or the queue?

**Table 3. Audit precision by queue layout (% of checks).** J fits a single logistic model to the features used by U and the bit-change count. D → U preserves count priority. The last column gives the paired difference in percentage points with an individual two-sided 95% Student interval over 160 COCO or 40 Open Images blocks. J and both alternative layouts are post hoc comparisons.

| Layout | Source | D | U | J | D → U | D → U minus J (points) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Per path | COCO | 75.10 | 74.07 | 79.28 | 79.57 | 0.294 [0.186, 0.401] |
| Per path | Open Images | 77.28 | 78.99 | 81.90 | 82.03 | 0.125 [-0.023, 0.273] |
| Mixed | COCO | 94.24 | 79.29 | 90.95 | 95.27 | 4.322 [3.997, 4.647] |
| Mixed | Open Images | 95.52 | 84.57 | 94.43 | 96.44 | 2.009 [1.323, 2.695] |
| Pooled | COCO | 94.85 | 79.46 | 91.44 | 95.92 | 4.484 [4.048, 4.920] |
| Pooled | Open Images | 96.09 | 84.61 | 95.63 | 96.99 | 1.363 [0.481, 2.244] |

**Same path, same quota.** D → U found 94 more failed requests than J on COCO and ten more on Open Images. The Open Images interval includes zero. J found 14 and four more new failures, respectively. These results support combining the signals but give limited evidence for preferring count priority to joint fitting.

**Mixed paths.** We reshuffled each block into 20 queues of 100 requests and checked ten per queue. We averaged 100 reassignments within each original block before estimating uncertainty. The gains over D fell to 1.04 and 0.92 percentage points. All new failures had zero changes. Requests with positive counts usually filled the quota, leaving D → U just 0.34 and 0.01 new detections on average per reassignment across each entire source. Pooling 200 checks across all 2,000 requests in a block left D and D → U with no new detections. A higher overall precision can therefore conceal a loss of new failures.

## Reading the 32 component tests

[Supplementary Table S14](./reproduction/evidence/table_S14.csv) reports the eight independent comparisons in Figure 2 and the 24 initial comparisons in Figure 4. The full run calculates the block mean, sample standard deviation, t statistic and one-sided P value from paired differences. Each row gives the threshold (`margin`), block count, degrees of freedom, unadjusted component probability (`raw_p_one_sided`) and individual 95% interval. The original fixed-sequence decisions use the unrounded lower bounds. Descriptive held-out Brier comparisons and post hoc analyses are outside these tests.

For persistent failures on Open Images, the mean gain over D was −0.025 per 1,000 requests. The 95% interval [−0.1784, 0.1284] includes zero. The one-sided P value of 1.1191 × 10⁻⁷ tests the lower limit of −0.5. It supports noninferiority. It does not establish an increase in persistent detections.

## Reproduce the results

Use **Python 3.12** with the standard zlib implementation. For the archive, extract the CDFM folder and open PowerShell in its parent folder. Skip the git clone command. For GitHub, start in a parent folder and run all commands. The calculation runs offline after installation. It uses the recorded measurements and outcomes and needs no GPU or image downloads.

```powershell
git clone https://github.com/Michael-John-73/CDFM.git
Set-Location CDFM
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r reproduction/requirements.txt
& $python -I -B -X utf8 reproduction/run.py --check-only
& $python -I -B -X utf8 reproduction/run.py --out ../mbrs-results
```

The first check verifies SHA-256 digests for 106 reconstructed files and five supplementary files. The complete run repeats the checks, fits the initial models from saved features, reconstructs the independent rankings from fixed scores, and verifies 24 initial and eight independent contrasts. It also refits J on the original COCO development features, calibrates on separate data, and compares 24 policy summaries and 18 paired contrasts with saved values. A second implementation checks the selected requests in 1,616,800 policy–queue combinations. The runner prints `PASS` and the output path on success. Each run needs a new output directory outside `reproduction/`.

```powershell
Get-Content ../mbrs-results/verification.json
Import-Csv ../mbrs-results/manuscript/table_S14.csv | Format-Table study,source,panel_or_endpoint,comparator,margin,t_statistic,raw_p_one_sided
Import-Csv ../mbrs-results/manuscript/table3.csv | Format-Table
Import-Csv ../mbrs-results/manuscript/table1.csv | Where-Object method -eq DU
Import-Csv ../mbrs-results/manuscript/figure2.csv | Format-Table source,hypothesis,measure,comparator,mean,lower,upper,status
```

For a shorter run covering only the new analysis and its controls, use `& $python -I -B -X utf8 reproduction/run.py --joint-only --out ../mbrs-joint` after installation. This option also checks the inputs. All paths below refer to the full run.

For `DU`, the `caught` column should contain **25462** for `COCO` and **6562** for `OI`. The eight contrasts in `figure2.csv` should report `SUPPORTED`. Compare the numerical outputs across systems. PDF metadata and calibration timings can vary.

The same folder contains the numerical plots for Figures 2–4 (`fig2_contrasts.pdf`, `fig3_paths.pdf` and `fig4_panels.pdf`), `precision.json` for the precision gains and `table_S10.csv` for the path-specific intervals.

<details>
<summary>Check the worked example in Figure 1b–c</summary>

From the repository root, run this PowerShell block after installing the dependencies above. Positions in each queue follow the frozen tie order.

```powershell
@'
import json
from pathlib import Path
import numpy as np

base = Path("reproduction/followup")
path = json.loads((base / "design.json").read_bytes())["paths"].index("BAC")
def queue(name):
    return np.load(base / f"COCO__{name}.npy")[0, path]

changes = queue("changes").astype(int)
scores = queue("u")
selected = np.lexsort((np.arange(100), -scores, -changes))[:10]
errors = queue("final_errors")[selected]
print(errors.tolist())
print("Failed checks", int((errors > 0).sum()))
'@ | & $python -I -B -X utf8 -
```

The ten error counts are `[11, 15, 14, 11, 1, 0, 4, 0, 0, 2]`. Seven counts exceed zero.

</details>

### Data and scope

[Initial study](./reproduction/initial/) · [Independent study](./reproduction/followup/) · [Pilot and power](./reproduction/power/) · [Calibration](./reproduction/calibration/) · [Post hoc analyses](./reproduction/posthoc/) · [Joint model, queue inputs and independent checks](./reproduction/joint/) · [Aggregate checks](./reproduction/evidence/) · [Shared workflow](./reproduction/shared/)

The [input map](./reproduction/layout.json) connects the uncompressed NumPy arrays, CSV files and JSON metadata to the analysis. The runner reconstructs the inputs in a temporary directory. The full status is in `../mbrs-results/verification.json`. The earlier analyses retain their own `summary.json` and frozen identifiers. Under `joint/` in the results, `summary.csv` and `paired.csv` give the unrounded estimates. The source folder `reproduction/joint/` contains Supplementary Code 1, Supplementary Data 1 (520,000 rows of anonymous counts and, for test requests, tie priorities), reference summaries and the independent selection check. Supplementary Table S11 maps earlier analysis identifiers to the current figures and tables.

The public data support analysis from saved measurements. Figure 1a uses an archived image sequence. The runner does not regenerate the photographs, embed new watermarks or rerun the original decoder. The image collections, private identifiers, reference payloads and MBRS checkpoint are excluded. The original [MBRS implementation](https://github.com/jzyustc/MBRS), [COCO](https://cocodataset.org/) and [Open Images](https://storage.googleapis.com/openimages/web/index.html) have separate distribution terms.
