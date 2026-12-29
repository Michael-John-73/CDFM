# Combining bit changes and decoder margins improves fixed-quota MBRS audit precision

**Which 10 of 100 watermarked images should we check before the last JPEG recompression?** A single wrong bit makes a 256-bit message unusable when exact recovery is required. An average bit error rate cannot tell a verifier which messages will fail. We tested whether the decoder scores already available before the last operation help a verifier spend a fixed number of checks.

Across 20 JPEG paths, combining bit changes with decoder margins found **1,429 additional failures on COCO** and **380 on Open Images** compared with counting bit changes alone. We used the same number of checks for each policy. The gain concerns which requests we selected. We kept the watermark encoder and decoder fixed.

[Reproduce the results](#reproduce-the-results) · [Source and measurements](./reproduction/) · [Initial aggregate results on Zenodo](https://zenodo.org/records/25762673)

## How the policy works

![Figure 1. Measured changes after embedding and three JPEG operations, followed by a 100-request queue and the error counts for ten selected messages.](./figures/figure-1-protocol.png)

**Figure 1a.** The MBRS encoder embeds a 256-bit payload in a 256 × 256 image. The four maps show how much each pixel changed during embedding and then during JPEG recompression at qualities 70, 95 and 50 (path BAC). Brighter pixels indicate larger changes from the preceding image. These maps illustrate the operations. The ranking uses decoder outputs. Photograph by [Michael Philip Manheim, US National Archives, 412-DA-5953](https://www.flickr.com/photos/usnationalarchives/3682404656/).

**Figure 1b–c.** A separate example uses the first COCO block of the independent study on path BAC. We selected the requests before comparing the final messages with their reference bits.

1. **Count changes (D).** Compare the 256 hard bit decisions at the start and just before the last JPEG operation. Two requests had one changed bit each. They took the first two places.
2. **Resolve the tie (D → U).** The other 98 requests had zero changes. The model U adds seven quantiles of the distances from the decoder threshold of 0.5 to starting information and the planned path. We took the eight highest scores in this tie. A higher score cannot displace a request with more changes.
3. **Check the selected messages.** After the last JPEG operation, seven of these ten messages contained at least one wrong bit. This is one queue. We measured outcomes for all 400,000 requests after fixing the selections so we could count misses as well.

## Independent results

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

**H12 · Total detections.** The combined policy found failures in 79.57% of checks on COCO and 82.03% on Open Images. Precision rose by 4.47 and 4.75 percentage points over D, and by 5.50 and 3.04 points over U. These are averages over the tested paths in each source.

**H13 · Failure types.** Compared with D, the combined policy found 1,427 and 382 more new failures. Persistent detections changed by +2 and −2. Both lower confidence bounds exceeded the prespecified noninferiority margin of −0.5 detections per 1,000 requests. The intervals included zero. U alone found the most new failures.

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

## Reproduce the results

Use **Python 3.12** with the standard zlib implementation. The following PowerShell commands start from a fresh checkout. The calculation runs offline after installation. It uses the recorded measurements and outcomes and needs no GPU or image downloads.

```powershell
git clone https://github.com/Michael-John-73/DMMFPA.git
Set-Location DMMFPA
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r reproduction/requirements.txt
& $python -I -B -X utf8 reproduction/run.py --check-only
& $python -I -B -X utf8 reproduction/run.py --out ../mbrs-results
```

The first check verifies 106 reconstructed input files against the archived SHA-256 digests. The complete run repeats the checks, fits the initial models from saved features, reconstructs the independent rankings from fixed scores, and verifies 24 initial and eight independent contrasts. It prints `PASS` and the output path on success. Each run needs a new output directory outside `reproduction/`.

```powershell
Import-Csv ../mbrs-results/manuscript/table1.csv | Where-Object method -eq DU
Import-Csv ../mbrs-results/manuscript/figure2.csv | Format-Table source,hypothesis,measure,comparator,mean,lower,upper,status
```

For `DU`, the `caught` column should contain **25462** for `COCO` and **6562** for `OI`. The eight contrasts in `figure2.csv` should report `SUPPORTED`. Compare the numerical outputs across systems. PDF metadata and calibration timings can vary.

| Manuscript item | Output under `../mbrs-results/manuscript/` |
| --- | --- |
| Table 1 and precision gains | `table1.csv`, `precision.json` |
| Figure 2, independent contrasts | `figure2.csv`, `fig2_contrasts.pdf` |
| Figure 3, post hoc path comparison | `figure3.csv`, `fig3_paths.pdf` |
| Table 2, distinct groups | `table2.csv` |
| Figure 4, initial comparisons | `figure4.csv`, `fig4_panels.pdf` |
| Supplementary Table S10 | `table_S10.csv` |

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

[Initial study](./reproduction/initial/) · [Independent study](./reproduction/followup/) · [Pilot and power](./reproduction/power/) · [Calibration](./reproduction/calibration/) · [Post hoc analyses](./reproduction/posthoc/) · [Aggregate checks](./reproduction/evidence/) · [Shared workflow](./reproduction/shared/)

The [input map](./reproduction/layout.json) connects the uncompressed NumPy arrays, CSV files and JSON metadata to the analysis. The runner reconstructs the inputs in a temporary directory. The full report is in `../mbrs-results/summary.json`. Supplementary Table S11 maps earlier analysis identifiers to the current figures and tables.

The public data support analysis from saved measurements. Figure 1a uses an archived image sequence. The runner does not regenerate the photographs, embed new watermarks or rerun the original decoder. The image collections, private identifiers, reference payloads and MBRS checkpoint are excluded. The original [MBRS implementation](https://github.com/jzyustc/MBRS), [COCO](https://cocodataset.org/) and [Open Images](https://storage.googleapis.com/openimages/web/index.html) have separate distribution terms.
