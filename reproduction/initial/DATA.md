# Data and numerical conventions

All paths are relative to this package. All NPZ members are plain numeric arrays. The loading code disables pickle. COCO is source 0, Open Images is source 1. OP and LP denote the two held-out panels. Paths, seed order and methods are listed in data/design.json. The full input column order is in evidence/feature_schema.json.

## Main experiment

The four test axes are source × block × path × request, of size 2 × 40 × 20 × 100. Each adjacent pair in the last axis contains two independent payload draws on the same original. Original i contributes requests 2i and 2i+1 in zero-based order. No resampling separates these payloads or changes the path panel. The 10 percent quota operates independently within each 100-request queue. A higher probability receives a smaller rank.

| Numerical file | Fields and use |
|---|---|
| test_inputs.npz | state0 has shape (2,40,100,29), previous has shape (2,40,20,100,29). The 29 entries are measured state values. margins0 and margins replace the last axis by 256. Each contains sorted absolute distances from 0.5 in double precision. They omit the sign and original bit order. bitdiff is the number of changed hard decisions from start to pre-final decoding. |
| order.npz | tie holds the ordinal positions 0 through 79,999 in the source-wide order of the SHA-256 key followed by the request key. Lower positions win ties. donor contains the request indices for the cyclic negative control. The mapping preserves the message position and the path. Original identifiers and bit strings are excluded. |
| models.npz | Five frozen GRUs with seeds 11, 23, 37, 53 and 71 plus the separately trained DIRECT_REFIT control. The arrays include state normalization, initial linear layer, embeddings, GRU weights and biases, risk head and auxiliary head. Only the risk head enters the forecasts. The archive also contains fitted logistic coefficients, means and scales for validation. core.py loads only the GRU keys. |
| outcomes.npz | start_errors, previous_errors and final_errors are integer counts in [0,256]. A nonzero final count defines a whole-message failure. The main calculation saves probabilities, ranks and the worked queue before evaluating these counts. |
| recurrent_outputs.npz | For the hardware-independent replay, seeds holds the original five uncalibrated recurrent scalar features for each request. direct holds the raw scalar from the separately refitted GRU. They are used in a second calculation and for numerical comparison. core.py does not read this file. |
| rank_checks.json | SHA-256 digests of the original within-path and mixed-path ranks. The input to each digest is the array in C order with little-endian unsigned 16-bit entries. These checks cannot determine the ranking used by the scorer. |

For sorted distances v, the quantile at level t uses position 255t, interpolates the neighboring values and rounds to float32. We check all seven values against stored columns 8 through 14 in both states. The predictors use float64 for logistic arithmetic. The GRUs use float32 hidden states. The five frozen seed models use a float32 sigmoid. The separately refitted model promotes its logit to float64 before applying the sigmoid. The 19 path columns encode length, final operator and five position-specific one-hot triples, with A, B and C in that order. S then uses all 29 initial-state values and the seed-11 scalar. U additionally uses the seven pre-final margins.

## Development and supporting evidence

| Numerical file | Starting point |
|---|---|
| development.npz | 120 fitting blocks and 20 calibration blocks, each with 10 paths and 100 requests. Start, previous and outcome arrays preserve the original order. The development cross-validation assigns fitting block b to fold b mod 5. fit_priority preserves the within-queue tie order. fit_seed11 and cal_recurrent are frozen recurrent intermediate values used in the portable replay. The fresh path recomputes them. |
| selection.npz | 20 separate selection blocks with 100 starts and ten paths each. The module scores 11 candidates and checks four comparator choices before the pilot calculation. It uses recorded calibration maps and recorded PRE_MIN and PRE_7 coefficients. The fresh main-test fit estimates its own downstream coefficients and calibration maps. |
| pilot.npz | The 40 by 16 development contrast matrix and available inventory. Each four-column group contains paired loss gains followed by paired yield gains for the matched and selected comparator. Panels follow O, L and the two held-out proxies. The pilot does not use test outcomes. |
| earlier.npz | Binary outcomes for 4,640 groups × 2 payloads × 10 paths and raw forecasts for each of five fit seeds and three conditions. F, C and V denote free rollout, the repeated simulated state and the observed state. Losses are paired before averaging over seeds. |
| exploration.npz | The separate 400-group development experiment. Eight folds hold out 50 groups apiece. Each fit uses 350 groups, the 19-column path encoding and the uncalibrated logistic objective. These folds are distinct from the five-fold ablation on 6,000 groups. |
| screening.npz | Sorted flags independent of the analytical row order. Bit 0 marks exclusions, bit 1 unavailable local files, bit 2 prior exposure. Exclusion reasons can overlap. The file provides counts only. It cannot establish whether the original duplicate detector missed a near duplicate. |

## Verification

The strict CUDA check requires an exact match for the recurrent outputs on the test set. The program recomputes all within-path and mixed rank digests. The NumPy forward check requires a maximum error below 2e-5 in the recurrent scalars, retains any rank changes and reports the independent decisions. The code never resolves a discrepancy by inserting a published rank or selection.

| Check | Numerical rule |
|---|---|
| Main analysis tables in effects.py | math.isclose with absolute tolerance 1e-10 and relative tolerance 1e-12. Integer counts and decision labels must agree exactly. |
| Selection split in selection.py | Absolute tolerance 1e-6 for overall Brier loss and Brier loss on O and L of B3_11, B3_MEAN and DIRECT_REFIT. All other selection metrics have absolute tolerance 1e-10. The four selected comparators must match exactly. |
| Fresh downstream fits and calibration in reproduce.py | Maximum absolute parameter and calibration differences below 1e-8 in CUDA mode and 1e-5 in NumPy mode. The refit of the archived development features has its own checks in refit.py. |

The 1e-6 selection exception only covers the three recurrent candidates on the selection split. It does not change a hypothesis threshold or a test result. In our portable run the maximum Brier discrepancy on the short selection panel was 1.8423e-8. No comparator choice changed.

## Limits of the input audit

We checked the 160,000 pre-final state hashes and access records against the original archive locally. The supplied data omit the underlying logs, original hashes and source identifiers. The pre_final_access_records column in evidence/bit_errors.csv is a historical count. The regenerated table excludes it. The code checks the seven margin quantiles against the state columns for all starts and pre-final observations, compares error counts for ten endpoint–prefix pairs (80,000 matched requests) and counts how often the changed-bit fraction equals the pre-final bit error rate. These checks establish numerical consistency within the released records. They cannot independently certify when the original predictions preceded access to labels.

The combination of source order, paired rows, explicit panel boundaries and the original tie priorities is essential. Changing the rows in one input file alone invalidates the pairing. SHA256SUMS detects damaged transfers. It is not a signed statement of provenance.

## Shared endpoints and cutoffs

The ten pairs of shorter endpoints and longer prefixes reduce to seven distinct endpoints (ABCA, AC, ACB, BA, BAC, BCAB, CB). Each endpoint has 8,000 requests across the two sources, giving 56,000 distinct requests in the 80,000 matches. On these error-free starts, matching a longer path's bitdiff to its shorter endpoint would reveal the shorter outcome retrospectively. The audit checks this relationship only after prediction. The scoring inputs for S and U exclude both bitdiff and all observations from other paths. See check_path_inputs.py for the separate path check.

In boundary_checks.json, ties_across_ranks_10_11 counts queues, whereas new_failures_from_zero_change_boundary_ties counts selected requests. A boundary tie has the same score on both sides of rank ten. The tie check verifies the ordering against the preserved integer priorities. It does not replace the priorities or rerun selection under a new rule.
