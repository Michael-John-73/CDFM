# Feature, prediction and audit specification

## Image path

We used Python 3.12, PyTorch 2.7.1, CUDA 12.8, Pillow 12.0.0, libjpeg-turbo 3.1.2 and an NVIDIA GeForce RTX 5080. We converted each image to RGB and applied bilinear resizing to 256 by 256 pixels without automatic orientation changes or random cropping. We used the fixed MBRS EC_42 checkpoint with strength 1.0. We clipped the float32 RGB adapter output to [0,1] in float64 and rounded each value v with floor(255 v + 0.5). We stored each watermarked image in PNG and reopened it before starting the path. At every JPEG step we encoded the previous RGB image and reopened it in RGB. We disabled progressive mode and encoder optimization. A uses quality 95 and 4:4:4 chroma sampling. B and C use quality 70 and 50 with 4:2:0 sampling.

Each image group has two 256-bit payloads. A keyed seed separates the source, split, group and payload role. Every method and path reuses the same starting image for that payload. We excluded the reference bits from the predictor inputs. We decoded a one if the score exceeded 0.5 and a zero otherwise. For a request with a planned path of length T, the update uses the prefix of length T minus one.

## Feature order and precision

The arrays in `feature_schema.json` give the actual input order before appending the intercept term to the model specification. In the coefficient vector, index zero stores the intercept. S receives 19 path features, 29 start features and one raw recurrent prediction from seed 11. U appends seven pre-final margin values. Five operator slots use A, B, C order and zero padding. The other path features are length and the one-hot final operator.

The 29-dimensional state has the following entries in one-based order.

1. Entries 1–7 are empirical quantiles of the 256 float32 decoder scores. Entries 8–14 are quantiles of their absolute distances from 0.5. Entry 15 is the proportion above 0.5, and entry 16 is the mean score.
2. We mapped unsigned 8-bit RGB values to [0,1] by dividing by 255. We multiplied the column of RGB values by the matrix in `feature_schema.json` without adding channel offsets. We applied an orthonormal two-dimensional DCT to nonoverlapping 8 by 8 blocks of each resulting channel and removed each DC coefficient. Entries 17–23 are quantiles of the absolute AC coefficients pooled over channels and blocks. Entry 24 is the fraction with magnitude at most 1e-8.
3. For each block and channel we computed the average squared AC coefficient over 63 values. Entries 25 and 26 are the mean and population standard deviation of these energies across blocks and channels. Entries 27–29 are population variances over pixels for the normalized R, G and B channels.

We used float64 arithmetic for these reductions and linear interpolation at the zero-based position (n−1)q in the sorted sequence of n observations. We stored the state in float32, then promoted the selected columns to float64 for the logistic models. The seven margins are quantiles at 0, 0.1, 0.25, 0.5, 0.75, 0.9 and 1. BIT_DIFF uses the fraction of the 256 bit decisions that changed between the start and pre-final image.

## Fitting and ranking

We standardized the logistic inputs using fitting-set means and population standard deviations, substituting one for a scale at most 1e-8. We minimized mean binary cross-entropy plus 0.005 times the squared Euclidean norm of the slopes. The intercept had no penalty. The resulting ridge term in the gradient and Hessian uses the multiplier 0.01. The Newton stopping rule required a maximum absolute coefficient change below 1e-9 within 60 iterations.

For raw probability p we set z = min(1−1e-12, max(1e-12, p)). The calibrated score is sigmoid(a + b log(z/(1−z))). We fitted a and b by minimizing log loss on the independent COCO calibration cohort with b at least 1e-6. `calibration.csv` reports these coefficients. The shuffled control uses U's coefficients. By contrast, the diagnostic calibration intercept and slope in `panel_scores.csv` describe a separate test regression of the event on the logit of the calibrated score. We did not feed those diagnostic fits into the ranking.

We sorted scores in descending order, then used the ascending SHA-256 digest of a UTF-8 JSON array containing the tie salt, source, path, group and payload role. For a collision we used the ascending request identifier, a SHA-256 digest over the protocol, run, source, role, group, payload role and path. We used canonical compact JSON with no extra whitespace, no ASCII escaping of Unicode and no nonfinite numbers. For example, the compact input `["example-salt","COCO","CB","example-group","m1"]` uses fictitious identifiers. `feature_schema.json` contains both example digests. We used one tie order across scored methods. We fixed the rankings before generating the final labels.

## Reaggregation

Each contrast pools all payloads and paths in the given panel within a block, then averages the 40 paired block gains for that source. We used the 0.975 quantile of Student's t with 39 degrees of freedom. A positive gain favors U. The bootstrap draws 40 blocks with replacement within each source in 10,000 replicates using the same index vector across contrasts. The code in `recompute.py` reproduces the counter-based 32-bit generator with seed 20261213 and stream 25 for this sensitivity analysis. The lower and upper bootstrap endpoints use linear interpolation at the 2.5th and 97.5th percentiles. These are individual intervals.
