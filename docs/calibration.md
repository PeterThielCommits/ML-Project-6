# Do whole-lesion scores transfer as probabilities?

This retrospective analysis follows the [two-center study](protocol.md).
The segmentation results were already available when we designed this
diagnostic. The aim is to estimate the frequency of a **positive native
voxel** conditional on a model score, not the probability a person has cancer.

Freeze the seed-17 combined-loss checkpoint. Fit a positive affine logit
map on the 50 UCSF validation subjects only, minimizing native binary log
loss. Keep all 50 other held-out UCSF volumes and all 147 UPenn volumes
for evaluation. Do not change segmentation thresholds or model weights.
Expect lower external log loss after recalibration. Evaluate Brier score,
ten-bin expected calibration error (ECE), and reliability curves alongside
log loss. Compare paired subject differences with 95% bootstrap intervals.
Check sensitivity to bin count and to exclusion of zero-valued input blocks.

## Estimator and scoring

Each 4 mm block shares a single logit $z$. For a native block of $n$
voxels with $k$ positive labels, fit $p=\sigma(az+b)$ with $a>0$ using
damped Newton steps from $(1,0)$. Use double precision and stop when
both absolute log-loss gradient components per voxel fall below $10^{-10}$.
The map follows [logistic recalibration](https://doi.org/10.1186/s12916-019-1466-7).
An intercept allows for prevalence bias from the positive class weight.

For each score sum block contributions and divide by the total native
voxel count. The final valid plane contains 48 voxels per block instead
of 64. Drop the extra padded plane. Count every native voxel exactly once.

| Score | Block contribution |
|---|---|
| Log loss (nats) | $-k\log p-(n-k)\log(1-p)$ |
| Brier | $k(1-p)^2+(n-k)p^2$ |

Using squared error against $k/n$ alone would omit within-block label
variation. For ECE, add up the absolute differences between total predicted
and observed positive counts **within each bin**, then divide by total
voxel count. Include 1 in the last bin. Report both the mean of per-person
ECE and ECE pooled across people. Opposite errors can cancel in pooled ECE.
Curves omit points supported by fewer than five people. ECE retains all bins.

Resample subjects as paired units with replacement 2,000 times (seed 17)
for percentile intervals on mean within-subject changes. These intervals
condition on the fitted network and calibrator. They exclude variability
from fitting, model choice and site selection.

## Replay

Follow the transfer setup in the [README](../README.md) to prepare the
verified cache and train the seed-17 checkpoint. Use a fresh output path.

```bash
OMP_NUM_THREADS=1 python -m volume.calibration data/real runs/transfer/combined.pt runs/calibration
python -m volume.calibration_plot runs/calibration
python -m pytest -q tests/test_calibration*.py
```

Only the aggregate JSON is needed to regenerate the figure in an empty
working folder containing a copy of that file. Keep caches and weights private.
