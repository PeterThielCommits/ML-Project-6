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

## Observations and limitations

The validation fit gave $a=0.55652$ and $b=-1.81708$. Two CPU runs
produced byte-identical [aggregate results](../results/calibration/aggregate.json).
Values below compare raw and calibrated scores, respectively.

| Held-out cohort | Log loss | Brier | Mean subject ECE | Pooled ECE |
|---|---:|---:|---:|---:|
| UCSF (50) | 0.02095 → 0.01291 | 0.00441 → 0.00321 | 0.464% → 0.334% | 0.382% → 0.159% |
| UPenn (147) | 0.02802 → 0.01339 | 0.00494 → 0.00317 | 0.546% → 0.350% | 0.501% → 0.285% |

![Pooled reliability curves for native voxels](../results/calibration/reliability.png)

The paired external log-loss change was −0.01463 nats per voxel
(95% interval −0.01550 to −0.01378). The average calibrated probability
on UPenn was 1.172% versus 0.887% observed. The model still overestimates
lesion frequency in most external bins.

Background dominates the native grid. Restricting to nonzero pooled
inputs gave external pooled ECE of 2.645% raw and 1.019% calibrated.
This restriction approximates tissue support imperfectly because
standardized tissue can average to zero. The direction persisted with five
and twenty bins. These descriptive checks share the same evaluation cases.

The slope preserves ranking. No improved segmentation overlap follows
from this probability analysis alone. A raw threshold would also need
the same monotone transformation to preserve the mask. The fixed 4 mm
predictions cannot localize a lesion within a block. Results concern
these two US cohorts, one training seed and this preprocessing pipeline.
They do not establish calibration in Kazakhstan or clinical utility.
