# Stress testing a single synthetic checkpoint

## Protocol

Hold the seed 17 combined objective model and validation threshold fixed.
Use phantom-v1 cases 40–59 once per condition. The reference mask is the
clean prediction, with the maximum-logit voxel as attribution target when
empty. No test annotation selects an attribution target. Use the same
target coordinates throughout, reflecting them with the input when needed.

We expect mild noise to preserve segmentation better than severe noise,
and trained-model maps to resemble their clean counterparts more closely
under mild noise than after full parameter reinitialization. Test a spatial
gain ramp and reflection separately. Neither operation is data augmentation
at test time. Report all cases, missing map denominators and paired Dice
changes. This is an exploratory analysis on a previously evaluated test set.

## Reproduction

From the project root with the locked CPU environment, use fresh directories.
Skip training if the reference combined checkpoint already exists.

```bash
export OMP_NUM_THREADS=1
python -m volume study --seed 17 --steps 200 --out runs/seed-17
python -m volume.stress runs/seed-17/combined.pt --out runs/stress
cmp results/stress/metrics.json runs/stress/metrics.json
cp results/stress/legacy.json runs/stress/
python -m volume.stress_plot runs/stress
```

The combined model uses width 8, 32³ patches and threshold 0.95. The script
checks the synthetic snapshot, seed and patch size. Supply the correct loss
arm explicitly through the checkpoint path. The legacy file records the same
command with the preceding implementation of `volume/explain.py` before the
instance normalization fix. Both runs used the same checkpoint. A second CPU
run with the corrected code reproduced the JSON byte for byte in our
environment. Floating-point results can vary between systems.

## Measurements

![Synthetic mask and attribution comparisons](../results/stress/stability.png)

| Condition | Truth Dice | Positive Dice | Mask agreement | Saliency cosine | CAM cosine | Old CAM cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | .732 | .685 | 1 | 1 | 1 | 1 |
| Noise 0.1 | .730 | .682 | .995 | .989 | .999 | .372 |
| Noise 0.5 | .718 | .668 | .963 | .953 | .990 | .504 |
| Gain ramp | .728 | .680 | .981 | .993 | .998 | .297 |
| Reflection | .681 | .684 | .708 | .699 | .847 | .436 |
| Random weights | .043 | .051 | .027 | .559 | .458 | .457 |

Each number averages 20 case scores except positive Dice (17). Agreement
means Dice with the clean prediction. Two empty masks score one. One of
three negatives became a false positive under reflection, accounting for
most of the mean Dice loss despite similar positive-case performance. Three
clean predictions used the fallback target. Map similarity uses cosine over
the entire aligned grid. Blank maps yield missing values, with none here.
The [individual records](../results/stress/metrics.json) include IoU and
full-grid mean absolute probability change, which background can dilute.

Both noise levels scale the same Gaussian draw on nonzero standardized tissue
(seed 17 plus zero-based test position). Mild minus severe Dice was +.0119
(95% paired percentile interval +.0044 to +.0200). The linear gain varies
from 0.7 to 1.3 along the final axis after normalization. The reflection
reverses the first spatial axis, then outputs are realigned. A fresh U-Net
(seed 317) shares the architecture, clean inputs, threshold and targets.

The [old layer](../results/stress/legacy.json) preceded instance normalization,
where mean gradients cancel in exact arithmetic. Switching to the
[normalized features](explain.md) left masks and saliency unchanged.
For mild noise versus random weights, the paired change in cosine was
+.541 for corrected CAM (95% interval +.518 to +.563) and +.430 for
saliency (+.416 to +.442). Intervals resample cases 2,000 times with seed 17,
conditional on one model and one random initialization. No adjustment for
multiple comparisons was made.

This diagnostic prompted the layer correction on the same cases. Confirmation
requires new data and seeds. Shared targets, interpolation and coarse map
resolution can inflate agreement. Neither stability nor parameter sensitivity
establishes faithful localization. These perturbations probe normalized arrays
and do not model scanner physics or patient outcomes.
