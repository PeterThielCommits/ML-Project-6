# Boundary and volume errors

Two segmentations with similar Dice can disagree in different ways. On UPenn
the seed-17 U-Net recovered more of the reference than an intensity rule, but
predicted more tissue beyond it. The mean of the subject-level 95th percentile
boundary errors improved while the fraction within 2 mm fell.

![Mean missed and excess tissue per case by site and method](../results/geometry/volumes.png)

## Reproduction

After [preparing both public cohorts and training](transfer.md#reproduce),
use the same environment and preserved trial directories. No label volumes
are exported by these commands. Run the chart command from the repository
root to redraw the figure from the committed aggregates.

```bash
python -m volume.geometry data/real runs/site17 > runs/geometry17.json
python -m volume.geometry data/real runs/site23 > runs/geometry23.json
python -m volume.geometry_plot
```

The program verifies source indexes, derived data hashes and original
mask digests. It expands held-out predictions to 1 mm, checks Dice against
cached block counts for every case, and reconciles site averages with the
trial. Thresholds remain fixed at their original validation values. No
cases were lost to missing surfaces for either seed.

To compare a single local binary mask with an expert mask, run
`python -m volume.mask_metrics prediction.nii.gz reference.nii.gz`.
Keep the output private. Both volumes must be 3D with identical grid,
millimeter units and orthogonal axes. Rotations and anisotropic spacing
are supported. Positive reference labels 1 through 4 merge into a single
target. The tool does not register images or select a threshold.

## Definitions

A surface consists of foreground voxel centers with a background neighbor
across any of six faces. Outside the field of view counts as background.
Distances use the nearest opposing point in physical space in each direction.
Let A and B be the two arrays of distances.

- **HD95** is the larger of the two directional 95th percentiles, using
  linear interpolation. Small distant islands can escape this statistic.
- **Mean surface distance** gives the two directional means equal weight.
- **Within tolerance** counts entries at or below 1, 2 or 4 mm across both
  arrays divided by their combined length. Each point gets one vote. This
  differs from area-weighted surface Dice, particularly on anisotropic inputs.
- **Volume bias** equals excess minus missed tissue. Absolute volume error
  takes the absolute value per subject before averaging. Neither measures
  spatial agreement by itself.

If either surface is missing, distances and tolerance scores are null.
Report complete pairs and missing counts per measure. Suppress means
below five complete pairs. Empty versus empty still gives Dice and IoU of
one. Subject bootstrap intervals use 2,000 paired resamples and seed 17.

## UPenn findings

| Mean across 147 cases | Intensity | U-Net, seed 17 | Paired change, 95% interval |
|---|---:|---:|---:|
| HD95 (mm) | 41.36 | 18.98 | −22.37 [−25.97, −18.71] |
| Mean surface distance (mm) | 6.86 | 4.21 | −2.65 [−3.28, −2.04] |
| Within 2 mm | 63.05% | 49.89% | −13.16 pp [−15.9, −10.4] |
| Missed (mL) | 23.26 | 10.86 | −12.40 [−13.96, −10.97] |
| Excess (mL) | 10.13 | 28.44 | +18.32 [16.81, 19.78] |

A lower tail distance can coexist with fewer close matches. The weighted
model has fewer extreme errors by HD95, yet many boundary points sit more
than 2 mm away. Seed 23 also had lower mean HD95 (22.97 mm) and fewer
matches within 2 mm (54.3%) than intensity. The cases are shared across
seeds. See [seed 17](../results/geometry/seed-17.json) and
[seed 23](../results/geometry/seed-23.json) for both centers.

These exploratory measurements reflect coarse 4 mm predictions and expert
label variability. The tolerances have no established clinical cutoff here.
See [TCIA credits and transformations](transfer.md#cohorts-and-attribution).
