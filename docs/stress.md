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
