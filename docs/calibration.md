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
