# Project brief

## GitHub About

Reproducible MONAI 3D U-Net study for FLAIR lesion segmentation with NIfTI validation, loss ablations, bootstrap intervals and saliency/Grad-CAM deletion checks on public UCSF and UPenn MRI plus synthetic controls.

## Abstract

Rare target voxels make segmentation accuracy difficult to interpret.
We paired an intensity rule with three loss configurations of a residual
3D U-Net on 60 procedural volumes. On 20 held-out volumes, averaging three
training seeds, weighted BCE plus soft Dice achieved 0.775 Dice versus 0.504
for BCE. Intensity thresholding achieved higher Dice on lesion-positive
cases, while producing more false alarms on negative cases. The difference
in overall Dice between the weighted model and intensity was uncertain.
Removing high-saliency voxels reduced target logits more on average than
random deletion. This experiment provides a reproducible stress test and
a protocol for external evaluation in Kazakhstan. A separate [two-center study](transfer.md) evaluated 642 public MRI scans.
On the 147 external cases, the weighted model achieved 0.729 Dice against
0.731 for intensity with higher recall and lower precision.

## Resume

Built and tested a CPU MONAI pipeline for binary 3D segmentation with
subject-level NIfTI validation, sliding-window inference and paired
attribution controls. Evaluated cross-site transfer on 642 public MRI scans
from UCSF and UPenn with paired bootstrap intervals and lesion-size analysis.

## Interview preparation

| Question | What to demonstrate |
|---|---|
| Why 3D? | Derive convolution cost, explain skip connections, through-plane features and anisotropic voxels. |
| What does class weighting change? | Derive the weighted BCE gradient and optimum from the literature notes. Explain how threshold selection interacts with it. |
| Why can rankings reverse? | Compute Dice and IoU from confusion counts, including both-empty masks. Recompute means after excluding negative scans. |
| Where can leakage enter? | Trace pseudonyms, duplicate arrays, per-scan normalization and the validation-only threshold grid. |
| Why pair bootstrap samples? | Preserve within-case correlation. Explain why seed repeats cannot replace independent patients. |
| What does Grad-CAM explain? | Differentiate a fixed region score. Describe interpolation, coarse resolution, off-distribution deletion and the empty prediction fallback. |
| What would block deployment? | Discuss domain shift, spatial metadata, privacy, annotations, prospective validation and rollback. |

For a practical defense, use the seed-17 JSON to reconstruct phantom 45's
Dice, then explain why changing its threshold after observing that error
would invalidate a confirmatory evaluation.
