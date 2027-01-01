# Two-center FLAIR evaluation

Does a learned segmentation rule transfer between institutions better than
an intensity cutoff? The weighted model improved on the cutoff at UCSF.
At UPenn the difference in mean Dice was close to zero. The model recovered
a larger share of the reference region while including more surrounding tissue.
This retrospective benchmark cannot establish clinical utility.

## Cohorts and attribution

Both collections are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The following are the data citations requested by The Cancer Imaging Archive.

- Calabrese, E., Villanueva-Meyer, J., Rudie, J., Rauschecker, A., Baid, U.,
  Bakas, S., Cha, S., Mongan, J., Hess, C. (2022). The University of
  California San Francisco Preoperative Diffuse Glioma MRI (UCSF-PDGM)
  (Version 5) [dataset]. The Cancer Imaging Archive.
  https://doi.org/10.7937/tcia.bdgf-8v37
- Bakas, S., Sako, C., Akbari, H., Bilello, M., Sotiras, A., Shukla, G.,
  Rudie, J. D., Flores Santamaria, N., Fathi Kazerooni, A., Pati, S.,
  Rathore, S., Mamourian, E., Ha, S. M., Parker, W., Doshi, J., Baid, U.,
  Bergman, M., Binder, Z. A., Verma, R., … Davatzikos, C. (2021).
  Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo
  Glioblastoma (GBM) patients from the University of Pennsylvania Health
  System (UPENN-GBM) (Version 2) [Data set]. The Cancer Imaging Archive.
  https://doi.org/10.7937/TCIA.709X-DN49

Original descriptions and usage terms are on the [UCSF](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/)
and [UPenn](https://www.cancerimagingarchive.net/collection/upenn-gbm/) pages.
See also the [UCSF paper](https://doi.org/10.1148/ryai.220058) and
[UPenn paper](https://doi.org/10.1038/s41597-022-01560-7).

Files came from pinned MedOtter mirrors of the [UCSF structural subset](https://huggingface.co/datasets/MedOtter/UCSF-PDGM/tree/e9372219cf1cd2fdd52260cd45f7514b4aa7638e)
and [UPenn release](https://huggingface.co/datasets/MedOtter/UPENN-GBM/tree/662f85bd477f2f6306c0702d2e44301b716ae45c).
Checksums establish agreement with those mirrors. We did not independently
compare the bytes with TCIA archives. The input pipeline takes FLAIR and
expert-reviewed tumor annotations only. Both sites used computer-assisted
annotation with expert correction. UPenn's automated-only masks and repeat
visits are excluded. Expert-reviewed cases may differ from the rest of its
collection. The cohorts differ in disease mix as well as institution.

## Reproduce

Use the [Python environment](../README.md#run-locally) and a private directory
with at least 4 GB free beyond dependencies. Review the terms above first.
These commands access public data only during the first step. Keep all
downloads, local identifiers, checkpoints and exports out of version control.

```bash
umask 077
python -m volume.sources data/real
python -m volume.transfer prepare data/real
python -m volume.quality data/real
python -m volume.transfer run data/real runs/site17 --seed 17
python -m volume.transfer run data/real runs/site23 --seed 23
```

Each run writes two checkpoints and an aggregate report. Use fresh run paths.
Compare the reports to [seed 17](../results/transfer/seed-17.json) and
[seed 23](../results/transfer/seed-23.json), allowing timing variation.
To redraw the reference chart run `python -m volume.site_plot`.
The reference inputs used 1.8 GiB compressed plus 442 MiB of pooled arrays.
Training one model took 62–70 seconds on a single CPU thread in the original
concurrent runs. Network speed and NIfTI decompression affect preparation.

For inference on a compatible preprocessed scan use the transfer command.

```bash
python -m volume.transfer infer runs/site17/combined.pt /private/flair.nii.gz /private/output
```

This path requires the same skull stripping, registration, grid and FLAIR
contrast as training. Header checks cannot validate registration quality.
It writes a binary mask, sigmoid scores, saliency, Grad-CAM and deletion
diagnostics. Scores are uncalibrated. Repeating coarse values onto the input
grid does not restore fine detail. Only use trusted files and checkpoints.

## Design and leakage checks

The [pre-training plan](protocol.md) fixes the site boundary. Sorted hashes
of UCSF folder names allocate 395 cases for training, 50 for threshold
selection and 50 for internal evaluation. All 147 UPenn cases remain external.
All 1,284 selected files matched their SHA-256 digests. No pair failed grid
or label checks. No identical pooled normalized FLAIR inputs occurred.
An additional [quality audit](../results/transfer/quality.json) found a maximum
Pearson correlation of 0.675 between training and external 8 mm thumbnails.
Correlation is a screening heuristic. It cannot guarantee that subjects
with different identifiers never attended both sites.

All 642 references contain lesions. Specificity on healthy subjects cannot
be estimated. The two sites do not represent the population of Kazakhstan.
The [regional protocol](kazakhstan.md) remains a separate future study.

## Model and scoring

1. Check 240 × 240 × 155 arrays, millimeter units, expected affine and labels
   in {0, 1, 2, 4}. Combine positive labels. Standardize each volume over its
   nonzero voxels. Preserve original zeros. Pad five superior slices with
   zeros, then average disjoint 4³ blocks into 60 × 60 × 40 inputs.
2. Train the same residual MONAI 3D U-Net as in the [phantom study](research.md)
   on whole pooled volumes. Use two shuffled epochs, one volume per update,
   790 AdamW updates, learning rate 0.003 and gradient norm cap 5. Each block's
   soft target is its positive voxel count divided by 64. Padding contributes
   background to training, including one fully padded plane. Compare BCE
   against weight-12 positive BCE plus soft Dice. This joint comparison cannot
   isolate the effect of weighting from that of the Dice term.
3. Maximize mean validation Dice, breaking ties toward lower thresholds.
   The intensity grid spans 0.5 to 4 in steps of 0.5. The sigmoid grid uses
   0.05, 0.1 through 0.9 in steps of 0.1, and 0.95. Freeze before testing.
4. A positive block predicts all its valid native voxels. For each block
   let c be its reference count and m its binary prediction. Sum m·c for
   true positives, c for reference volume and m·v for predicted volume.
   Valid counts v are 64, 48 in the last partial plane and zero in the padded
   plane. This exactly scores nearest-neighbor expansion against the 1 mm
   reference. The tests compare both implementations.
5. Average metrics across subjects. Use 2,000 paired subject resamples with
   replacement and percentile intervals, seed 17. Training seed 17 is the
   default run. Seed 23 checks sensitivity on the same subjects. The seeds
   vary initialization and training order. Bootstrap and deletion seeds stay
   fixed. Intervals condition on fitted weights and do not include uncertainty
   from threshold selection, other institutions or training seeds.

## Results

| Training seed | Arm | Threshold | Validation Dice | UCSF Dice | UPenn Dice | UPenn IoU |
|---|---|---:|---:|---:|---:|---:|
| Both | Intensity | 1.5 | 0.507 | 0.509 | 0.731 | 0.595 |
| 17 | BCE | 0.20 | 0.658 | 0.609 | 0.627 | 0.482 |
| 17 | Weighted BCE + Dice | 0.90 | 0.731 | 0.707 | 0.729 | 0.589 |
| 23 | BCE | 0.30 | 0.574 | 0.565 | 0.488 | 0.348 |
| 23 | Weighted BCE + Dice | 0.95 | 0.631 | 0.640 | 0.723 | 0.590 |

At seed 17 the weighted model's paired Dice difference against intensity
was +0.198 [0.132, 0.270] at UCSF and −0.002 [−0.016, 0.013] at UPenn.
The external difference against BCE was +0.102 [0.089, 0.117].
Seed 23 also had an external interval crossing zero against intensity.
This does not establish equivalence. The weighted model's mean UPenn
prediction occupied 96.8 mL versus 79.2 mL for the reference. Recall
improved from 0.712 to 0.870 over intensity while precision fell from
0.783 to 0.649. Averaging those two numbers cannot recover mean Dice.

| UPenn reference volume | Cases | Intensity Dice | Weighted Dice, seed 17 |
|---|---:|---:|---:|
| Below 50 mL | 54 | 0.639 | 0.612 |
| 50 to below 100 mL | 49 | 0.772 | 0.776 |
| At least 100 mL | 44 | 0.799 | 0.821 |

Small lesions remain a weakness. Eight weighted predictions had Dice below
0.5 at seed 17, rising to 16 at seed 23. The second run reached the upper
threshold grid boundary. Any future grid changes or model selection require
a new evaluation cohort. Mean external forward time including thresholding
was 24.5 ms at seed 17, excluding loading, pooling, export and attribution.

## Explanation checks

The [fixed-region deletion test](explain.md) covers the complete pooled
volume here. The fully padded plane cannot enter the target. At seed 17
all 147 external predictions were nonempty. Replacing 5% of nonzero blocks
with zero reduced mean target logits by 15.81 for saliency, 17.63 for
Grad-CAM and 0.76 for random deletion. Paired excess drops over random were
15.05 [14.63, 15.48] and 16.87 [16.23, 17.51]. A high drop tests sensitivity
to perturbation. It cannot validate clinical reasoning or rule out reliance
on scanner artifacts. Compare within each model because logit scales differ.

## Verification record

A fresh seed-17 training run on the same prepared data reproduced every
weight tensor of both models exactly. All non-timing fields in the aggregate
report matched. For the first held-out case at each center, direct overlap
against the original label volume agreed exactly with block-count Dice and
IoU after NIfTI export. Automated tests exercise the export contract on
generated arrays. CI has no need to download medical records.

The [normalization correction](stress.md) changed the CAM layer after
the original study. Both MRI deletion analyses were replayed from the
original checkpoints. Only CAM fields changed. We retained the original
timings after checking all non-timing, non-CAM fields for exact equality.
