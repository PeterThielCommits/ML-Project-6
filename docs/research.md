# Measuring the cost of suppressing false positives

## Design

A whole-lesion mask occupies just 0.301% of test voxels on average.
Predicting background everywhere would yield 99.699% voxel accuracy.
The primary measure is subject-mean Dice. For true positives T, false
positives P and false negatives N, Dice is 2T/(2T+P+N), and IoU is
T/(T+P+N). If both regions are empty, both scores are one. A single
false-positive voxel on an empty case brings both to zero. We also report
positive-case Dice and the number of empty scans with any false positives.

The generator uses separate indices 0–31 for training, 32–39 for validation
and 40–59 for testing. All arms share these indices. This is a controlled
test of learning dynamics within one distribution. The same geometry and
contrast assumptions inform every split. See the [data contract](data.md).

## Ablation and optimization

Each seed resets initial weights and Python crop sampling for each arm.
An update samples a subject uniformly with replacement. Half the time,
when foreground exists, center a crop on a uniformly sampled foreground
voxel and clamp to the field of view. Otherwise choose a uniform crop.
Training pads small inputs on the high side with zeros. Default phantoms
fit one 32³ patch, so this study does not measure a crop-sampling effect.

Use 200 AdamW updates, one patch per step, learning rate 0.003, weight decay
0.01, gradient norm cap 5, no early stopping. For logits z, let p = sigmoid(z),
g be binary truth and w the positive weight. Compute BCE in logit space.

$$L_w = -\\frac{1}{n}\\sum_i [w g_i\\log p_i+(1-g_i)\\log(1-p_i)]$$

$$L_D=1-\\frac{2\\sum_i p_i g_i+1}{\\sum_i p_i+\\sum_i g_i+1}$$

| Artifact | Objective | Validation threshold by seed 17 / 23 / 41 |
|---|---|---|
| intensity | standardized intensity | 3 / 3 / 3 |
| bce.pt | L₁ | 0.1 / 0.1 / 0.1 |
| dice.pt | L₁ + L_D | 0.5 / 0.3 / 0.3 |
| combined.pt | L₁₂ + L_D | 0.95 / 0.7 / 0.9 |

The positive weight 12 is a fixed heuristic. The smoothing constant bounds
the Dice denominator and gives an empty patch a finite gradient. Compare
objectives by held-out overlap, never by raw loss magnitude. Thresholds
maximize validation mean Dice over 1–5 integer z-scores or probabilities
0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99. Ties favor the first threshold.
BCE reaches the lower grid boundary, so another grid might improve it.
This comparison includes the effects of threshold selection.

## Inference and uncertainty

Each full volume uses one pass or Gaussian-weighted overlapping logits,
followed by sigmoid and a fixed threshold. Noise stress adds independent
Gaussian noise with standard deviation 0.5 to nonzero standardized voxels
after preprocessing, using the same draws for all arms within each seed.
It models one sensitivity axis. It cannot simulate acquisition or site drift.

For each of 20 cases average Dice across the three seeds first. Draw 2,000
paired samples of 20 case differences with replacement, seed 17. Use the
2.5th and 97.5th percentiles of sample means. The [aggregate](../results/summary.json)
conditions on the fitted models. Individual study files also provide
within-seed intervals. Repeated fits do not create 60 independent subjects.
Comparisons are exploratory, with no multiplicity adjustment.

## Error analysis

Weighting improves Dice over BCE + Dice by 0.076 [0.018, 0.137] averaged
over seeds, but loses 0.041 at seed 17. At that seed the 0.95 cutoff
retains only 73 of 212 target voxels on phantom 45 and makes zero spurious
predictions there. Precision alone hides that undersegmentation. At seed 41
phantom 51 has 15 detected and 28 missed voxels. A subsequent study should
prespecify lesion-size strata and bound missed volume in threshold selection
on fresh development data.

The [deletion audit](explain.md) supports the directional sensitivity
hypothesis on average. The demo slice uses the first test case at maximal
reference area for display only. The target and patch are selected from
predictions alone. The reference cannot influence the gradient. The maps
can still follow distractors or exploit the simulator.

## Performance and operations

Measured under Linux, AMD EPYC 9V74, one Torch thread, Python 3.12.14,
PyTorch 2.8.0 CPU and MONAI 1.5.1. Three studies took 12.68–13.47 s each
inside the study function before explanation and plotting. Peak process
RSS by that point reached 381,404 KiB. Mean weighted-model latency was
5.99 ms and mean per-seed p95 was 7.36 ms per 32³ volume after validation
warm-up, including thresholding and excluding loading and explanation.
Intensity took 0.032 ms on average. These are small-sample wall times on a
shared host. They do not predict hospital throughput. Sliding windows bound
activation memory while input volumes and output accumulators remain in RAM.
Real scans are reloaded per sampled patch to avoid caching the cohort.

Treat manifests, NIfTI files and checkpoints as trusted local inputs.
Weights-only deserialization and strict state loading do not limit allocation
or decompressing a large image. Keep the CSV and volumes immutable during a
run. The checkpoint embeds a snapshot digest, schema, widths, patch size,
threshold, library versions and seed. Retain the exact Git revision alongside
it. Use a new output directory for each run and restrict access to derived
maps and even per-case metrics. No service, telemetry or patient upload is
included. Reject nonfinite outputs and incompatible schemas. Quarantine runs
with grid shifts, empty-mask spikes or poor held-out overlap. To reproduce
a prior result restore the matching code, environment, inputs and checkpoint.
No run here qualifies for clinical release.
