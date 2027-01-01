# 3D Medical Volume Segmentation with Explainability

A CPU research pipeline for binary whole-lesion segmentation from skull-stripped
FLAIR MRI. It trains a residual MONAI 3D U-Net, compares loss functions against
an intensity rule, and tests saliency and Grad-CAM by deleting voxels.

**Evidence boundary.** All reported experiments use procedural phantoms.
No patient MRI was supplied or evaluated. This software has no clinical
validation and must not guide diagnosis or treatment.

![First held-out synthetic case with reference, prediction and attribution maps](results/slice.png)

## What the experiment found

A few bright distractors can fool an intensity threshold. Can spatial context
and imbalance-aware training suppress those false positives without losing
lesion coverage? The answer depends on the denominator.

| Method | Dice | IoU | Dice on positives | Dice with noise | False alarms / 9 negative runs |
|---|---:|---:|---:|---:|---:|
| Intensity | 0.710 | 0.620 | **0.836** | 0.682 | 9 |
| U-Net · BCE | 0.504 | 0.365 | 0.593 | 0.507 | 9 |
| U-Net · BCE + Dice | 0.699 | 0.588 | 0.704 | 0.702 | 3 |
| U-Net · weighted BCE + Dice | **0.775** | **0.658** | 0.755 | **0.761** | **1** |

Each seed sees the same 17 positive and 3 negative test volumes. A correct
empty prediction scores 1. The weighted model wins on overall mean Dice,
yet trails the intensity rule on positive scans. Its paired Dice advantage
over intensity is 0.064 with a 95% bootstrap interval of [−0.079, 0.240].
**There is no clear evidence of superiority over intensity.** The interval
for the improvement over BCE is [0.162, 0.408]. These intervals condition on
this simulator and these three seeds.

![Held-out Dice by training seed and training loss trajectories](results/comparison.png)

## Run locally

Use Linux x86-64, Python 3.12, GNU Make and a CPU. Allow 2 GB of disk for
the environment and wheel cache. No dataset, credentials or GPU are needed.

```bash
git clone https://github.com/PeterThielCommits/ML-Project-6.git
cd ML-Project-6
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c requirements.lock
make check
make demo
```

Open `runs/demo/slice.png` and inspect `study.json` and `deletion.json`.
To reproduce all three seeds and both figures, run `make research` in the
same environment. Compare `runs/report/summary.json` with the
[reference summary](results/summary.json). Timing varies. The slice is in
`runs/seed-17/`. Each output directory must be new to protect prior runs.
For an independent rerun use `python -m volume study --out runs/repeat`.

## Train and infer on authorized data

Prepare a [subject-level CSV and paired NIfTI files](docs/data.md). The
example below illustrates a larger experiment. Its budget and patch size
have not been validated on patients. Keep all artifacts on protected storage.

```bash
python -m volume study --manifest /private/cohort.csv --size 64 --width 16 \
  --steps 5000 --seed 17 --out /private/trial
python -m volume infer --checkpoint /private/trial/combined.pt \
  --image /private/new/flair.nii.gz --out /private/prediction
```

Inference writes probability, binary mask, saliency and Grad-CAM NIfTI files
plus `checks.json`. Probability denotes sigmoid output, with no reliability
calibration. Only the patch around the maximum response is explained.
Zeros outside it mean unexamined. Patch and blended predictions may differ.
The study automatically audits the weighted model, even when another arm wins.
Real-data runs omit the slice figure. Never use the phantom weights for care.

## How it works

1. [Data](volume/data.py) validates subject separation, voxel grids and labels.
   Each scan uses its own nonzero mean and standard deviation. All positive
   segmentation labels merge into one region.
2. [Learning](volume/core.py) uses encoder widths 8, 16, 32, two stride-2
   transitions, residual units and skip connections. The combined objective is
   weighted binary cross-entropy plus one minus smoothed soft Dice.
3. [Evaluation](volume/study.py) selects thresholds on validation data and
   measures subject-level overlap on held-out volumes. Larger scans use
   Gaussian blending over windows with 50% overlap.
4. [Attribution](docs/explain.md) fixes the predicted region and measures
   the mean logit drop after removing the highest-ranked 5% of nonzero voxels.
   Across 52 nonempty predictions the mean drops were **4.439** for saliency,
   **1.416** for Grad-CAM and **0.042** for random deletion. Eight fallback
   explanations were excluded. These are sensitivity checks, not proof that
   the maps capture anatomy.

## Research record

- [Study design, mathematics, timings and failure analysis](docs/research.md)
- [Literature and BraTS label semantics](docs/literature.md)
- [Kazakhstan feasibility study](docs/kazakhstan.md) covering two oncology
  catalogs and a proposed held-out site protocol. No eligible local paired
  dataset was confirmed. Local accuracy remains unknown.
- [Research abstract, portfolio text and interview guide](docs/brief.md)
- [Initial plan and completion record](PLAN.md) · [Tests](tests) · [Raw results](results)

Next experiments should evaluate scanner shifts on authorized multi-site data,
separate tumor subregions, and test whether maps change after weight randomization.
To cite this work, use *3D Medical Volume Segmentation with Explainability*,
PeterThielCommits/ML-Project-6, the exact Git revision and experiment seed.
Cite the original methods and any external cohort separately.
