# 3D Medical Volume Segmentation with Explainability

A CPU research pipeline for binary whole-lesion segmentation from skull-stripped
FLAIR MRI. It trains a residual MONAI 3D U-Net, compares loss functions against
an intensity rule, and tests saliency and Grad-CAM by deleting voxels.

**Research use only.** We evaluated 642 public MRI studies across two US
centers, with 395 for training, 50 for validation and 197 held out. The
results cannot establish diagnostic safety or performance in Kazakhstan.

## Transfer between institutions

![Mean Dice and uncertainty for the UCSF and UPenn test sets](results/transfer/sites.png)

The same model that improved on intensity thresholding by 0.198 Dice at
UCSF had a difference of −0.002 at UPenn (95% paired interval −0.016 to
0.013). On the external cases it found more of the expert mask but also
included more extra tissue.

| UPenn test, 147 scans · seed 17 | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Intensity cutoff | 0.731 | 0.595 | 0.783 | 0.712 |
| U-Net · BCE | 0.627 | 0.482 | 0.546 | 0.773 |
| U-Net · weighted BCE + Dice | 0.729 | 0.589 | 0.649 | 0.870 |

A second training seed gave external Dice 0.723 with the combined loss.
Both runs trained on 4 mm blocks and scored expanded predictions against
the full 1 mm annotations. All reference masks contained lesions.

**[Reproduce the MRI study](docs/transfer.md)** · [Protocol](docs/protocol.md)
· [Cohort checks](results/transfer/quality.json) · [Seed 17](results/transfer/seed-17.json)
· [Seed 23](results/transfer/seed-23.json)

Data from TCIA under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Calabrese et al., [UCSF-PDGM v5](https://doi.org/10.7937/tcia.bdgf-8v37)
and Bakas et al., [UPENN-GBM v2](https://doi.org/10.7937/TCIA.709X-DN49).
See [full attribution and transformations](docs/transfer.md#cohorts-and-attribution).
The repository includes aggregate MRI results only.

## What Dice misses

![Missed and additional volume for two models at both sites](results/geometry/volumes.png)

At UPenn, the seed-17 model missed 10.9 mL per scan on average versus
23.3 mL for intensity thresholding, but added 28.4 mL outside the expert
region versus 10.1 mL. Its mean HD95 fell from 41.4 to 19.0 mm, while the
fraction of boundary points within 2 mm of the opposite surface fell from
63.1% to 49.9%. These measures answer different questions. The distance
thresholds are exploratory and have no clinical acceptance meaning.

| Question | Check | Evidence |
|---|---|---|
| Is a custom CSV ready for training? | [Preflight](docs/preflight.md) validates pairs and flags suspicious inputs without printing paths. | [Injected defects](results/preflight/mixed.json) |
| How large are boundary errors? | [Native geometry](docs/geometry.md) compares each trial to the original 1 mm labels. | [Seed 17](results/geometry/seed-17.json) · [Seed 23](results/geometry/seed-23.json) |
| Are sigmoid scores reliable? | [Calibration](docs/calibration.md) fits on UCSF validation only. External Brier loss fell from 0.00494 to 0.00317. | [Reliability curves](results/calibration/reliability.png) |
| Do explanations respond to model changes? | [Synthetic stress tests](docs/stress.md) compare aligned masks and maps under perturbation and random weights. | [Stability chart](results/stress/stability.png) |

The stress test exposed an unstable Grad-CAM layer. Capturing normalized
features avoids channel gradient cancellation. All published deletion
measurements now use the corrected layer. The archived comparison keeps
the original failure visible. The correction did not change segmentation
predictions. Stability alone cannot validate clinical explanations.

These analyses revisit previously measured cases. See the [validation plan
and replay targets](docs/validation-plan.md) before interpreting the results.

## Synthetic controls

![First held-out synthetic case with reference, prediction and attribution maps](results/slice.png)

### What the phantom experiment found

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
the environment and wheel cache. The phantom demo requires no downloads beyond software dependencies.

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

## Custom NIfTI cohorts and sliding windows

For UCSF and UPenn use the [separate whole-volume commands](docs/transfer.md#reproduce). The two checkpoint formats are distinct.

Prepare a [subject-level CSV and paired NIfTI files](docs/data.md). The
example below illustrates a larger experiment. Its budget and patch size
have not been validated on patients. Keep all artifacts on protected storage.

```bash
python -m volume.preflight --strict /private/cohort.csv
python -m volume study --manifest /private/cohort.csv --size 64 --width 16 \
  --steps 5000 --seed 17 --out /private/trial
python -m volume infer --checkpoint /private/trial/combined.pt \
  --image /private/new/flair.nii.gz --out /private/prediction
```

Review any preflight warning before continuing. To score an aligned binary prediction privately, run `python -m volume.mask_metrics prediction.nii.gz reference.nii.gz`.

Inference writes probability, binary mask, saliency and Grad-CAM NIfTI files
plus `checks.json`. Probability denotes sigmoid output, with no reliability
calibration. Only the patch around the maximum response is explained.
Zeros outside it mean unexamined. Patch and blended predictions may differ.
The study automatically audits the weighted model, even when another arm wins.
Real-data runs omit the slice figure. Never use the phantom weights for care.

## How the patch and phantom workflow works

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
   Across 52 nonempty phantom predictions the mean drops were **4.439** for saliency,
   **3.284** for Grad-CAM and **0.042** for random deletion. Eight fallback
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

Next experiments should include independent sites and negative scans,
separate tumor subregions, and repeat the explanation checks across more models and external sites.
To cite this work, use *3D Medical Volume Segmentation with Explainability*,
PeterThielCommits/ML-Project-6, the exact Git revision and experiment seed.
Cite the original methods and any external cohort separately.
