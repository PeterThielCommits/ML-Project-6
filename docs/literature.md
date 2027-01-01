# Evidence behind the experiment

Can a single FLAIR channel support whole-lesion segmentation when positives
occupy a small fraction of the volume? Can a local explanation identify inputs
whose removal changes the corresponding prediction? These questions require
different tests. The synthetic experiment tests the implementation under
controlled conditions. See the [separate patient-level study](transfer.md) for two US cohorts.

## Imaging target and external data

The [BraTS 2020 organizers](https://www.med.upenn.edu/cbica/brats2020/data.html)
describe four skull-stripped, co-registered MRI sequences at 1 mm isotropic
resolution, collected from 19 institutions. Their annotation protocol defines
necrotic and non-enhancing core (1), peritumoral edema (2), and enhancing tumor
(4). For this task use the FLAIR volume and the union of those labels. A
correct whole-lesion prediction can still completely miss the enhancing core.
High FLAIR signal also occurs outside tumors. Do not interpret this target as
a pathology diagnosis, a tumor-cell boundary or a subregion prediction.

Obtain authorization from the data provider before use. If a labeled training
release is available under its terms, split that release by patient and call
the result an internal test. The organizers withheld validation labels. Avoid
mixing yearly releases because patients can recur. Verify label conventions
for each release. The [BraTS 2021 benchmark](https://arxiv.org/abs/2107.02314)
illustrates how much broader a multimodal evaluation is. No official challenge
scores or comparisons can be inferred from this experiment.

## Design choices and falsification

- [Çiçek et al., 3D U-Net](https://arxiv.org/abs/1606.06650) extend U-Net
  into three dimensions. Through-plane context helps distinguish contiguous
  structures from isolated bright voxels. A model trained on isotropic crops
  may misinterpret thick slices. A 3D convolution scales roughly as
  `D H W k³ C_in C_out` multiply-adds at unit stride. Doubling all spatial
  dimensions multiplies activation storage by eight at fixed channel width.
  [UNETR](https://arxiv.org/abs/2103.10504) offers global interactions at the
  cost of quadratic attention over patch tokens. A compact CNN makes a paired
  CPU ablation feasible. Neither approach guarantees generalization.
- [Milletari et al., V-Net](https://arxiv.org/abs/1606.04797) motivate a Dice
  objective under imbalance. A soft overlap term couples voxels and can give
  little gradient on empty masks. BCE supplies local gradients. For logit
  `z`, label `y` and positive weight `w`, weighted BCE has derivative
  `(1 - y) sigmoid(z) + w y (sigmoid(z) - 1)`. With true posterior `p`,
  its expected optimum in probability space is `w p / (1 - p + w p)`.
  Thus a 0.5 cutoff can over-call lesions. This derivation applies to weighted
  BCE alone. Adding Dice changes the optimum. Compare false positives on
  negative scans and overlap on positive scans. A joint loss change cannot
  identify the separate contributions of weighting and overlap.
- [Simonyan et al.](https://arxiv.org/abs/1312.6034) differentiate a scalar
  score with respect to inputs. [Selvaraju et al.](https://arxiv.org/abs/1610.02391)
  aggregate feature maps with gradient weights. For segmentation, fix a target
  region before perturbation to avoid measuring a moving target. Large absolute
  gradients can reflect negative evidence. Deletion can introduce unrealistic
  intensity boundaries. [Adebayo et al.](https://arxiv.org/abs/1810.03292)
  show why attractive maps alone are unreliable. A follow-up should randomize
  learned weights and compare map similarity at the same target region, then
  repeat deletion with spatially matched controls and multiple replacement
  intensities. A positive score drop alone cannot establish clinical validity.
