# Research protocol and delivery gates

The initial main branch contains only a title. We study whether imbalance-aware
training improves binary whole-lesion segmentation from one aligned FLAIR
volume, and whether influential voxels survive an equal-budget deletion test.
No patient data arrived with this repository. Use independent synthetic brain
phantoms first and keep external validation separate.

1. Audit source, access and data rights. Review 3D U-Net, overlap objectives
   and gradient attribution. Verify Kazakh sources and record missing evidence.
2. Validate NIfTI pairs and subject partitions before training. Normalize
   nonzero tissue per scan. Keep test labels out of threshold selection.
3. Compare an intensity rule and MONAI 3D U-Net with BCE alone versus
   Dice plus weighted BCE. Hold initial weights, sampling and steps fixed.
   Expect higher mean subject Dice with the combined loss. Report negative
   findings and bootstrap paired differences across subjects.
4. Stress with added noise. Compare mean foreground logit change after
   deleting salient versus random voxels. Expect larger drops for saliency.
   Treat instability and false positives on empty scans as failure modes.
5. Measure CPU latency and memory, target a demo under two minutes.
   Bound training memory with crops and use sliding windows at evaluation.
6. Require finite outputs, metric edge tests, split rejection, checkpoint
   round trip, deterministic CPU replay, plots, independent review and CI.
   Publish via PR. No clinical promotion without external validation.

## Completion record

The audit, literature review, phantom experiment, NIfTI integration tests,
profiling, plots and security review are complete. The review led to
phantom-only image previews, private output directories, spatial unit checks
and padding-aware explanation targets. See docs/research.md for findings
and docs/kazakhstan.md for the data availability assessment. Clinical
evaluation remains out of scope until an authorized cohort is available.
GitHub records the publication, automated checks and merge state in the PR.

## Follow-up on public MRI

The [two-center protocol](docs/protocol.md) and [evaluation](docs/transfer.md)
extend the phantom work with public data from UCSF and UPenn. The second
training seed tests sensitivity. No prospective or Kazakhstan validation
has been performed. The real-data and phantom model formats are distinct.
