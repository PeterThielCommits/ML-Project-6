# Two-center protocol

Fixed before training or evaluation. Use only public CC BY FLAIR images
with reviewed tumor masks from UCSF-PDGM and UPenn-GBM. Do not pool other
BraTS releases because patients may recur across releases. Retain only
UPenn baseline scans with expert labels. Use the whole positive region.

Rank UCSF subjects by SHA-256 of the UTF-8 folder ID. Reserve the first 50
for testing, the next 50 for threshold selection and the remaining 395 for
training. Keep all 147 UPenn cases external. No adjustment to the external
distribution. Reject duplicate scans and geometry errors. Report exclusions
before modeling if integrity checks require a protocol change.

Fit a compact 3D U-Net on 4 mm pooled standardized intensities with
fractional tumor coverage targets. Compare BCE, weighted BCE plus soft Dice
and a standardized intensity rule. Choose one threshold per method on
validation Dice. Use the same model initialization and case order for both
training objectives. Primary endpoint is mean native-grid whole-lesion Dice
on UPenn. Secondary endpoints include IoU, precision, recall, paired subject
bootstrap intervals, size strata and attribution deletion sensitivity.
Report failures and retain synthetic results separately. No patient images,
identifiers, individual scores or trained weights in version control.
