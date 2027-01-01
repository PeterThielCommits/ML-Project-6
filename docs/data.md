# Data contract

## Local cohort

Use approved, de-identified, skull-stripped FLAIR volumes and co-registered
expert masks. Keep the CSV, volumes, run outputs and any linkage keys in
access-controlled storage outside Git. A manifest can open absolute or
relative paths on the local machine. Use only trusted manifests and NIfTI files.

The UTF-8 CSV requires exactly four columns. Relative paths resolve from its
directory. Each row represents one subject and one scan. An illustrative
layout follows.

```csv
subject,split,image,mask
A,train,A/flair.nii.gz,A/seg.nii.gz
B,val,B/flair.nii.gz,B/seg.nii.gz
C,test,C/flair.nii.gz,C/seg.nii.gz
```

Assign all splits before training, using a stable pseudonym across institutions.
Select one visit per person using a prespecified rule. Keep test sites separate
when estimating transfer. The validator loads each pair and rejects empty
partitions, repeated subjects (case-insensitive), repeated resolved paths and
identical normalized image bytes (SHA-256). These checks cannot identify
patients given different identifiers and different scans, including resampled
copies. Audit provenance and cohort overlap manually before release.

## Numerical semantics

- Supply finite real 3D NIfTI arrays in consistent orientation and spacing
  across cases. Image and mask must match in shape and voxel-to-world
  affine (absolute tolerance 0.0001). Verify spatial units and registration
  visually. The loader preserves native axis order and performs no resampling.
- On each scan independently, subtract the mean of nonzero voxels and
  divide by their population standard deviation. Original zeros stay zero.
  Constant tissue and empty scans fail. A normalized zero can also represent
  mean tissue intensity.
- Masks may be empty. Integer values in {0, 1, 2, 3, 4} are accepted to cover
  binary and common BraTS encodings. All positive labels form one target.
  Verify the label dictionary before use. The model cannot distinguish
  enhancing tumor from edema or other subregions.
- Both tensors are float32, shaped `[1, D, H, W]`. Training and prediction
  share the same image reader. No cohort-wide statistics are fitted.

## Synthetic controls

`phantom(index, size=32)` uses a local NumPy generator seeded by the index.
It creates an ellipsoid with a radial gradient, sinusoidal texture, Gaussian
noise and two bright central distractors. A randomly placed bright ellipsoid
with a smooth halo defines a small target except when the index is divisible
by seven. Only the ellipsoid interior belongs to the mask. Size must be
at least 16. The generator tests class imbalance, specificity and software
behavior under controlled variation. Its simple geometry, intensity model
and fixed acquisition grid cannot estimate patient performance.
