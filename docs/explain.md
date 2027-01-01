# What a patch explanation measures

Use `explain(model, x, seed=0, threshold=0.5)` with a single normalized,
floating-point patch shaped `[1, 1, D, H, W]` on the model's device. Supply
the same probability threshold used for segmentation. The helper switches
to evaluation mode temporarily and needs exclusive access to that model.
It computes gradients for this patch alone. A tiled or blended prediction
may differ at a patch boundary.

Let $z_i(x)$ be the foreground logit at voxel $i$. Fix the region $R$ where
the initial sigmoid probability reaches the threshold. If empty, use only
the voxel of highest logit and report `fallback=1`. Such a map explains a
subthreshold response. Keep those examples separate when interpreting
lesion evidence. No annotation enters the score

$$S(x;R) = |R|^{-1} \sum_{i \in R} z_i(x).$$

* **Saliency** gives $|\partial S/\partial x_i|$, local sensitivity in
  standardized intensity units. The absolute value discards direction.
* **3D Grad-CAM** uses the last multichannel 3D convolution or transposed
  convolution in MONAI U-Net module order (the final convolution for a
  single-channel network). If this layer belongs to a MONAI convolution
  block followed by instance normalization, capture its normalized output.
  Adding a constant offset per channel before normalization leaves the
  downstream score unchanged. The derivative in that direction, the spatial
  sum of gradients, therefore vanishes. Peak normalization of a pre-norm
  CAM can magnify floating-point roundoff into an apparent signal.
  For activation channel $A_k$ on grid $G$, use
  $w_k=|G|^{-1}\sum_{u\in G}\partial S/\partial A_{ku}$.
  Upsample $\max(0,\sum_k w_k A_k)$ by trilinear interpolation.
  This coarse map can miss small structures or evidence carried by skip paths.

Both maps are divided by their own peak, with zero maps left unchanged.
Peak intensity cannot be compared between subjects.

## Deletion check

Replace the top 5% (rounded up) of **nonzero** input voxels by zero,
the normalized mean tissue value. Repeat separately for each map and
one seeded uniform sample without replacement. The three drops measure
$S(x;R)-S(x_{deleted};R)$ with **the same original region**. Positive
values indicate reduced evidence. Negative drops can occur, especially
for high absolute gradients with inhibitory effects. Inspect
`deleted_voxels` and `target_voxels` alongside the drops. Empty inputs
yield zero deletions and uninformative zero drops. Flat maps make the
ranking arbitrary. A single random control is noisy and masking can
introduce unrealistic texture. This diagnostic cannot establish causality,
anatomical accuracy or clinical validity.

See [Simonyan et al.](https://arxiv.org/abs/1312.6034),
[Selvaraju et al.](https://arxiv.org/abs/1610.02391) and
[Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292).

See the [phantom stress test](stress.md) for fixed-target comparisons.
