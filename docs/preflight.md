# Preflight protocol for custom FLAIR cohorts

Run quality control on a frozen [local manifest](data.md) before fitting.
The data custodian should review results privately, record remediation and
re-run on a new snapshot before releasing data to the training pipeline.
Freeze these checks before looking at model performance. Test label counts
must never drive model selection.

- Block violations of the training contract. Do not skip invalid rows.
- Screen for mixed geometry, implausible intensity or mask distributions,
  and possible leakage beyond exact matches. Review flags against original
  acquisition and annotation records before taking action.
- Limit reporting to cohort counts. Never include subject identifiers,
  filenames, exception text, voxel samples or individual scan statistics.
  Even aggregate counts may be sensitive for small cohorts. Keep them local.
- Establish behavior using synthetic NIfTI pairs with one defect at a time
  plus a mixed-defect end-to-end scenario. Measure detection and redaction,
  without inferring clinical performance.

## Command and decisions

Use a private working directory for reports and trusted, immutable inputs.
The command prints JSON to stdout. Run it as a standalone process.
The lower-level Python inspection function can raise exceptions with paths.

```bash
umask 077
OMP_NUM_THREADS=1 python -m volume.preflight --strict /private/cases.csv > /private/qc.json
```

- **pass** exits 0. Continue with manual provenance and registration review.
- **review** exits 1 under `--strict`, otherwise 0. Investigate each flag.
  Empty controls can be intentional. Preserve the original cohort snapshot.
- **blocked** exits 2. Follow the suggested action, repair the first error and
  repeat. The command reuses the training manifest validator, including
  duplicate normalized inputs, subject identities, path reuse, finite data,
  aligned shapes and affines, matching units and allowed labels. No partial
  counts are returned on failure.

## Interpreting the counts

Absent flags mean zero detections. These are screening heuristics, without
clinical calibration. Flags count affected pairs of image and mask unless
otherwise specified.

| Screen | Trigger and review |
| --- | --- |
| Mixed orientation or spacing | Cohort indicators for distinct axis codes or any known spacing range above 0.01 mm. Review preprocessing and axis conventions. |
| Transform | Both codes unset or coded qform and sform differ beyond 0.001 native units in any element. Check registration metadata on both files. |
| Anisotropy or shear | Longest to shortest axis ratio above 3 or absolute cosine between axes above 0.001. Review resampling needs. |
| Volume | For nonempty masks with known units, multiply positive voxel count by the absolute affine linear determinant converted to mm³ and divide by 1000. Bins are below 1, [1,100) and at least 100 mL. Unknown units are flagged and omitted. |
| Annotation | Check empty masks and counts of partitions with no positive masks. Verify masks of 1–9 voxels, masks over 25% of the array, contact with any outer face or overlap with raw zeros. |
| Intensity | Inspect nonzero coverage below 1% or absolute tissue z-score above 12 for acquisition artifacts. |
| Leakage | Repeated nonempty binary masks of matching shape count occurrences after the first. Check annotation provenance. Review pairs across splits with Pearson correlation above 0.995 after adaptive mean pooling to 8³. Near-constant thumbnails are flagged separately. |

The second read computes diagnostics after contract validation. It keeps one
thumbnail per subject. Cross-split comparisons use batches of 256 with
quadratic total work. Shared anatomy may trigger similarity, while flips,
cropping and scanner changes may hide duplicates. The command cannot establish
patient independence, correct registration or anonymization. Protect shell
history, logs and the manifest path as well as files.

## Reproduction

Run `OMP_NUM_THREADS=1 python -m pytest -q tests/test_preflight.py`.
The [mixed synthetic result](../results/preflight/mixed.json) uses three
16³ scans with one empty target, one 5 mm through-plane spacing and one
single-voxel corner target. The test runs the CLI in a separate process
and checks its JSON, stderr and review exit code. No patient scans were used.
