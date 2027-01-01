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
