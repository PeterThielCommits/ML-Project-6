# Kazakhstan feasibility study

## What is publicly discoverable?

On 1 January 2027 UTC, we screened published metadata on the
[Kazakhstan Open Data Portal](https://data.egov.kz/). The inclusion criterion
was an identifiable collection of 3D brain MRI scans with aligned whole-lesion
masks and documented reuse conditions.

| Publisher filter | Unique published records | Imaging keyword hits |
| --- | ---: | ---: |
| [Kazakh Institute of Oncology and Radiology](https://data.egov.kz/datasets/listbygovagency?govAgencyId=AZUjCcpe9qPm817y9GUk) | 0 | 0 |
| [National Research Oncology Center](https://data.egov.kz/datasets/listbygovagency?govAgencyId=AYejVlGdcSSJ5gv1hmr2) | 58 | 0 |

The second catalog described the organization and care provided. The
[Bureau of National Statistics](https://stat.gov.kz/en/industries/social-statistics/stat-medicine/)
reports aggregate health and welfare indicators such as hospital and doctor
counts. These cannot supply voxel labels or establish scanner availability.
No qualifying cohort was confirmed. The search covered two publishers and one
statistics page. It could miss collections with generic descriptions and
research data hosted elsewhere. No Kazakh patient files were acquired. The [US study](transfer.md) provides a reproducible workflow for a future comparison.

To repeat the metadata check, use each publisher ID from the links above.
Query the portal's public listing endpoints with HTTP GET.

```text
/datasets/getdatasetsrecount?byGovAgencyId={id}&categoryId=&status=PUBLISHED
/datasets/getdatasetsre?page={page}&count=10&byGovAgencyId={id}&categoryId=&statusType=&datasetSortSelect=&status=PUBLISHED
```

Start at page 1 and verify that unique `datasets[].id` count matches
`totalCount`. Inspect titles and search all available `name*` and
`description*` fields case-insensitively for
`MRI|МРТ|томограф|NIfTI|segmentation|сегмент|FLAIR|BraTS|DICOM`.
Review candidate records manually for paired data and permission. Listings
can change. The counts describe records, never patient numbers.

## Proposed retrospective evaluation in Kazakhstan

**Question.** Does a fixed model trained on authorized preoperative scans
retain overlap at a held-out Kazakhstan site when slice spacing differs?
Synthetic tests cannot answer this question. No institutional relationship
or local access is assumed.

1. Obtain institutional ethics, data protection and data-use clearance before
   collection. Agree on permitted storage, retention, transfer and reporting.
   Keep scans, derived maps and patient linkage inside the approved environment.
   Check both headers and facial or burned-in identifying information.
2. Predefine a consecutive sample with quality exclusions recorded. Ask local
   neuroradiologists to delineate whole lesions with a common protocol,
   double-read a subset and adjudicate disagreements. Include confirmed
   negative cases and keep repeat visits together across sites.
3. Record native spacing, field strength, scanner and protocol before
   preprocessing. Harmonize orientation and spacing to the training reference
   with continuous interpolation for FLAIR and nearest-neighbor for masks.
   Check registration visually. Upsampling cannot restore missing detail.
4. Freeze weights, preprocessing and threshold on development data. Reserve
   a separate site for testing. If only one site is available, use a later
   temporal cohort and explicitly limit generalization claims. Evaluate the
   locked model before any adaptation. Future local tuning requires a new
   independent test cohort.
5. Report per-site positive-case Dice and IoU, false-positive volume on
   negatives in mL, and subject-bootstrap intervals. Break down errors by
   native slice spacing and lesion size with small-cell suppression. Review
   misses and attribution failures with readers. Differences between sites
   may reflect case mix. Measure latency on local hardware before planning
   any supervised workflow study.
