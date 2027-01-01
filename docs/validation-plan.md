# Retrospective validation plan

The original seed-17 and seed-23 Dice results were already known at design
time. These follow-up analyses are exploratory. Keep the UCSF/UPenn split
and the original checkpoints fixed. Do not tune against either test set.

1. Compare the seed-17 combined model and intensity rule at their locked
   validation thresholds. On the full 1 mm label grid, quantify robust
   Hausdorff distance, mean symmetric boundary distance, boundary agreement
   at 1, 2 and 4 mm and signed volume error. Use equal weight per subject,
   show missing boundaries and bootstrap paired differences within each site.
   Check that the overlap scores reproduce the existing aggregates.
2. Measure probability reliability separately from thresholded segmentation.
   Any score transformation must be fitted on UCSF validation only.
3. Stress the explanations on synthetic data with known references. Preserve
   the distinction between stable predictions and stable attribution.
4. Exercise custom input screening with defects injected into local fixtures.

Publish aggregate outputs only. CI must run without contacting image providers.
Record the effective sample size, label assumptions and failure modes. Do not
pool stress-test, calibration and boundary scores into a composite ranking.
