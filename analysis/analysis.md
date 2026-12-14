# Result analysis

**The proposed method did not work. None of the four hypotheses was supported.**
Eight conditions, 5 seeds each (40 runs), scored once on the 110 SUIM test images.

## Verdicts by the criteria set before the runs
- **H1, better boundaries: rejected.** Against the plain U-Net: -2.7 points, 95% CI -3.7 to -1.7, Holm p = 0.011.
- **H2, direction and schedule matter: not supported.** Up-weighting did better than the proposed method (-0.8 points, 95% CI -1.3 to -0.4, Holm p = 0.037). The lead over constant down-weighting is not reliable (+0.42 points, 95% CI -0.00 to +0.84).
- **H3, epistemic signal adds value: not supported.** It lost to the aleatoric loss (-2.8 points, 95% CI -3.6 to -1.9, Holm p = 0.007) and did not reliably beat distance-based (+0.5 points, 95% CI -1.2 to +2.3) or entropy-based weighting (+1.2 points, 95% CI -0.3 to +2.6).
- **H4, safer decisions: not supported.** Area under the risk-coverage curve against the dropout U-Net with uniform loss: +0.0014, 95% CI -0.0017 to +0.0044 (lower is better).

## Where the loss in accuracy appears
- Weighting alone (proposed against the same dropout network with uniform loss): -0.1 points, 95% CI -0.5 to +0.3. Any benefit here is probably very small.
- Exploratory, added after seeing the results: the dropout U-Net with uniform loss was already below the plain U-Net (-2.6 points, 95% CI -3.5 to -1.6). This suggests that dropout, not the weighting, accounts for most of the gap. It was not a planned test.
- Calibration error (ECE) showed no reliable difference between the proposed method and any other.

## Results
Mean (standard deviation) over 5 seeds. Higher is better for IoU, lower for ECE and AURC.

| Method | Boundary IoU | Mean IoU | ECE | AURC |
|---|---|---|---|---|
| Aleatoric loss | 0.271 (0.004) | 0.651 (0.009) | 0.021 | 0.0379 |
| Plain U-Net | 0.270 (0.005) | 0.648 (0.009) | 0.024 | 0.0379 |
| Epistemic up-weighting | 0.252 (0.005) | 0.634 (0.019) | 0.018 | 0.0389 |
| Dropout U-Net, uniform loss | 0.245 (0.003) | 0.627 (0.018) | 0.021 | 0.0392 |
| Proposed: scheduled down-weighting | 0.244 (0.004) | 0.626 (0.014) | 0.020 | 0.0405 |
| Constant down-weighting | 0.240 (0.005) | 0.622 (0.020) | 0.021 | 0.0405 |
| Distance-based weighting | 0.238 (0.012) | 0.605 (0.044) | 0.022 | 0.0413 |
| Entropy-based weighting | 0.232 (0.014) | 0.604 (0.058) | 0.023 | 0.0401 |

## The uncertainty signal
- Mutual information was higher on blurred, colour-shifted and inverted validation images than on normal ones in all 5 runs of the proposed method.
- The 20% most uncertain pixels held 47% of the errors by mutual information and 60% by predictive entropy (20% expected by chance).
- The ECE, AURC and error-share columns in the result files use predictive entropy or class probability, not mutual information.

## Statistics
Two-sided paired t-tests by seed, with Holm correction over the 7 comparisons for each metric. Confidence intervals are not corrected. With 5 seeds, small effects can be missed, so "not reliable" does not mean "equal".

## Limits
- One dataset, one network, 5 seeds. Seeds vary the training, not the test images.
- The final design was chosen using one validation seed.
- Dropout is in the three deepest decoder blocks, not after the final upsampling layer as first proposed.
- Plants scored zero IoU for seed 1 in all six dropout conditions. Leaving plants out does not change the boundary findings.
- The changed images were altered SUIM photos, not photos from another setting.
- No robot or control task was tested, so nothing here shows safer robot behaviour.
- The test images have been used. A changed method needs new test data.

## Figures
- `charts/paired_boundary_difference.png`
- `charts/iou_by_method.png`
