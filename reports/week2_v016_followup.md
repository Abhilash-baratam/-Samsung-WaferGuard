# Week 2 Final Improvement Studies

## Active model: v016

| Metric | Result | Target |
|---|---:|---:|
| Validation Macro F1 | 86.04% | 85% |
| Test Macro F1 | 84.31% | 85% |
| Test Scratch recall | 79.72% | 85% |
| Test Donut recall | 94.94% | 85% |
| Novelty AUROC | 98.59% | |
| Original Block 3 Grad-CAM | 78% | 85% |
| Combined Grad-CAM | 90% | 85% |

Combined Grad-CAM achieved 86% on 200 validation wafers and
90% on 100 reused test wafers.

The best experimental Scratch voting method achieved 84.66%
grouped validation recall. The final training-only experiment
achieved 81.82% validation recall. Neither candidate passed
all validation requirements. Neither was deployed.

The original v016 checkpoint remains unchanged.
The combined visualization is available in the dashboard.
Repeated test evaluations are regression results, not
independent validation.
