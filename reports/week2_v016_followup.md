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

## Advanced sprint: grouped validation stacker

An exploratory 3-fold `StratifiedGroupKFold` meta-classifier was fit using the
saved v016 validation logits and 27 polar features. Standardization and the
logistic classifier were fit only on each fold's training lots; the holdout
lots were not used to fit that fold. The frozen v016 base model was trained on
the separate training split. No test labels or evaluation answers were read.

| Metric | Frozen v016 validation predictions | Grouped OOF meta-classifier |
|---|---:|---:|
| Macro F1 | 86.04% | 73.39% |
| Scratch recall | 79.55% | 82.39% |
| Donut recall | 91.67% | 83.33% |

The stacker gained 2.84 percentage points of Scratch recall but substantially
reduced macro F1 and pushed Donut below its 85% requirement. It was rejected
and no checkpoint or serving configuration was changed. The original three
grouped Scratch studies above remain recorded and unchanged.
