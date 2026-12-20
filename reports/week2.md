# Week 2 - WaferNet-Hybrid

## Weekly plan

- Monday: Dataset, augmentation, sampler and baseline.
- Tuesday: CNN, spatial attention and focal loss.
- Wednesday: Decoder, fusion and joint training.
- Thursday: Experiments and Grad-CAM.
- Friday: Novelty detection and evaluation.

## Monday - Day 6

### Implementation

- MemmapWaferDataset with lazy memory-mapped access.
- Float32 conversion and radial normalization.
- Training-only 90-degree rotations and flips.
- Random rotations between -15 and +15 degrees.
- Nearest-neighbour interpolation.
- Passing-die dropout with probability 0.01.
- Inverse-frequency class-balanced sampler.
- Gradient boosting baseline using 27 polar features.
- Near-full and Random excluded from baseline training.

### Baseline results

- Training samples: 114179
- Validation samples: 24723
- Test samples: 33033
- Validation macro-F1: 0.6414
- Test macro-F1: 0.6223
- Test accuracy: 0.8742
- Training seconds: 21.48

### Per-class test recall

- Center: 0.8876
- Donut: 0.8734
- Edge-Loc: 0.7730
- Edge-Ring: 0.9268
- Loc: 0.6159
- Scratch: 0.2075
- none: 0.8859

### Evidence

- reports/figures/baseline_confusion_matrix.png
- artifacts/models/baseline/metrics.json
- tests/test_day6.py

### Pending verification

- Record actual automated test and lint results.
- Week 1 memory saving: 47.44% versus 60% target.
- Week 1 serial-versus-parallel benchmark pending.
- Week 1 EDA execution and review require confirmation.
- Week 1 mentor gate clearance remains pending.
- CNN training and novelty evaluation are later tasks.
