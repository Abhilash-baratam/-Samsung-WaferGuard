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
- CNN training and novelty evaluation completed; four performance gates remain pending.

<!-- WEEK2 GENERATED RESULTS -->

## WaferNet-Hybrid results

- Selected checkpoint: v006 (validation macro-F1, then CWR).
- Baseline test macro-F1: 0.6223.
- Selected CNN test macro-F1: 0.7966.
- Cost-weighted recall: 0.7655.
- Zero-day AUROC: 0.9802.
- Normal-wafer false alarm rate: 1.45%.
- Zero-day detection recall: 68.67%.
- Observed false discovery rate: 61.21%.
- Severity MAE: 0.731 percentage points.
- Grad-CAM: 39/100 peaks on failing dies.

### Test recall by class

- Center: 0.8685
- Donut: 0.7468
- Edge-Loc: 0.8212
- Edge-Ring: 0.9560
- Loc: 0.5789
- Scratch: 0.6132
- none: 0.9838

### Experiment results

| Experiment | Gamma | Attention | Augmentation | Lambda-r | Val F1 | Test F1 | CWR | AUROC | FAR (none) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| gamma2 | 2.0 | True | True | 0.5 | 0.6761 | 0.6286 | 0.8746 | 0.9912 | 0.73% |
| gamma0 | 0 | True | True | 0.5 | 0.7473 | 0.7105 | 0.8476 | 0.9910 | 0.83% |
| gamma1 | 1 | True | True | 0.5 | 0.7644 | 0.7400 | 0.8765 | 0.9962 | 0.94% |
| gamma3 | 3 | True | True | 0.5 | 0.7261 | 0.6711 | 0.9035 | 0.9949 | 1.00% |
| no_attention | 2.0 | False | True | 0.5 | 0.7201 | 0.6938 | 0.8855 | 0.9870 | 0.98% |
| no_augmentation | 2.0 | True | False | 0.5 | 0.8217 | 0.7966 | 0.7655 | 0.9802 | 1.45% |
| no_attention_no_aug | 2.0 | False | False | 0.5 | 0.7872 | 0.7662 | 0.7433 | 0.9865 | 1.41% |
| recon0 | 2.0 | True | True | 0 | 0.7757 | 0.7489 | 0.9023 | 0.9657 | 0.00% |
| recon01 | 2.0 | True | True | 0.1 | 0.7403 | 0.6949 | 0.8248 | 0.9944 | 0.63% |
| recon025 | 2.0 | True | True | 0.25 | 0.7205 | 0.6737 | 0.8736 | 0.9815 | 0.63% |
| recon1 | 2.0 | True | True | 1 | 0.7043 | 0.6501 | 0.8977 | 0.9930 | 1.09% |
| recon2 | 2.0 | True | True | 2 | 0.7260 | 0.6710 | 0.9067 | 0.9898 | 0.93% |

Full per-class results: week2_experiments.csv.

### Method and limitations

- Focal loss uses inverse-square-root frequency weights and compares gamma 0, 1, 2 and 3.
- Masked reconstruction excludes pixels outside the wafer. Augmented inputs and clean reconstruction targets share geometry.
- Severity uses die failure ratio as a yield-loss proxy, not independently observed fab excursion severity.
- Sensor data are the Week 1 SECOM-based simulated fab context; scaling is fitted on training only.
- Thresholds are fitted on known validation wafers. Mahalanobis uses training embeddings with ridge 0.001.
- Final novelty combines empirical ranks and applies BH per lot with q=0.05. Correlated wafers and discrete scores can affect FDR; observed FDR is reported, not guaranteed.
- Zero-day and test results are not used to choose the CNN checkpoint.
- AMP is enabled on CUDA only; CPU runs use float32.

### Threshold comparison (selected model)

| Rule | Threshold | Normal false alarms | Zero-day recall |
|---|---:|---:|---:|
| mse_sigma_2 | 0.00849394 | 2.28% | 67.29% |
| mse_sigma_3 | 0.0120719 | 1.51% | 58.92% |
| mse_sigma_4 | 0.0156499 | 1.01% | 53.20% |
| mse_percentile_98 | 0.0103064 | 1.83% | 63.45% |
| mse_percentile_99 | 0.0158151 | 1.00% | 53.00% |
| mse_percentile_99.5 | 0.0239898 | 0.52% | 46.70% |
| mahalanobis_sigma_2 | 337.399 | 0.96% | 99.11% |
| mahalanobis_sigma_3 | 415.221 | 0.42% | 94.98% |
| mahalanobis_sigma_4 | 493.042 | 0.22% | 85.42% |
| mahalanobis_percentile_98 | 398.729 | 0.51% | 96.55% |
| mahalanobis_percentile_99 | 477.157 | 0.26% | 87.59% |
| mahalanobis_percentile_99.5 | 564.272 | 0.11% | 77.54% |

### Mentor gate-check

- 12_experiments: PASS
- macro_f1_at_least_085: FAIL
- beats_baseline: PASS
- scratch_recall_at_least_085: FAIL
- donut_recall_at_least_085: FAIL
- zero_day_auroc_at_least_090: PASS
- none_false_alarm_at_most_002: PASS
- gradcam_100_maps: PASS
- gradcam_localization_at_least_085: FAIL
- one_batch_overfit: PASS

Automated correctness tests, overall code coverage, human understanding and mentor approval must be verified separately.
Week 1 memory-saving gate remains unresolved unless independently revalidated.

<!-- WEEK2_FOLLOWUP_START -->
## Week 2 - Follow-up Improvement Experiments

- Selected follow-up candidate: v014.
- Original 12 experiments preserved.
- Two additional fine-tuning experiments completed: v013 and v014.
- Candidate selected using validation F1 and minority-class recall penalties.
- Calibration candidates were evaluated and rejected.
- Baseline test macro-F1: 62.23%.
- Follow-up test macro-F1: 82.97%.
- Cost-weighted recall: 89.56%.

### Measured gates

| Metric | Target | Actual | Status |
|---|---|---:|---|
| Macro F1 | >=85% | 82.97% | FAIL |
| Scratch recall | >=85% | 84.91% | FAIL |
| Donut recall | >=85% | 94.94% | PASS |
| Zero-day AUROC | >=90% | 99.00% | PASS |
| Normal false alarm rate | <=2% | 1.23% | PASS |
| Original Grad-CAM | >=85% | 60.00% | FAIL |

### Additional findings

- Experimental Block 2 Grad-CAM validation: 81/100.
- Experimental Block 2 Grad-CAM test: 88/100.
- Unknown defect recall: 74.88%.
- Observed false discovery rate: 58.70%.
- Severity MAE: 0.695 percentage points.

### Limitations and outstanding work

- Macro F1, Scratch recall and original Grad-CAM targets remain unmet.
- Block 2 Grad-CAM passed the numerical test target but requires mentor acceptance as an alternative method.
- Novelty false discovery rate remains high.
- The original test set was previously observed; fresh independent evaluation is recommended.
- Manufacturing context and sensor-to-wafer relationships are simulated.
- v014 remains an experimental candidate pending mentor approval.

Full results: reports/week2_final_evaluation.json.
<!-- WEEK2_FOLLOWUP_END -->
