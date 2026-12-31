# v016 BH q=0.025 candidate evaluation

## Status

Experimental only. The frozen v016 serving configuration remains at BH q=0.05.
No checkpoint, acceptance threshold, or official result was changed.

The checked-in Week 2 method documents BH q=0.05 as the existing default, while
the requested project objective explicitly permits validation-based threshold
calibration and defines the acceptance metric as combined normal-wafer false
alarms at or below 2%. No checked-in requirement makes q=0.05 immutable.
Therefore q=0.025 was evaluated as a candidate parameter, not as a change to
the acceptance criterion. No standalone external capstone specification was
available to verify any additional mentor-specific restriction.

## Frozen candidate and evaluation method

- Candidate: per-lot Benjamini-Hochberg q=0.025.
- Baseline: original per-lot q=0.05.
- Score, empirical p-values, lot memberships, classification predictions, and
  saved novelty reference are identical between the two configurations.
- Evaluated once from `artifacts/models/v016/evaluation.npz`; no inference
  rerun, zero-day retuning, threshold search, or answer-file access was used.
- The q=0.05 replay reproduced the saved original flags exactly.
- Combined normal false alarms use the original definition:
  a normal wafer is flagged if classification predicts a defect OR novelty
  flags it.

## Measured results

| Metric | Original q=0.05 | Frozen q=0.025 | Change |
|---|---:|---:|---:|
| Combined normal false alarms | 818 / 28,820 = 2.8383% | 650 / 28,820 = 2.2554% | -0.5829 pp |
| Novelty-only normal false alarms | 1.2110% | 0.5309% | -0.6801 pp |
| Zero-day novelty recall | 73.5961% (747 / 1,015) | 67.7833% (688 / 1,015) | -5.8128 pp |
| Novelty AUROC | 98.5931% | 98.5931% | unchanged |
| Novelty observed FDR | 59.1803% | 46.3339% | -12.8464 pp |
| Classification macro F1 | 84.3090% | 84.3090% | unchanged |

Classification recall was unchanged because the classifier and predictions
were not modified:

| Class | Recall |
|---|---:|
| Center | 89.78% |
| Donut | 94.94% |
| Edge-Loc | 84.48% |
| Edge-Ring | 97.02% |
| Loc | 77.37% |
| Scratch | 79.72% |
| none | 98.16% |

## Decision

**Reject for promotion.** The candidate reduces combined false alarms but
misses the required <=2% gate at 2.2554%. It also reduces zero-day novelty
recall by 5.8128 percentage points. AUROC is unchanged because the score
ranking is unchanged, but that does not offset the recall loss. The deployed
q=0.05 configuration and official evaluation records remain unchanged.
