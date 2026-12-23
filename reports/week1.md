# Samsung WaferGuard — Week 1 Report

## Day 1: Environment Setup and Dataset Profiling

### Development Environment

- Python: 3.11.9
- NumPy: 1.26.4
- Pandas: 2.2.3
- Development IDE: Visual Studio Code
- Version control: Git and GitHub
- Continuous Integration: GitHub Actions
- Testing framework: Pytest

### WM-811K Dataset Findings

- Total wafer maps: 811,457
- Dataset columns: 6
- Unique manufacturing lots: 46,293
- Labelled wafer maps: 172,950
- Unlabelled wafer maps: 638,507
- Known-class candidates: 171,935
- Unknown-class candidates: 1,015
- Reported DataFrame memory usage: 641.32 MiB

### Defect Class Distribution

| Class | Count |
|---|---:|
| none | 147431 |
| Edge-Ring | 9680 |
| Edge-Loc | 5189 |
| Center | 4294 |
| Loc | 3593 |
| Scratch | 1193 |
| Random | 866 |
| Donut | 555 |
| Near-full | 149 |

### SECOM Dataset Findings

- Manufacturing observations: 1,567
- Sensor columns: 590
- Passed observations: 1,463
- Failed observations: 104
- Missing values: 41,951
- Missing value percentage: 4.54%
- Constant sensor columns: 116

### Data Quality Issues Identified

1. Severe class imbalance in both datasets.
2. Different wafer map dimensions.
3. Large number of unlabelled wafer maps.
4. Missing sensor measurements.
5. Constant sensor columns.
6. Legacy Pandas pickle compatibility issue.
7. Independent datasets without shared manufacturing history.

### Issues Resolved

- Resolved Windows-specific dependency failure in GitHub Actions by replacing the platform-specific dependency list.
- Resolved legacy pickle loading failure by using Pandas 2.2.3 and NumPy 1.26.4.
- Successfully loaded and profiled both semiconductor datasets.

### Planned Preprocessing

- Standardise wafer maps to 64 × 64.
- Generate pass, fail and radial channels.
- Perform lot-disjoint dataset splitting.
- Hold out Near-full and Random for unknown defect evaluation.
- Store processed wafer maps using memory-mapped arrays.
- Evaluate sensor columns based on missing values and variability.
- Construct explicitly simulated manufacturing context using independent datasets.

### Pending Measurements

- Actual process RSS memory usage.
- Preprocessing execution time.
- Memory optimisation before-and-after comparison.
- Telemetry alignment accuracy.
- Polar geometry validation.


## Day 2 — Wafer Preprocessing and Polar Feature Engineering

### Tasks completed

- Extracted labelled wafers from the WM-811K dataset.
- Resized wafer maps to 64 × 64.
- Generated pass, fail and radial channels.
- Implemented memory-mapped storage.
- Created wafer metadata index.
- Implemented lot-disjoint dataset splitting.
- Reserved Random and Near-full defects for zero-day evaluation.
- Implemented radial histograms, angular histograms and line-ness features.
- Implemented unit, property and integration tests.
- Achieved the minimum 80% code coverage target.

### Dataset statistics

| Metric | Count |
|---|---:|
| Original wafers | 811,457 |
| Labelled wafers | 172,950 |
| Unlabelled wafers | 638,507 |
| Training wafers | 114,179 |
| Validation wafers | 24,723 |
| Testing wafers | 33,033 |
| Zero-day wafers | 1,015 |
| Duplicate wafer IDs | 0 |

### Technical results

- Memmap shape: (172950, 3, 64, 64)
- Image data type: uint8
- Radial histogram: 10 bins
- Angular histogram: 16 bins
- Line-ness: covariance-based feature
- Tests implemented: 27
- Minimum coverage target: achieved

### Design decisions

- Unlabelled wafers are retained in the original dataset but excluded from the current labelled preprocessing pipeline.
- Lots containing zero-day defects are excluded from training and validation to prevent data leakage.
- Memory-mapped storage avoids loading the entire processed image dataset into RAM during training.

### Pending verification

- Final strict Mypy check.
- Final Ruff checks.
- Compressed NPZ file verification.
These measurements will be recorded during subsequent Week 1 tasks.


<!-- DAY3_START -->
## Day 3 - Fab Context Generation

### Implementation

- Generated synthetic manufacturing routes.
- Created SECOM-based chamber telemetry.
- Simulated equipment faults and maintenance.
- Added tool clock offsets and sensor dropouts.
- Saved chamber-partitioned Parquet datasets.
- Selected held-out investigation cases.
- Separated evaluation answers from case inputs.

### Validation results

| Metric | Result |
| --- | ---: |
| Labelled wafers | 172,950 |
| Wafer lots | 10,762 |
| Routing steps | 150,668 |
| Chambers | 20 |
| Telemetry rows | 10,852,200 |
| Maintenance records | 941 |
| Maintenance overlaps | 0 |
| Investigation cases | 60 |
| Loc events validated | 720 |

### Limitations

- Factory context is simulated, not real fab data.
- SECOM sensor names and physical scales are synthetic.
- Manufacturing routes are not capacity constrained.
- Mentor-provided SOP corpus is still pending.
- Fault waveform and RF-hour consistency require further checks.
- Clock estimation and alignment are Day 4 tasks.
- Automated quality gates must be recorded separately.

<!-- DAY3_END -->

## Day 4 - Telemetry Alignment and Sensor Feature Engineering

### Completed Tasks

- Estimated clock offsets for all 20 chambers.
- Corrected telemetry and manufacturing route timestamps.
- Preserved original manufacturing visit durations.
- Aligned sensor readings using merge_asof with 30-second tolerance.
- Forward-filled missing readings for a maximum of 30 seconds.
- Calculated rolling 15-minute RF power stability.
- Detected pressure anomalies using rolling z-scores.
- Calculated hours since cleaning and maintenance.
- Generated cross-chamber yield comparisons.
- Generated 48 sensor features using mean, standard deviation and maximum.
- Added automated integration and unit tests.

### Validation Results

| Metric | Result |
|---|---:|
| Total wafers | 172950 |
| Sensor features | 48 |
| Investigation records | 150668 |
| Duplicate wafer IDs | 0 |
| Missing feature values | 0 |
| Unmatched sensor records | 0 |
| Infinite values | 0 |
| Negative standard deviations | 0 |
| Clock validation | 20/20 |
| Mean clock estimation error | 2.45 seconds |
| Maximum clock estimation error | 5 seconds |
| Pipeline execution time | 84.56 seconds |
| Required execution time | Below 180 seconds |
| Coverage requirement | Passed |
| Dataset structure validation | Passed |

### Generated Outputs

- estimated_clock_offsets.parquet
- corrected_routing_steps.parquet
- route_investigation_features.parquet
- cross_chamber_yield.parquet
- wafer_sensor_summary.parquet

### Limitations

- Manufacturing context and chamber faults are simulated.
- Sensor features are shared by wafers belonging to the same lot.
- Yield comparisons provide investigation evidence, not proof of causation.
- Clock accuracy was evaluated against simulated reference offsets.
- Entry-time sensor alignment does not capture every anomaly during a visit.

### Conclusion

Day 4 telemetry processing and sensor feature engineering completed.
Dataset structure and execution-time requirements passed.
The processed features are ready for subsequent model development
and root-cause investigation.


## Week 1 Follow-up Benchmark

- Total wafers processed: 172950
- Polar features: 27
- Parallel workers: 8
- Serial processing: 116.40 seconds
- Parallel processing: 25.49 seconds
- Speedup: 4.57x
- Identical serial and parallel results: PASS
- EDA notebook execution: PASS
- Automated tests: 104 passed
- Overall test coverage: 83.36%
- Benchmark performed on one timed run per method.
- EDA visual review and mentor approval pending.

<!-- DAY5_START -->
## Day 5 - Memory, Polar Features and EDA

| Metric | Result |
|---|---:|
| Wafers | 172950 |
| Polar features | 27 |
| Sensor features | 48 |
| Original memory MB | 123.05 |
| Optimized memory MB | 45.28 |
| Memory savings | 63.21% |
| Polar extraction seconds | 31.67 |
| Peak streaming RSS MB | 163.50 |
| Center radial peak | 1 |
| Donut radial peak | 4 |
| Edge-Ring radial peak | 10 |
| Lot leakage | None |

### Gate results

- Polar runtime below 120 seconds: PASS
- Memory savings at least 60 percent: PASS
- Peak RSS below 1 GB: PASS
- Radial peak ordering: PASS

### Limitations

- Fab context and fault signatures are simulated.
- Memory comparison measures existing DataFrames.
- Streaming benchmark does not include CNN inference.
- Radial peak ordering requires visual EDA review.
- SOP and 8D corpus will be generated in Week 3 using the example permitted by Internmo support.
- Generated SOPs will be labelled synthetic.

<!-- DAY5_END -->
