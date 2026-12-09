# Self-Healing Sensor Fusion - Final Results Summary

## 1. Drift Detection
Dataset: KITTI Raw
Frames: 20
Detection threshold: 3.0 pixels

| Test | Mean Pixel Shift | Detection |
|---|---:|---|
| No Drift | 0.000 px | No Drift |
| Rotation Y 0.25° | 3.770 px | Detected |
| Rotation Y 0.50° | 7.530 px | Detected |
| Rotation Y 1.00° | 15.023 px | Detected |
| Rotation Y 2.00° | 29.902 px | Detected |
| Translation X 5 cm | 3.129 px | Detected |
| Translation X 10 cm | 6.241 px | Detected |
| Translation X 20 cm | 12.416 px | Detected |

## 2. Synthetic Drift Classification

| Metric | Result |
|---|---:|
| True Positive | 134 |
| False Positive | 0 |
| True Negative | 20 |
| False Negative | 6 |
| Precision | 100.00% |
| Recall | 95.71% |
| Accuracy | 96.25% |

These metrics apply only to the tested synthetic conditions.

## 3. Classical Optimization

| Metric | Result |
|---|---:|
| Injected Pitch Drift | +0.5° |
| Estimated Pitch Correction | -0.52722° |
| Injected X Translation | +0.10 m |
| Estimated X Correction | -0.10998 m |
| Residual Rotation Error | 0.02722° |
| Residual Translation Error | 1.00251 cm |
| Alignment Improvement | Approximately 1.04% |

Scope: Pitch and X translation only.

## 4. CNN Evaluation

| Metric | CNN | Zero-Correction Baseline |
|---|---:|---:|
| Mean Rotation Error | 1.1269° | 0.9727° |
| Mean Translation Error | 11.5630 cm | 9.7699 cm |

The CNN did not outperform the baseline.

## 5. Multi-Frame Fusion

| Metric | Result |
|---|---:|
| Frames | 5 |
| Estimates | 5 |
| Inliers | 4 |
| Rejected Estimates | 1 |
| Fused Rotation Error | 1.4178° |
| Fused Translation Error | 14.8065 cm |

The tested fusion result did not improve upon the zero-correction baseline.

## 6. Runtime

| Metric | Result |
|---|---:|
| Evaluation Frames | 80 |
| Total Time | 6.67 seconds |
| Approximate Pipeline Time per Frame | 0.083 seconds |
| Hardware | CPU |

This is total pipeline time, not isolated model inference latency.

## 7. Overall Assessment

The prototype successfully demonstrates LiDAR projection, synthetic calibration drift analysis, threshold-based drift detection, and experimental correction approaches.

Reliable full 6-DoF correction, real-world validation, and cross-dataset generalization remain future work.
