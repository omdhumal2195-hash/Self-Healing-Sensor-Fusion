# Self-Healing Sensor Fusion
## Project Status and Experimental Results

**Project Type:** Experimental Research Prototype  
**Domain:** Computer Vision, LiDAR, Sensor Fusion  
**Dataset:** KITTI Raw  
**Development Environment:** Python, PyTorch, OpenCV, SciPy  
**Evaluation Hardware:** Intel Core i7-7500U CPU, 8 GB RAM

---

## 1. Project Objective

The objective is to investigate camera-LiDAR calibration drift detection and correction using natural driving scenes.

The prototype studies:
- LiDAR point cloud projection onto camera images.
- Synthetic camera-LiDAR calibration perturbations.
- Pixel displacement-based drift detection.
- Classical optimization-based correction.
- CNN-based correction experiments.
- Experimental multi-frame prediction fusion.

## 2. Dataset

- Dataset: KITTI Raw
- Drive: 2011_09_26_drive_0009_sync
- Available paired frames: 443
- Evaluation for drift detection: 20 frames
- Classical baseline experiment: 10 frames
- CNN evaluation: 80 frames

Only one KITTI Raw drive was used. Independent drive-level validation has not been performed.

## 3. Implemented Components

| Component | Status |
|---|---|
| KITTI Raw data loading | Implemented |
| Camera-LiDAR calibration loading | Implemented |
| LiDAR-to-camera projection | Implemented |
| Synthetic rotation and translation perturbations | Implemented |
| Projection visualization | Implemented |
| Pixel displacement analysis | Implemented |
| Threshold-based drift detection | Implemented |
| Synthetic drift classification evaluation | Implemented |
| Classical pitch and X-translation correction | Experimental |
| CNN correction model | Experimental |
| Multi-frame prediction fusion | Experimental |
| Full 6-DoF automatic correction | Not validated |
| nuScenes generalization | Not evaluated |

## 4. Drift Detection Results

Evaluation conditions:
- 20 KITTI frames
- Mean pixel displacement threshold: 3 pixels
- Synthetic calibration perturbations

| Test Condition | Mean Pixel Shift |
|---|---:|
| No Drift | 0.000 px |
| Rotation Y - 0.25° | 3.770 px |
| Rotation Y - 0.50° | 7.530 px |
| Rotation Y - 1.00° | 15.023 px |
| Rotation Y - 2.00° | 29.902 px |
| Translation X - 5 cm | 3.129 px |
| Translation X - 10 cm | 6.241 px |
| Translation X - 20 cm | 12.416 px |

Synthetic classification results:

| Metric | Result |
|---|---:|
| True Positive | 134 |
| False Positive | 0 |
| True Negative | 20 |
| False Negative | 6 |
| Precision | 100.00% |
| Recall | 95.71% |
| Accuracy | 96.25% |

These results describe the tested synthetic conditions only. They are not real-world vehicle performance metrics.

The confidence score is heuristic and is not a calibrated probability.

## 5. Classical Optimization Experiment

Test configuration:
- 10 KITTI frames
- Powell optimization
- Pitch and X translation parameters
- Injected pitch drift: +0.5°
- Injected X translation drift: +0.10 m

| Parameter | Injected Drift | Estimated Correction |
|---|---:|---:|
| Pitch | +0.50000° | -0.52722° |
| Translation X | +0.10000 m | -0.10998 m |

Residual errors:
- Rotation: 0.02722°
- Translation: 1.00251 cm

Alignment score:
- Before correction: 9.42540
- After correction: 9.32711
- Improvement: approximately 1.04%

This experiment is limited to the tested pitch and X translation perturbations. It does not validate general 6-DoF correction.

## 6. CNN Evaluation

Checkpoint: `checkpoints/fixed_8_frames/best.pt`  
Evaluation frames: 80  
Device: CPU  
Random seed: 42

| Metric | CNN Result |
|---|---:|
| Mean Rotation Error | 1.1269° |
| Median Rotation Error | 1.1140° |
| Mean Translation Error | 11.5630 cm |
| Median Translation Error | 10.9695 cm |

The zero-correction baseline on the same evaluation setup produced:
- Mean rotation error: approximately 0.9727°
- Mean translation error: approximately 9.7699 cm

The CNN did not outperform the zero-correction baseline. It must therefore be treated as an experimental model, not a reliable calibration correction system.

## 7. Multi-Frame Fusion Experiment

The fusion pipeline executed on five frames and generated correction and visualization outputs.

- Estimates generated: 5
- Inliers: 4
- Rejected estimates: 1
- Injected pitch drift: 0.5°
- Injected X translation drift: 0.10 m

The fused estimate produced:
- Rotation error: approximately 1.4178°
- Translation error: approximately 14.8065 cm

This was worse than the zero-correction baseline for the tested case. The fusion module is experimental and has not demonstrated improved correction.

## 8. Runtime

Evaluation command processed 80 frames.

| Metric | Result |
|---|---:|
| Total evaluation time | 6.67 seconds |
| Approximate pipeline time per frame | 0.083 seconds |

This is the total evaluation pipeline time per frame on CPU, not isolated CNN inference latency.

## 9. Known Limitations

1. Synthetic calibration perturbations were used for the experiments.
2. Only one KITTI Raw drive was used.
3. Drift detection was tested on 20 frames.
4. The CNN did not outperform the zero-correction baseline.
5. Multi-frame fusion did not improve the tested correction result.
6. Classical optimization covered only pitch and X translation.
7. The classical alignment score improved by approximately 1.04%.
8. Confidence scores are heuristic.
9. Drive-level train/test separation has not been established.
10. nuScenes cross-dataset evaluation has not been performed.
11. Real-time online self-healing has not been validated.

## 10. Final Project Status

**Status: Experimental Prototype – Core Analysis Implemented**

The project demonstrates:
- Camera-LiDAR calibration loading and projection.
- Controlled synthetic calibration drift generation.
- Pixel displacement-based drift analysis.
- Threshold-based synthetic drift classification.
- A limited classical correction experiment.
- Experimental CNN and multi-frame fusion pipelines.

Reliable automatic 6-DoF calibration correction, cross-dataset generalization, and real-world online operation remain future work.

The project should be presented as an experimental sensor-fusion research prototype, not as a production-ready self-calibration system.
