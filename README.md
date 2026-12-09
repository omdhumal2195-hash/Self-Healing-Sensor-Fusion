
# Self-Healing Sensor Fusion
## Camera-LiDAR Calibration Drift Detection and Correction Prototype

### 1. Project Overview

Self-Healing Sensor Fusion is an experimental computer vision and sensor fusion project focused on camera-LiDAR calibration drift analysis.

The project uses the KITTI Raw dataset to study how calibration errors affect LiDAR point projection onto camera images.

It introduces controlled synthetic rotation and translation perturbations, analyzes pixel displacement, evaluates drift detection, and experiments with classical optimization, deep learning, and multi-frame fusion approaches.

The current implementation is a research prototype and does not yet provide a validated real-time self-healing system.

### 2. Technologies Used

- Python
- PyTorch
- NumPy
- OpenCV
- SciPy
- Matplotlib
- KITTI Raw Dataset
- Convolutional Neural Networks (CNN)
- 3D Geometry and Coordinate Transformations
- LiDAR Point Cloud Processing
- Camera-LiDAR Sensor Calibration

### 3. Implemented Modules

1. KITTI Raw dataset loading.
2. Camera-LiDAR calibration loading.
3. LiDAR point cloud projection onto camera images.
4. Synthetic rotation and translation drift generation.
5. Before-and-after calibration visualization.
6. Pixel displacement analysis.
7. Threshold-based drift detection.
8. Multi-frame drift evaluation.
9. CNN-based calibration correction experiment.
10. Classical optimization-based calibration correction.
11. Experimental multi-frame correction fusion.
12. Rotation and translation error evaluation.
13. CPU evaluation runtime measurement.

### 4. Drift Detection Results

Dataset: KITTI Raw  
Frames evaluated: 20  
Detection threshold: 3.0 pixels

| Perturbation | Mean Shift | Median Shift | P90 Shift | Detection |
|---|---:|---:|---:|---|
| No Drift | 0.000 px | 0.000 px | 0.000 px | No Drift |
| Rotation Y - 0.25° | 3.770 px | 3.529 px | 4.824 px | Detected |
| Rotation Y - 0.50° | 7.530 px | 7.052 px | 9.621 px | Detected |
| Rotation Y - 1.00° | 15.023 px | 14.084 px | 19.139 px | Detected |
| Rotation Y - 2.00° | 29.902 px | 28.084 px | 37.878 px | Detected |
| Translation X - 5 cm | 3.129 px | 2.875 px | 5.409 px | Detected |
| Translation X - 10 cm | 6.241 px | 5.743 px | 10.803 px | Detected |
| Translation X - 20 cm | 12.416 px | 11.448 px | 21.548 px | Detected |

### 5. Drift Classification Evaluation

Synthetic evaluation across 20 frames and 8 test conditions.

| Metric | Result |
|---|---:|
| True Positive | 134 |
| False Positive | 0 |
| True Negative | 20 |
| False Negative | 6 |
| Precision | 100.00% |
| Recall | 95.71% |
| Accuracy | 96.25% |

These metrics are based on synthetic test conditions and a 3-pixel threshold. They should not be interpreted as real-world vehicle performance.

The confidence score is heuristic and is not a statistically calibrated probability.

### 6. Classical Calibration Baseline

A multi-frame classical optimization approach was implemented using image edges and distance transforms.

Test configuration:
- KITTI frames: 10
- Point sampling step: 10
- Optimization method: Powell
- Optimized parameters: Pitch and Translation X
- Injected pitch drift: +0.5°
- Injected translation X drift: +0.10 m

Results:

| Parameter | Injected Drift | Estimated Correction |
|---|---:|---:|
| Pitch | +0.50000° | -0.52722° |
| Translation X | +0.10000 m | -0.10998 m |

Residual calibration error:
- Rotation: 0.02722°
- Translation: 1.00251 cm

Alignment score:
- Before correction: 9.42540
- After correction: 9.32711
- Improvement: approximately 1.04%

This experiment demonstrates recovery of the tested pitch and X translation perturbations. It does not establish full 6-DoF calibration correction.

Output images:
- `outputs/classical_baseline/before_correction.png`
- `outputs/classical_baseline/after_correction.png`

### 7. CNN Model Evaluation

A CNN-based calibration correction model was trained and evaluated experimentally.

Evaluation configuration:
- Checkpoint: `checkpoints/fixed_8_frames/best.pt`
- Evaluation frames: 80
- Random seed: 42
- Device: CPU

Results:

| Metric | CNN Result |
|---|---:|
| Mean Rotation Error | 1.1269° |
| Median Rotation Error | 1.1140° |
| Mean Translation Error | 11.5630 cm |
| Median Translation Error | 10.9695 cm |

Per-axis rotation error:
- Roll: 0.5771°
- Pitch: 0.6244°
- Yaw: 0.5498°

Per-axis translation error:
- X: 5.6516 cm
- Y: 5.9545 cm
- Z: 6.0861 cm

The CNN did not outperform the zero-correction baseline in this evaluation. Further model development and validation are required.

### 8. Multi-Frame Fusion Experiment

A multi-frame prediction fusion experiment was implemented to combine correction estimates from multiple frames.

The experiment executed successfully and generated before-and-after visualization outputs.

However, the fused correction did not improve calibration error compared with the zero-correction baseline in the tested case.

This module remains experimental.

### 9. Runtime Evaluation

Hardware: CPU  
Evaluation frames: 80

| Metric | Result |
|---|---:|
| Total Evaluation Time | 6.67 seconds |
| Average Evaluation Time | 0.083 seconds/frame |

This is the total evaluation pipeline time per frame, not isolated CNN inference latency.

### 10. How to Run

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run drift detection:

```powershell
python detect_drift.py
```

Run classical baseline:

```powershell
python correct_calibration.py
```

Run CNN evaluation:

```powershell
python main.py evaluate --weights checkpoints/fixed_8_frames/best.pt --limit 80 --seed 42 --device cpu
```

Check available commands:

```powershell
python main.py --help
```

### 11. Current Limitations

- Experiments use synthetic calibration perturbations.
- Evaluation uses 443 paired frames from one KITTI Raw drive.
- Drift detection was evaluated on 20 frames from the available drive.
- The CNN did not outperform the zero-correction baseline.
- Multi-frame CNN fusion did not demonstrate improved correction.
- Classical correction is limited to pitch and translation X.
- Alignment improvement in the classical experiment was approximately 1.04%.
- Confidence is heuristic, not statistically calibrated.
- Drive-level train/test separation has not been established.
- nuScenes cross-dataset generalization has not been evaluated.
- Real-world online calibration correction has not been validated.

### 12. Future Improvements

- Improve CNN training and generalization.
- Evaluate on additional independent KITTI drives.
- Implement robust full 6-DoF calibration correction.
- Improve multi-frame temporal fusion.
- Evaluate drift detection across different scene types.
- Validate on nuScenes without retraining.
- Measure isolated model inference latency.
- Add uncertainty-aware correction and insufficient-information handling.

### 13. Dataset

KITTI Raw Dataset:

https://www.cvlibs.net/datasets/kitti/raw_data.php

Dataset usage is subject to the KITTI dataset terms and license.

### 14. Project Status

**Status: Experimental Research Prototype**

The project currently demonstrates camera-LiDAR projection, synthetic calibration drift analysis, threshold-based drift detection, a classical correction experiment, and experimental CNN-based correction and fusion.

The results show promising synthetic drift detection behavior, while reliable automatic 6-DoF self-healing remains future work.
