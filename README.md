# Self-Healing Sensor Fusion

A starter implementation for targetless camera–LiDAR extrinsic calibration drift detection and correction.

## What this version contains

- KITTI odometry sequence loader (`image_2`, `velodyne`, `calib.txt`)
- LiDAR-to-camera projection and depth-map generation
- Synthetic rotation/translation drift injection
- Before/after overlay visualisation
- A PyTorch CNN regressor that predicts a 6-DoF correction
- A simple temporal drift/confidence monitor
- Evaluation script for rotation and translation error

> **Important:** This is a working research starter, not a finished or safety-certified vehicle calibration system. Train and evaluate it on real KITTI sequences before claiming performance. The learned model needs a representative dataset and enough GPU/CPU time.

## 1. Environment

Python 3.10–3.12 is recommended. From this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your machine from https://pytorch.org/get-started/locally/ if the default install does not match your hardware.

## 2. Dataset layout

Download the **KITTI Odometry** dataset (image sequences and Velodyne scans) and extract it like this:

```text
dataset/
  sequences/
    00/
      image_2/
        000000.png
      velodyne/
        000000.bin
      calib.txt
    01/
      ...
```

The calibration file must contain `P2`, `R0_rect`, and `Tr_velo_to_cam` entries.

## 3. Milestone 1 — project LiDAR onto image

```powershell
python main.py visualize --root dataset --sequence 00 --frame 0
```

The script saves `outputs/overlay_00_000000.png` and `outputs/depth_00_000000.png`.

Inject a known calibration error:

```powershell
python main.py visualize --root dataset --sequence 00 --frame 0 --yaw 0.5 --tx 0.10
```

Angles are degrees; translations are metres.

## 4. Milestone 2 — create synthetic training data and train

```powershell
python main.py train --root dataset --sequence 00 --epochs 5 --limit 300
```

This creates random calibration perturbations on the fly. The target is the inverse perturbation (the correction that returns to the factory calibration). Start with a small subset. Increase sequences and epochs only after checking the overlays.

## 5. Predict correction / evaluate

```powershell
python main.py predict --root dataset --sequence 00 --frame 0 --weights checkpoints/best.pt --yaw 0.5 --tx 0.10
python main.py evaluate --root dataset --sequence 00 --weights checkpoints/best.pt --limit 100
```

The first command compares the deliberately perturbed projection with the corrected projection.

## Notes and limitations

- This starter uses KITTI Odometry calibration and the `image_2` camera.
- Train/test separation must be by **drive/sequence**, never by neighbouring frames. Do not report training-sequence results as generalisation.
- The model predicts Euler-angle rotation corrections plus XYZ translation. This is convenient for a starter implementation; rotation representations and loss scaling should be studied before a stronger system.
- A single-frame confidence estimate is only a heuristic. The temporal monitor smooths recent drift scores but is not a calibrated probability.
- A real cross-dataset claim requires a separate nuScenes data adapter and testing with no retraining. That adapter is not included in this first starter.
- The classical baseline, online runtime optimisation, ROS 2 integration, and rigorous uncertainty calibration remain follow-up milestones.
