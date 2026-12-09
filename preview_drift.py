
from pathlib import Path
import cv2
import numpy as np

from src.kitti import KITTIRaw
from src.geometry import project_lidar, perturb_extrinsic
from src.visualize import make_overlay


# 1. Load KITTI dataset
dataset = KITTIRaw("dataset/kitti")

# 2. Load first paired frame
image, points = dataset[0]

# 3. Create output directory
output_dir = Path("outputs/drift")
output_dir.mkdir(parents=True, exist_ok=True)

# 4. Define rotation errors
angles = [0.25, 0.5, 1.0, 2.0]

# 5. Original calibration projection
base_depth = project_lidar(
    points,
    image.shape[1],
    image.shape[0],
    dataset.P2,
    dataset.R0_rect,
    dataset.T_cam_velo
)

base_mask = base_depth > 0

# Save original reference overlay
base_overlay = make_overlay(image, base_depth)
cv2.imwrite(
    "outputs/original_reference.png",
    base_overlay
)

print("Original projection completed.")

# 6. Apply synthetic rotation drift
print("\nSynthetic Drift Alignment Comparison:")

for angle in angles:

    T_drifted = perturb_extrinsic(
        dataset.T_cam_velo,
        yaw=angle
    )

    drift_depth = project_lidar(
        points,
        image.shape[1],
        image.shape[0],
        dataset.P2,
        dataset.R0_rect,
        T_drifted
    )

    # Save drift overlay
    overlay = make_overlay(image, drift_depth)

    filename = f"yaw_drift_{angle:.2f}deg.png"

    cv2.imwrite(
        str(output_dir / filename),
        overlay
    )

    # Calculate pixel mask overlap
    drift_mask = drift_depth > 0

    intersection = np.logical_and(
        base_mask, drift_mask
    ).sum()

    union = np.logical_or(
        base_mask, drift_mask
    ).sum()

    iou = intersection / max(union, 1)

    print(
        f"{angle:.2f} degree | "
        f"IoU: {iou:.4f} | "
        f"Overlap: {intersection} pixels"
    )

print("\nSynthetic drift comparison completed!")
