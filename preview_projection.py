
import cv2
from pathlib import Path

from src.kitti import KITTIRaw
from src.geometry import project_lidar
from src.visualize import make_overlay, save_depth


# Load KITTI Raw dataset
dataset = KITTIRaw("dataset/kitti")

# Load first paired frame
image, points = dataset[0]

# Project LiDAR points onto camera image
depth = project_lidar(
    points,
    image.shape[1],
    image.shape[0],
    dataset.P2,
    dataset.R0_rect,
    dataset.T_cam_velo
)

# Create output folder
Path("outputs").mkdir(exist_ok=True)

# Generate overlay and depth map
overlay = make_overlay(image, depth)

cv2.imwrite("outputs/kitti_projection_overlay.png", overlay)
save_depth(depth, "outputs/kitti_depth_map.png")

print("Projection completed!")
print("Total paired frames:", len(dataset))
print("Image shape:", image.shape)
print("LiDAR points:", len(points))
print("Valid projected pixels:", (depth > 0).sum())
print("Overlay: outputs/kitti_projection_overlay.png")
print("Depth map: outputs/kitti_depth_map.png")
