
import numpy as np

from src.kitti import KITTIRaw
from src.geometry import transform_points, params_to_transform


def project_points(points, T_cam_velo, dataset, width, height):
    cam = transform_points(points, T_cam_velo)

    rect = np.eye(4)
    rect[:3, :3] = dataset.R0_rect

    cam_rect = transform_points(cam, rect)

    valid = cam_rect[:, 2] > 0.1
    cam_rect = cam_rect[valid]

    uvw = (
        dataset.P2 @
        np.c_[cam_rect, np.ones(len(cam_rect))].T
    ).T

    uv = uvw[:, :2] / uvw[:, 2:3]

    inside = (
        (uvw[:, 2] > 0) &
        (uv[:, 0] >= 0) &
        (uv[:, 0] < width) &
        (uv[:, 1] >= 0) &
        (uv[:, 1] < height)
    )

    return uv[inside], np.where(valid)[0][inside]


dataset = KITTIRaw("dataset/kitti")
image, points = dataset[0]

height, width = image.shape[:2]

original_uv, original_indices = project_points(
    points,
    dataset.T_cam_velo,
    dataset,
    width,
    height
)

translations = [0.05, 0.10, 0.20]

print("Camera X-axis Translation Drift Analysis")
print("Original visible points:", len(original_uv))

for tx in translations:

    # Translation along camera X-axis, in meters
    delta = params_to_transform(
        [0, 0, 0, tx, 0, 0]
    )

    T_drifted = delta @ dataset.T_cam_velo

    drift_uv, drift_indices = project_points(
        points,
        T_drifted,
        dataset,
        width,
        height
    )

    common, original_pos, drift_pos = np.intersect1d(
        original_indices,
        drift_indices,
        return_indices=True
    )

    if len(common) == 0:
        print(f"{tx * 100:.0f} cm: No common points")
        continue

    displacement = np.linalg.norm(
        original_uv[original_pos] -
        drift_uv[drift_pos],
        axis=1
    )

    print(
        f"{tx * 100:.0f} cm | "
        f"Common points: {len(common)} | "
        f"Mean shift: {displacement.mean():.3f} px | "
        f"Median shift: {np.median(displacement):.3f} px | "
        f"P90 shift: {np.percentile(displacement, 90):.3f} px"
    )
