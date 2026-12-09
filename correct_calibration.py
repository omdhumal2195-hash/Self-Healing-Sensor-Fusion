
import cv2
import numpy as np
from pathlib import Path
from scipy.optimize import minimize

from src.kitti import KITTIRaw
from src.geometry import transform_points, params_to_transform


OUTPUT = Path("outputs/classical_baseline")
OUTPUT.mkdir(parents=True, exist_ok=True)

FRAME_COUNT = 10
POINT_STEP = 10

INJECTED_DRIFT = [0, 0.5, 0, 0.10, 0, 0]


def project_points(points, T, dataset, width, height):
    cam = transform_points(points, T)

    rect = np.eye(4)
    rect[:3, :3] = dataset.R0_rect

    cam_rect = transform_points(cam, rect)

    valid = cam_rect[:, 2] > 0.1
    cam_rect = cam_rect[valid]

    if len(cam_rect) == 0:
        return np.empty((0, 2)), np.empty(0)

    uvw = (
        dataset.P2
        @ np.c_[cam_rect, np.ones(len(cam_rect))].T
    ).T

    uv = uvw[:, :2] / uvw[:, 2:3]

    inside = (
        (uvw[:, 2] > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )

    return uv[inside], cam_rect[inside, 2]


def create_overlay(image, uv, depths, filename):
    output = image.copy()

    if len(uv):
        colors = cv2.applyColorMap(
            np.clip(depths * 255 / 50, 0, 255).astype(np.uint8),
            cv2.COLORMAP_JET
        ).reshape(-1, 3)

        for (u, v), color in zip(uv.astype(int), colors):
            cv2.circle(
                output,
                (u, v),
                1,
                tuple(int(x) for x in color),
                -1
            )

    cv2.imwrite(
        str(filename),
        cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    )


def prepare_frames(dataset):
    frames = []

    count = min(FRAME_COUNT, len(dataset))

    for index in range(count):
        image, points = dataset[index]

        height, width = image.shape[:2]

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        edges = cv2.Canny(gray, 80, 160)

        distance_map = cv2.distanceTransform(
            255 - edges,
            cv2.DIST_L2,
            3
        )

        frames.append({
            "image": image,
            "points": points[::POINT_STEP],
            "distance_map": distance_map,
            "width": width,
            "height": height,
            "index": index
        })

        print(
            f"Prepared frame {index + 1}/{count}"
        )

    return frames


def frame_alignment_error(frame, T_candidate, dataset):
    uv, depths = project_points(
        frame["points"],
        T_candidate,
        dataset,
        frame["width"],
        frame["height"]
    )

    selected = (
        (depths > 3)
        & (depths < 50)
    )

    uv = uv[selected]

    if len(uv) < 100:
        return 1000.0

    # Convert projected coordinates into integer pixels.
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)

    # Fix: keep pixel indices within image boundaries.
    u = np.clip(
        u,
        0,
        frame["width"] - 1
    )

    v = np.clip(
        v,
        0,
        frame["height"] - 1
    )

    distances = frame["distance_map"][v, u]

    distances = np.clip(
        distances,
        0,
        20
    )

    return float(np.mean(distances))


def main():
    dataset = KITTIRaw("dataset/kitti")

    if len(dataset) == 0:
        raise RuntimeError("No KITTI frames found.")

    print("\nMULTI-FRAME CLASSICAL BASELINE")
    print("=" * 65)

    print("Preparing KITTI frames...")
    frames = prepare_frames(dataset)

    drift = params_to_transform(INJECTED_DRIFT)

    T_drifted = drift @ dataset.T_cam_velo

    def alignment_error(params):
        correction = params_to_transform([
            0,
            params[0],
            0,
            params[1],
            0,
            0
        ])

        T_candidate = correction @ T_drifted

        scores = []

        for frame in frames:
            score = frame_alignment_error(
                frame,
                T_candidate,
                dataset
            )
            scores.append(score)

        return float(np.median(scores))

    print("\nStarting optimization...")
    print("Optimized parameters: Pitch and Translation X")
    print(f"Frames: {len(frames)}")

    starts = [
        [-0.5, -0.10],
        [-0.5, 0.0],
        [-0.5, 0.10],
        [0.0, -0.10],
        [0.0, 0.0],
        [0.0, 0.10],
        [0.5, -0.10],
        [0.5, 0.0],
        [0.5, 0.10]
    ]

    results = []

    for number, start in enumerate(starts, 1):
        result = minimize(
            alignment_error,
            x0=start,
            method="Powell",
            bounds=[
                (-1.0, 1.0),
                (-0.20, 0.20)
            ],
            options={
                "maxiter": 40,
                "xtol": 0.001
            }
        )

        results.append(result)

        print(
            f"Optimization {number}/{len(starts)} | "
            f"Error: {result.fun:.4f}"
        )

    best = min(results, key=lambda item: item.fun)

    correction = params_to_transform([
        0,
        best.x[0],
        0,
        best.x[1],
        0,
        0
    ])

    T_corrected = correction @ T_drifted

    residual = correction @ drift

    cosine = (
        np.trace(residual[:3, :3]) - 1
    ) / 2

    residual_rotation = np.degrees(
        np.arccos(np.clip(cosine, -1, 1))
    )

    residual_translation = (
        np.linalg.norm(residual[:3, 3]) * 100
    )

    before_errors = []
    after_errors = []

    for frame in frames:
        before_errors.append(
            frame_alignment_error(
                frame,
                T_drifted,
                dataset
            )
        )

        after_errors.append(
            frame_alignment_error(
                frame,
                T_corrected,
                dataset
            )
        )

    before_error = float(np.median(before_errors))
    after_error = float(np.median(after_errors))

    reference = frames[0]

    before_uv, before_depth = project_points(
        reference["points"],
        T_drifted,
        dataset,
        reference["width"],
        reference["height"]
    )

    after_uv, after_depth = project_points(
        reference["points"],
        T_corrected,
        dataset,
        reference["width"],
        reference["height"]
    )

    create_overlay(
        reference["image"],
        before_uv,
        before_depth,
        OUTPUT / "before_correction.png"
    )

    create_overlay(
        reference["image"],
        after_uv,
        after_depth,
        OUTPUT / "after_correction.png"
    )

    print("\nCLASSICAL BASELINE RESULTS")
    print("=" * 65)

    print(f"Frames evaluated: {len(frames)}")

    print("\nEstimated correction")
    print(f"Pitch: {best.x[0]:.5f} degrees")
    print(f"Translation X: {best.x[1]:.5f} meters")

    print("\nResidual calibration error")
    print(f"Rotation: {residual_rotation:.5f} degrees")
    print(f"Translation: {residual_translation:.5f} cm")

    print("\nAlignment comparison")
    print(f"Before: {before_error:.5f}")
    print(f"After:  {after_error:.5f}")

    if after_error < before_error:
        print("Alignment status: IMPROVED")
    else:
        print("Alignment status: NOT IMPROVED")

    print("\nOptimization success:", best.success)
    print("Optimization message:", best.message)

    print("\nSaved files:")
    print(OUTPUT / "before_correction.png")
    print(OUTPUT / "after_correction.png")


if __name__ == "__main__":
    main()
