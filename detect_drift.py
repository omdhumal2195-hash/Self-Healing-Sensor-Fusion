
import numpy as np

from src.kitti import KITTIRaw
from src.geometry import params_to_transform


THRESHOLD = 3.0
FRAME_LIMIT = 20


def project_points(points, T_cam_velo, dataset, width, height):
    xyz = points[:, :3]

    points_h = np.hstack((
        xyz,
        np.ones((xyz.shape[0], 1))
    ))

    camera_points = (T_cam_velo @ points_h.T).T

    rectified_points = (
        dataset.R0_rect @ camera_points[:, :3].T
    ).T

    rectified_h = np.hstack((
        rectified_points,
        np.ones((rectified_points.shape[0], 1))
    ))

    projected = (dataset.P2 @ rectified_h.T).T

    z = projected[:, 2]
    safe_z = np.where(
        np.abs(z) < 1e-8,
        1e-8,
        z
    )

    u = projected[:, 0] / safe_z
    v = projected[:, 1] / safe_z

    valid = (
        (z > 0)
        & (u >= 0) & (u < width)
        & (v >= 0) & (v < height)
    )

    uv = np.column_stack((
        u[valid],
        v[valid]
    ))

    original_indices = np.where(valid)[0]

    return uv, original_indices


def calculate_confidence(
    mean_shift,
    median_shift,
    p90_shift,
    threshold
):
    """
    Heuristic confidence score.
    This is not a statistically calibrated probability.
    """

    if mean_shift < threshold:
        return 0.0

    score = (
        0.4 * min(mean_shift / (threshold * 3), 1.0)
        + 0.3 * min(median_shift / (threshold * 2), 1.0)
        + 0.3 * min(p90_shift / (threshold * 4), 1.0)
    )

    return float(np.clip(score, 0.0, 1.0))


def calculate_metrics(tp, fp, tn, fn):
    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if (tp + tn + fp + fn) > 0 else 0.0
    )

    return precision, recall, accuracy


def main():
    dataset = KITTIRaw("dataset/kitti")

    if len(dataset) == 0:
        raise RuntimeError("No KITTI frames found.")

    frame_count = min(FRAME_LIMIT, len(dataset))

    tests = [
        (
            "No Drift",
            "0 degrees / 0 cm",
            [0, 0, 0, 0, 0, 0],
            False
        ),
        (
            "Rotation Y",
            "0.25 degrees",
            [0, 0.25, 0, 0, 0, 0],
            True
        ),
        (
            "Rotation Y",
            "0.50 degrees",
            [0, 0.50, 0, 0, 0, 0],
            True
        ),
        (
            "Rotation Y",
            "1.00 degrees",
            [0, 1.00, 0, 0, 0, 0],
            True
        ),
        (
            "Rotation Y",
            "2.00 degrees",
            [0, 2.00, 0, 0, 0, 0],
            True
        ),
        (
            "Translation X",
            "5 cm",
            [0, 0, 0, 0.05, 0, 0],
            True
        ),
        (
            "Translation X",
            "10 cm",
            [0, 0, 0, 0.10, 0, 0],
            True
        ),
        (
            "Translation X",
            "20 cm",
            [0, 0, 0, 0.20, 0, 0],
            True
        )
    ]

    results = {
        (name, label): []
        for name, label, _, _ in tests
    }

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    print("\nKITTI MULTI-FRAME DRIFT DETECTION")
    print("=" * 70)

    print(f"Frames evaluated : {frame_count}")
    print(f"Detection threshold : {THRESHOLD:.2f} pixels")
    print("Confidence : Heuristic score, not calibrated probability")
    print("Evaluation : Synthetic drift and no-drift tests")

    print("=" * 70)

    for frame_index in range(frame_count):

        image, points = dataset[frame_index]
        height, width = image.shape[:2]

        original_uv, original_ids = project_points(
            points,
            dataset.T_cam_velo,
            dataset,
            width,
            height
        )

        for name, label, params, expected_drift in tests:

            drift_transform = params_to_transform(params)

            perturbed_extrinsic = (
                drift_transform @ dataset.T_cam_velo
            )

            drift_uv, drift_ids = project_points(
                points,
                perturbed_extrinsic,
                dataset,
                width,
                height
            )

            _, original_pos, drift_pos = np.intersect1d(
                original_ids,
                drift_ids,
                return_indices=True
            )

            if len(original_pos) == 0:
                continue

            shifts = np.linalg.norm(
                original_uv[original_pos]
                - drift_uv[drift_pos],
                axis=1
            )

            results[(name, label)].extend(
                shifts.tolist()
            )

            frame_mean = float(np.mean(shifts))

            predicted_drift = frame_mean >= THRESHOLD

            if expected_drift and predicted_drift:
                tp += 1

            elif not expected_drift and predicted_drift:
                fp += 1

            elif not expected_drift and not predicted_drift:
                tn += 1

            else:
                fn += 1

        print(
            f"Processed frame {frame_index + 1}/{frame_count}"
        )

    print("\nFINAL AGGREGATED RESULTS")
    print("=" * 90)

    for name, label, _, expected_drift in tests:

        shifts = np.asarray(
            results[(name, label)]
        )

        if shifts.size == 0:
            print(
                f"{name} | {label} | No valid points"
            )
            continue

        mean_shift = float(np.mean(shifts))
        median_shift = float(np.median(shifts))
        p90_shift = float(np.percentile(shifts, 90))

        detected = mean_shift >= THRESHOLD

        confidence = calculate_confidence(
            mean_shift,
            median_shift,
            p90_shift,
            THRESHOLD
        )

        status = (
            "DRIFT DETECTED"
            if detected
            else "NO DRIFT"
        )

        expected = (
            "DRIFT"
            if expected_drift
            else "NO DRIFT"
        )

        print(
            f"\n{name} | {label}\n"
            f"  Expected     : {expected}\n"
            f"  Points       : {len(shifts)}\n"
            f"  Mean shift   : {mean_shift:.3f} px\n"
            f"  Median shift : {median_shift:.3f} px\n"
            f"  P90 shift    : {p90_shift:.3f} px\n"
            f"  Status       : {status}\n"
            f"  Confidence   : {confidence * 100:.1f}%"
        )

    precision, recall, accuracy = calculate_metrics(
        tp,
        fp,
        tn,
        fn
    )

    print("\nDRIFT CLASSIFICATION METRICS")
    print("=" * 70)

    print(f"True Positive  : {tp}")
    print(f"False Positive : {fp}")
    print(f"True Negative  : {tn}")
    print(f"False Negative : {fn}")

    print(f"\nPrecision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"Accuracy  : {accuracy * 100:.2f}%")

    print("\n" + "=" * 70)
    print("Drift detection evaluation completed.")
    print("Note: Metrics are based on synthetic test conditions.")
    print("=" * 70)


if __name__ == "__main__":
    main()
