
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.kitti import KITTIRaw
from src.geometry import perturb_extrinsic, project_lidar
from src.visualize import make_overlay, save_depth
from src.model import CalibrationNet

from src.training import (
    split_calibration_dataset,
    train_model,
    predict_one,
    evaluate_model,
)


DEFAULT_ROOT = "dataset/kitti"

# Parameter scales: degrees for rotation, meters for translation.
PARAM_SCALES = np.array(
    [2.0, 2.0, 2.0, 0.2, 0.2, 0.2],
    dtype=np.float64
)


def load_dataset(root):
    """Load KITTI Raw camera and LiDAR data."""

    dataset = KITTIRaw(root)

    if len(dataset) == 0:
        raise RuntimeError(
            f"No paired KITTI Raw frames found in: {root}"
        )

    return dataset


def get_frame(root, frame):
    """Load one camera image and LiDAR frame."""

    dataset = load_dataset(root)

    if frame < 0 or frame >= len(dataset):
        raise IndexError(
            f"Frame {frame} is out of range. "
            f"Available frames: 0 to {len(dataset) - 1}"
        )

    image, points = dataset[frame]

    return dataset, image, points


def load_model_weights(model, weights, device):
    """Load trained model weights."""

    weights_path = Path(weights)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}\n"
            "Train the model first."
        )

    state = torch.load(
        weights_path,
        map_location=device
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    return model


def save_overlay(image, points, dataset, transform, output_path):
    """Project LiDAR points and save camera overlay."""

    depth = project_lidar(
        points,
        image.shape[1],
        image.shape[0],
        dataset.P2,
        dataset.R0_rect,
        transform
    )

    cv2.imwrite(
        str(output_path),
        make_overlay(image, depth)
    )

    return depth


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def command_visualize(args):

    ds, image, points = get_frame(
        args.root,
        args.frame
    )

    T_used = perturb_extrinsic(
        ds.T_cam_velo,
        args.roll,
        args.pitch,
        args.yaw,
        args.tx,
        args.ty,
        args.tz
    )

    depth = project_lidar(
        points,
        image.shape[1],
        image.shape[0],
        ds.P2,
        ds.R0_rect,
        T_used
    )

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    overlay_path = (
        output_dir / f"overlay_frame_{args.frame:06d}.png"
    )

    depth_path = (
        output_dir / f"depth_frame_{args.frame:06d}.png"
    )

    cv2.imwrite(
        str(overlay_path),
        make_overlay(image, depth)
    )

    save_depth(depth, depth_path)

    print("\nVisualization completed.")
    print(f"Frame: {args.frame}")
    print(f"Image shape: {image.shape}")
    print(f"LiDAR shape: {points.shape}")
    print(f"Saved overlay: {overlay_path}")
    print(f"Saved depth map: {depth_path}")


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def command_train(args):

    ds = load_dataset(args.root)

    print("\nKITTI Raw Dataset")
    print("-----------------")
    print(f"Total paired frames: {len(ds)}")

    train_data, val_data = split_calibration_dataset(
        ds,
        limit=args.limit,
        val_fraction=args.val_fraction,
        seed=args.seed
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(args.device == "cuda")
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(args.device == "cuda")
    )

    print("\nDataset Split")
    print("-----------------")
    print(f"Training frames: {len(train_data)}")
    print(f"Validation frames: {len(val_data)}")

    model = CalibrationNet()

    print("\nTraining Configuration")
    print("-----------------")
    print(f"Device: {args.device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")

    train_model(
        model,
        train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def command_predict(args):

    ds, image, points = get_frame(
        args.root,
        args.frame
    )

    T_bad = perturb_extrinsic(
        ds.T_cam_velo,
        args.roll,
        args.pitch,
        args.yaw,
        args.tx,
        args.ty,
        args.tz
    )

    model = CalibrationNet()

    model = load_model_weights(
        model,
        args.weights,
        args.device
    )

    correction = predict_one(
        model,
        image,
        points,
        ds,
        T_bad,
        args.device
    )

    print("\nPredicted Calibration Correction")
    print("--------------------------------")
    print(
        "[roll, pitch, yaw in degrees, "
        "tx, ty, tz in meters]"
    )

    print(
        np.array2string(
            correction,
            precision=5
        )
    )

    T_corrected = perturb_extrinsic(
        T_bad,
        *correction.tolist()
    )

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    before_path = output_dir / "predict_before.png"
    after_path = output_dir / "predict_after.png"

    save_overlay(
        image, points, ds, T_bad, before_path
    )

    save_overlay(
        image, points, ds, T_corrected, after_path
    )

    print("\nPrediction completed.")
    print(f"Saved before correction: {before_path}")
    print(f"Saved after correction: {after_path}")


# --------------------------------------------------
# MULTI-FRAME SENSOR FUSION
# --------------------------------------------------

def robust_fuse_predictions(predictions):
    """
    Combine multiple six-parameter correction estimates.

    Uses coordinate-wise median and MAD-based outlier rejection.
    Returns the fused estimate and an inlier mask.
    """

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    if predictions.ndim != 2 or predictions.shape[1] != 6:
        raise ValueError(
            "Predictions must have shape (number_of_frames, 6)"
        )

    if len(predictions) == 0:
        raise ValueError("No predictions available for fusion.")

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Predictions contain NaN or infinite values.")

    normalized = predictions / PARAM_SCALES

    center = np.median(normalized, axis=0)

    absolute_deviation = np.abs(normalized - center)

    mad = np.median(absolute_deviation, axis=0)

    robust_scale = 1.4826 * mad

    # Avoid division by zero when estimates are identical.
    robust_scale = np.maximum(robust_scale, 1e-6)

    robust_scores = absolute_deviation / robust_scale

    inlier_mask = np.all(
        robust_scores <= 3.5,
        axis=1
    )

    # Keep all estimates if the rejection rule leaves
    # fewer than half of the available predictions.
    if np.count_nonzero(inlier_mask) < max(
        1, int(np.ceil(len(predictions) / 2))
    ):
        inlier_mask = np.ones(
            len(predictions),
            dtype=bool
        )

    fused = np.median(
        predictions[inlier_mask],
        axis=0
    )

    return fused, inlier_mask


def command_fuse(args):

    ds = load_dataset(args.root)

    start = args.start_frame
    end = start + args.num_frames

    if start < 0 or end > len(ds):
        raise IndexError(
            f"Requested frames {start} to {end - 1}, "
            f"but available frames are 0 to {len(ds) - 1}."
        )

    model = CalibrationNet()

    model = load_model_weights(
        model,
        args.weights,
        args.device
    )

    # Apply the same injected calibration drift
    # to every frame before estimating corrections.
    T_bad = perturb_extrinsic(
        ds.T_cam_velo,
        args.roll,
        args.pitch,
        args.yaw,
        args.tx,
        args.ty,
        args.tz
    )

    predictions = []

    print("\nMULTI-FRAME SENSOR FUSION")
    print("=" * 65)
    print(f"Starting frame : {start}")
    print(f"Number of frames : {args.num_frames}")
    print(f"Device : {args.device}")
    print("Collecting correction estimates...\n")

    for frame_index in range(start, end):

        image, points = ds[frame_index]

        correction = predict_one(
            model,
            image,
            points,
            ds,
            T_bad,
            args.device
        )

        correction = np.asarray(
            correction,
            dtype=np.float64
        ).reshape(6)

        predictions.append(correction)

        print(
            f"Frame {frame_index}: "
            f"{np.array2string(correction, precision=4)}"
        )

    predictions = np.asarray(predictions)

    fused_correction, inlier_mask = (
        robust_fuse_predictions(predictions)
    )

    print("\nFUSION RESULTS")
    print("=" * 65)
    print(f"Total estimates : {len(predictions)}")
    print(f"Inlier estimates : {np.count_nonzero(inlier_mask)}")
    print(f"Rejected estimates : {np.count_nonzero(~inlier_mask)}")

    print("\nFused correction:")
    print("[roll, pitch, yaw in degrees, tx, ty, tz in meters]")

    print(
        np.array2string(
            fused_correction,
            precision=5
        )
    )

    T_corrected = perturb_extrinsic(
        T_bad,
        *fused_correction.tolist()
    )

    # Save before/after overlays for the first selected frame.
    reference_image, reference_points = ds[start]

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    before_path = output_dir / "fusion_before.png"
    after_path = output_dir / "fusion_after.png"

    save_overlay(
        reference_image,
        reference_points,
        ds,
        T_bad,
        before_path
    )

    save_overlay(
        reference_image,
        reference_points,
        ds,
        T_corrected,
        after_path
    )

    np.save(
        output_dir / "fusion_predictions.npy",
        predictions
    )

    np.save(
        output_dir / "fusion_inliers.npy",
        inlier_mask
    )

    np.save(
        output_dir / "fusion_correction.npy",
        fused_correction
    )

    print("\nMulti-frame fusion completed.")
    print(f"Saved before overlay : {before_path}")
    print(f"Saved after overlay : {after_path}")
    print(f"Saved all estimates : {output_dir / 'fusion_predictions.npy'}")
    print(f"Saved inlier mask : {output_dir / 'fusion_inliers.npy'}")
    print(f"Saved fused correction : {output_dir / 'fusion_correction.npy'}")


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def command_evaluate(args):

    ds = load_dataset(args.root)

    model = CalibrationNet()

    model = load_model_weights(
        model,
        args.weights,
        args.device
    )

    evaluation_limit = min(
        args.limit,
        len(ds)
    )

    print("\nModel Evaluation")
    print("----------------")
    print(f"Dataset frames: {len(ds)}")
    print(f"Evaluation frames: {evaluation_limit}")
    print(f"Device: {args.device}")

    results = evaluate_model(
        model,
        ds,
        limit=evaluation_limit,
        device=args.device,
        seed=args.seed
    )

    print("\nEvaluation Summary")
    print("------------------")

    for key, value in results.items():
        print(f"{key}: {value}")


# --------------------------------------------------
# ARGUMENT PARSER
# --------------------------------------------------

def add_device_argument(parser):

    parser.add_argument(
        "--device",
        default=(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    )


def add_drift_arguments(parser):

    for name in (
        "roll", "pitch", "yaw",
        "tx", "ty", "tz"
    ):
        parser.add_argument(
            f"--{name}",
            type=float,
            default=0.0
        )


def build_parser():

    parser = argparse.ArgumentParser(
        description="Self-Healing Camera-LiDAR Sensor Fusion"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )

    # VISUALIZE

    v = sub.add_parser(
        "visualize",
        help="Project LiDAR points into a camera image"
    )

    v.add_argument("--root", default=DEFAULT_ROOT)
    v.add_argument("--frame", type=int, default=0)
    add_drift_arguments(v)
    v.set_defaults(func=command_visualize)

    # TRAIN

    t = sub.add_parser(
        "train",
        help="Train model using synthetic calibration drift"
    )

    t.add_argument("--root", default=DEFAULT_ROOT)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--limit", type=int, default=300)
    t.add_argument("--batch-size", type=int, default=2)
    t.add_argument("--lr", type=float, default=0.0002)
    t.add_argument("--val-fraction", type=float, default=0.20)
    t.add_argument("--seed", type=int, default=42)
    add_device_argument(t)

    t.add_argument(
        "--checkpoint-dir",
        default="checkpoints"
    )

    t.set_defaults(func=command_train)

    # PREDICT

    p = sub.add_parser(
        "predict",
        help="Predict correction for a drifted calibration"
    )

    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--weights", default="checkpoints/best.pt")
    add_device_argument(p)
    add_drift_arguments(p)
    p.set_defaults(func=command_predict)

    # MULTI-FRAME FUSION

    f = sub.add_parser(
        "fuse",
        help="Fuse correction estimates from multiple frames"
    )

    f.add_argument("--root", default=DEFAULT_ROOT)
    f.add_argument("--start-frame", type=int, default=0)
    f.add_argument("--num-frames", type=int, default=5)
    f.add_argument("--weights", default="checkpoints/best.pt")
    add_device_argument(f)
    add_drift_arguments(f)
    f.set_defaults(func=command_fuse)

    # EVALUATE

    e = sub.add_parser(
        "evaluate",
        help="Evaluate trained calibration model"
    )

    e.add_argument("--root", default=DEFAULT_ROOT)
    e.add_argument("--weights", default="checkpoints/best.pt")
    e.add_argument("--limit", type=int, default=100)
    e.add_argument("--seed", type=int, default=123)
    add_device_argument(e)
    e.set_defaults(func=command_evaluate)

    return parser


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    args = build_parser().parse_args()

    try:
        args.func(args)

    except Exception as error:
        print("\nERROR:")
        print(error)
        raise
