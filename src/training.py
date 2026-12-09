
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import (
    perturb_extrinsic,
    project_lidar,
    params_to_transform,
)


TARGET_SCALE = np.array(
    [2.0, 2.0, 2.0, 0.20, 0.20, 0.20],
    dtype=np.float32
)


def _make_input(image, points, ds, T):
    """Create a four-channel RGB + LiDAR depth input."""

    h, w = image.shape[:2]

    depth = project_lidar(
        points,
        w,
        h,
        ds.P2,
        ds.R0_rect,
        T
    )

    rgb = cv2.resize(
        image,
        (320, 96),
        interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0

    depth_small = cv2.resize(
        depth,
        (320, 96),
        interpolation=cv2.INTER_NEAREST
    )

    depth_small = np.clip(
        depth_small / 80.0,
        0,
        1
    ).astype(np.float32)

    combined = np.concatenate(
        [rgb, depth_small[..., None]],
        axis=2
    )

    return torch.from_numpy(
        combined.transpose(2, 0, 1).copy()
    ).float()


def _transform_to_params(T):
    """
    Convert a transformation matrix into:
    roll, pitch, yaw in degrees and tx, ty, tz in meters.

    Rotation convention: Rz @ Ry @ Rx.
    """

    R = T[:3, :3]

    pitch = np.arcsin(
        np.clip(-R[2, 0], -1.0, 1.0)
    )

    roll = np.arctan2(
        R[2, 1],
        R[2, 2]
    )

    yaw = np.arctan2(
        R[1, 0],
        R[0, 0]
    )

    return np.array(
        [
            np.rad2deg(roll),
            np.rad2deg(pitch),
            np.rad2deg(yaw),
            T[0, 3],
            T[1, 3],
            T[2, 3]
        ],
        dtype=np.float32
    )


class SyntheticCalibrationDataset(Dataset):
    """Generate synthetic camera-LiDAR calibration drift."""

    def __init__(
        self,
        kitti,
        limit=300,
        indices=None,
        seed=42,
        training=True
    ):

        self.kitti = kitti
        self.seed = seed
        self.training = training
        self.epoch = 0

        if indices is None:
            self.indices = list(
                range(min(len(kitti), limit))
            )
        else:
            self.indices = list(indices)

        if not self.indices:
            raise ValueError(
                "Dataset contains no frames."
            )

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, idx):

        frame_index = self.indices[idx]

        image, points = self.kitti[frame_index]

        if self.training:
            rng = random.Random(
                self.seed + self.epoch * 100000 + frame_index
            )
        else:
            rng = random.Random(
                self.seed + frame_index
            )

        rotation = [
            rng.uniform(-2.0, 2.0)
            for _ in range(3)
        ]

        translation = [
            rng.uniform(-0.20, 0.20)
            for _ in range(3)
        ]

        T_delta = perturb_extrinsic(
            np.eye(4),
            *rotation,
            *translation
        )

        T_bad = T_delta @ self.kitti.T_cam_velo

        x = _make_input(
            image,
            points,
            self.kitti,
            T_bad
        )

        T_inverse = np.linalg.inv(T_delta)

        target = _transform_to_params(T_inverse)

        normalized_target = target / TARGET_SCALE

        return (
            x,
            torch.from_numpy(normalized_target.copy())
        )


def split_calibration_dataset(
    kitti,
    limit=300,
    val_fraction=0.20,
    seed=42
):
    """Split KITTI frames into training and validation sets."""

    if not 0.0 < val_fraction < 1.0:
        raise ValueError(
            "val_fraction must be between 0 and 1."
        )

    total = min(len(kitti), limit)

    if total < 2:
        raise ValueError(
            "At least two frames are required."
        )

    indices = list(range(total))

    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(
        1,
        int(round(total * val_fraction))
    )

    val_count = min(val_count, total - 1)

    val_indices = indices[:val_count]
    train_indices = indices[val_count:]

    train_dataset = SyntheticCalibrationDataset(
        kitti,
        indices=train_indices,
        seed=seed,
        training=True
    )

    val_dataset = SyntheticCalibrationDataset(
        kitti,
        indices=val_indices,
        seed=seed + 10000,
        training=False
    )

    return train_dataset, val_dataset


def train_model(
    model,
    train_loader,
    val_loader=None,
    epochs=5,
    lr=2e-4,
    device="cpu",
    checkpoint_dir="checkpoints"
):
    """Train model and save the best validation checkpoint."""

    device = torch.device(device)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr
    )

    loss_fn = torch.nn.SmoothL1Loss()

    output_dir = Path(checkpoint_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_val_loss = float("inf")

    for epoch in range(epochs):

        dataset = train_loader.dataset

        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)

        model.train()
        train_losses = []

        for x, target in train_loader:

            x = x.to(device)
            target = target.to(device)

            optimizer.zero_grad()

            prediction = model(x)

            loss = loss_fn(
                prediction,
                target
            )

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        train_loss = (
            float(np.mean(train_losses))
            if train_losses else float("nan")
        )

        val_loss = None

        if val_loader is not None:

            model.eval()
            val_losses = []

            with torch.no_grad():

                for x, target in val_loader:

                    x = x.to(device)
                    target = target.to(device)

                    prediction = model(x)

                    loss = loss_fn(
                        prediction,
                        target
                    )

                    val_losses.append(loss.item())

            val_loss = (
                float(np.mean(val_losses))
                if val_losses else float("inf")
            )

        torch.save(
            model.state_dict(),
            output_dir / "latest.pt"
        )

        if val_loss is not None:

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Validation Loss: {val_loss:.6f}"
            )

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                torch.save(
                    model.state_dict(),
                    output_dir / "best.pt"
                )

                print("Best validation model saved.")

        else:

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.6f}"
            )

    if val_loader is None:

        torch.save(
            model.state_dict(),
            output_dir / "best.pt"
        )

        print(
            "WARNING: No validation loader supplied. "
            "best.pt contains the final model."
        )

    print("\nTraining finished.")
    print(f"Latest model: {output_dir / 'latest.pt'}")
    print(f"Best model: {output_dir / 'best.pt'}")

    if val_loader is not None:
        print(f"Best validation loss: {best_val_loss:.6f}")


@torch.no_grad()
def predict_one(
    model,
    image,
    points,
    ds,
    T_bad,
    device="cpu"
):
    """Predict six calibration correction parameters."""

    model.eval()

    x = _make_input(
        image,
        points,
        ds,
        T_bad
    ).unsqueeze(0).to(device)

    normalized = (
        model(x)
        .squeeze(0)
        .cpu()
        .numpy()
    )

    return normalized * TARGET_SCALE


def _rotation_error_degrees(R_pred, R_true):
    """Calculate angular difference between two rotations."""

    R_error = R_pred @ R_true.T

    cosine = (
        np.trace(R_error) - 1.0
    ) / 2.0

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    return float(
        np.rad2deg(np.arccos(cosine))
    )


def evaluate_model(
    model,
    ds,
    limit=100,
    device="cpu",
    seed=123
):
    """Evaluate model using deterministic synthetic drift."""

    model.eval()

    count = min(limit, len(ds))

    if count <= 0:
        raise ValueError(
            "Evaluation requires at least one frame."
        )

    rng = random.Random(seed)

    rotation_errors = []
    translation_errors = []

    rotation_axis_errors = []
    translation_axis_errors = []

    for i in range(count):

        image, points = ds[i]

        rotation = [
            rng.uniform(-1.0, 1.0)
            for _ in range(3)
        ]

        translation = [
            rng.uniform(-0.10, 0.10)
            for _ in range(3)
        ]

        T_delta = perturb_extrinsic(
            np.eye(4),
            *rotation,
            *translation
        )

        T_bad = T_delta @ ds.T_cam_velo

        prediction = predict_one(
            model,
            image,
            points,
            ds,
            T_bad,
            device
        )

        T_pred = params_to_transform(prediction)

        T_true = np.linalg.inv(T_delta)

        # Overall rotation error
        angle_error = _rotation_error_degrees(
            T_pred[:3, :3],
            T_true[:3, :3]
        )

        # Correct axis-wise comparison:
        # Predicted correction vs expected inverse correction.
        true_params = _transform_to_params(T_true)

        axis_rotation_error = np.abs(
            prediction[:3] - true_params[:3]
        )

        axis_translation_error = np.abs(
            T_pred[:3, 3] - T_true[:3, 3]
        ) * 100.0

        translation_error = np.linalg.norm(
            T_pred[:3, 3] - T_true[:3, 3]
        ) * 100.0

        rotation_errors.append(angle_error)
        translation_errors.append(translation_error)

        rotation_axis_errors.append(
            axis_rotation_error
        )

        translation_axis_errors.append(
            axis_translation_error
        )

    rotation_errors = np.array(rotation_errors)
    translation_errors = np.array(translation_errors)

    rotation_axis_errors = np.array(
        rotation_axis_errors
    )

    translation_axis_errors = np.array(
        translation_axis_errors
    )

    print("\nCalibration Model Evaluation")
    print("============================")

    print(f"Evaluation frames: {count}")

    print("\nRotation Error")
    print("----------------------------")

    print(
        f"Mean angular error: "
        f"{np.mean(rotation_errors):.4f} degrees"
    )

    print(
        f"Median angular error: "
        f"{np.median(rotation_errors):.4f} degrees"
    )

    print("\nTranslation Error")
    print("----------------------------")

    print(
        f"Mean translation error: "
        f"{np.mean(translation_errors):.4f} cm"
    )

    print(
        f"Median translation error: "
        f"{np.median(translation_errors):.4f} cm"
    )

    print("\nRotation Axis Absolute Parameter Error")
    print("----------------------------")

    for axis, index in zip(
        ["Roll", "Pitch", "Yaw"],
        range(3)
    ):
        print(
            f"{axis}: "
            f"{np.mean(rotation_axis_errors[:, index]):.4f} degrees"
        )

    print("\nTranslation Axis Absolute Error")
    print("----------------------------")

    for axis, index in zip(
        ["X", "Y", "Z"],
        range(3)
    ):
        print(
            f"{axis}: "
            f"{np.mean(translation_axis_errors[:, index]):.4f} cm"
        )

    return {
        "rotation_mean_deg": float(np.mean(rotation_errors)),
        "rotation_median_deg": float(np.median(rotation_errors)),
        "translation_mean_cm": float(np.mean(translation_errors)),
        "translation_median_cm": float(np.median(translation_errors)),
        "rotation_axis_errors_deg": rotation_axis_errors.mean(axis=0).tolist(),
        "translation_axis_errors_cm": translation_axis_errors.mean(axis=0).tolist(),
        "frames": count
    }
