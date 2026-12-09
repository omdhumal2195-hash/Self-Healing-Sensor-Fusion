import random
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from .geometry import perturb_extrinsic, project_lidar
from .model import CalibrationNet


def _make_input(image, points, ds, T):
    h, w = image.shape[:2]
    depth = project_lidar(points, w, h, ds.P2, ds.R0_rect, T)
    rgb = cv2.resize(image, (320, 96), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    d = cv2.resize(depth, (320, 96), interpolation=cv2.INTER_NEAREST)
    d = np.clip(d / 80.0, 0, 1).astype(np.float32)
    x = np.concatenate([rgb, d[..., None]], axis=2)
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).float()


class SyntheticCalibrationDataset(Dataset):
    """Creates unlimited synthetic miscalibration examples from KITTI frames."""
    def __init__(self, kitti, limit=300):
        self.kitti = kitti
        self.indices = list(range(min(len(kitti), limit)))
        if not self.indices:
            raise ValueError("Dataset contains no frames.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, points = self.kitti[self.indices[idx]]
        rot = [random.uniform(-2, 2) for _ in range(3)]
        trans = [random.uniform(-0.20, 0.20) for _ in range(3)]
        T_bad = perturb_extrinsic(self.kitti.T_cam_velo, *rot, *trans)
        x = _make_input(image, points, self.kitti, T_bad)
        # Model input uses bad projection. Target applies the inverse perturbation.
        T_delta_inv = np.linalg.inv(
            perturb_extrinsic(np.eye(4), *rot, *trans)
        )
        # Convert inverse transform to Euler angles + translation.
        R = T_delta_inv[:3, :3]
        pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        target = np.array([np.rad2deg(roll), np.rad2deg(pitch), np.rad2deg(yaw),
                           *T_delta_inv[:3, 3]], dtype=np.float32)
        # Normalize targets to similar numeric ranges for stable optimisation.
        scale = np.array([2, 2, 2, .2, .2, .2], dtype=np.float32)
        return x, torch.from_numpy(target / scale)


def train_model(model, loader, epochs=5, lr=2e-4, device="cpu", checkpoint_dir="checkpoints"):
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.SmoothL1Loss()
    out = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        losses = []
        for x, target in loader:
            x, target = x.to(device), target.to(device)
            pred = model(x)
            loss = loss_fn(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        print(f"Epoch {epoch+1}/{epochs} - loss: {mean_loss:.5f}")
        torch.save(model.state_dict(), out / "latest.pt")
    torch.save(model.state_dict(), out / "best.pt")
    print(f"Saved model: {out / 'best.pt'}")


@torch.no_grad()
def predict_one(model, image, points, ds, T_bad, device="cpu"):
    model.eval()
    x = _make_input(image, points, ds, T_bad).unsqueeze(0).to(device)
    normalized = model(x).squeeze(0).cpu().numpy()
    return normalized * np.array([2, 2, 2, .2, .2, .2], dtype=np.float32)


def evaluate_model(model, ds, limit=100, device="cpu"):
    model.eval()
    rot_errors, trans_errors = [], []
    for i in range(limit):
        image, points = ds[i]
        rot = [random.uniform(-1, 1) for _ in range(3)]
        trans = [random.uniform(-.1, .1) for _ in range(3)]
        T_bad = perturb_extrinsic(ds.T_cam_velo, *rot, *trans)
        pred = predict_one(model, image, points, ds, T_bad, device)
        # Compare predicted correction with the exact inverse perturbation parameters
        # using transform matrices, avoiding Euler-angle wraparound.
        from .geometry import params_to_transform
        T_pred = params_to_transform(pred)
        T_true = np.linalg.inv(params_to_transform([*rot, *trans]))
        R_err = T_pred[:3, :3] @ T_true[:3, :3].T
        angle = np.rad2deg(np.arccos(np.clip((np.trace(R_err)-1)/2, -1, 1)))
        trans_cm = 100 * np.linalg.norm(T_pred[:3, 3] - T_true[:3, 3])
        rot_errors.append(angle)
        trans_errors.append(trans_cm)
    print(f"Rotation error mean: {np.mean(rot_errors):.4f} deg")
    print(f"Translation error mean: {np.mean(trans_errors):.4f} cm")
