from pathlib import Path
import numpy as np
import cv2


def _parse_calib(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        try:
            values[key] = np.asarray([float(x) for x in raw.split()], dtype=np.float64)
        except ValueError:
            pass
    required = ("P2", "R0_rect", "Tr_velo_to_cam")
    missing = [k for k in required if k not in values]
    if missing:
        raise ValueError(f"Calibration file missing keys: {missing}")
    P2 = values["P2"].reshape(3, 4)
    R0_rect = values["R0_rect"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :] = values["Tr_velo_to_cam"].reshape(3, 4)
    return P2, R0_rect, Tr


class KITTIOdometry:
    def __init__(self, root, sequence="00"):
        self.sequence_dir = Path(root) / "sequences" / str(sequence).zfill(2)
        self.image_dir = self.sequence_dir / "image_2"
        self.lidar_dir = self.sequence_dir / "velodyne"
        calib_path = self.sequence_dir / "calib.txt"
        if not self.image_dir.exists() or not self.lidar_dir.exists() or not calib_path.exists():
            raise FileNotFoundError(
                f"Expected image_2/, velodyne/, calib.txt inside {self.sequence_dir}"
            )
        self.images = sorted(self.image_dir.glob("*.png"))
        self.scans = sorted(self.lidar_dir.glob("*.bin"))
        self.frames = sorted(set(p.stem for p in self.images) & set(p.stem for p in self.scans))
        self.P2, self.R0_rect, self.T_cam_velo = _parse_calib(calib_path)
        if not self.frames:
            raise RuntimeError(f"No paired PNG images and BIN scans found in {self.sequence_dir}")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        stem = self.frames[index]
        image = cv2.imread(str(self.image_dir / f"{stem}.png"))
        if image is None:
            raise RuntimeError(f"Could not read image {stem}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        points = np.fromfile(self.lidar_dir / f"{stem}.bin", dtype=np.float32).reshape(-1, 4)
        return image, points
