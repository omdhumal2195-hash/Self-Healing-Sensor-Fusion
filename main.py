import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

from src.kitti import KITTIOdometry
from src.geometry import perturb_extrinsic, project_lidar
from src.visualize import make_overlay, save_depth
from src.model import CalibrationNet
from src.training import SyntheticCalibrationDataset, train_model, predict_one, evaluate_model


def get_frame(root, sequence, frame):
    ds = KITTIOdometry(root, sequence)
    image, points = ds[frame]
    return ds, image, points


def command_visualize(args):
    ds, image, points = get_frame(args.root, args.sequence, args.frame)
    T_true = ds.T_cam_velo
    T_used = perturb_extrinsic(T_true, args.roll, args.pitch, args.yaw,
                               args.tx, args.ty, args.tz)
    depth = project_lidar(points, image.shape[1], image.shape[0], ds.P2, ds.R0_rect, T_used)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    overlay_path = out / f"overlay_{args.sequence}_{args.frame:06d}.png"
    depth_path = out / f"depth_{args.sequence}_{args.frame:06d}.png"
    cv2.imwrite(str(overlay_path), make_overlay(image, depth))
    save_depth(depth, depth_path)
    print(f"Saved: {overlay_path}")
    print(f"Saved: {depth_path}")


def command_train(args):
    ds = KITTIOdometry(args.root, args.sequence)
    if len(ds) < 2:
        raise RuntimeError("Not enough frames in this sequence.")
    train_data = SyntheticCalibrationDataset(ds, limit=args.limit)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=torch.cuda.is_available())
    model = CalibrationNet()
    train_model(model, loader, epochs=args.epochs, lr=args.lr,
                device=args.device, checkpoint_dir="checkpoints")


def command_predict(args):
    ds, image, points = get_frame(args.root, args.sequence, args.frame)
    T_bad = perturb_extrinsic(ds.T_cam_velo, args.roll, args.pitch, args.yaw,
                              args.tx, args.ty, args.tz)
    model = CalibrationNet()
    state = torch.load(args.weights, map_location=args.device)
    model.load_state_dict(state)
    model.to(args.device).eval()
    correction = predict_one(model, image, points, ds, T_bad, args.device)
    print("Predicted correction [roll,pitch,yaw deg, tx,ty,tz m]:")
    print(np.array2string(correction, precision=5))
    # Apply predicted correction on the left in camera coordinates.
    T_corrected = perturb_extrinsic(T_bad, *correction.tolist())
    bad_depth = project_lidar(points, image.shape[1], image.shape[0],
                              ds.P2, ds.R0_rect, T_bad)
    good_depth = project_lidar(points, image.shape[1], image.shape[0],
                               ds.P2, ds.R0_rect, T_corrected)
    Path("outputs").mkdir(exist_ok=True)
    cv2.imwrite("outputs/predict_before.png", make_overlay(image, bad_depth))
    cv2.imwrite("outputs/predict_after.png", make_overlay(image, good_depth))
    print("Saved outputs/predict_before.png and outputs/predict_after.png")


def command_evaluate(args):
    ds = KITTIOdometry(args.root, args.sequence)
    model = CalibrationNet()
    model.load_state_dict(torch.load(args.weights, map_location=args.device))
    model.to(args.device).eval()
    evaluate_model(model, ds, min(args.limit, len(ds)), args.device)


def build_parser():
    parser = argparse.ArgumentParser(description="Self-Healing Camera-LiDAR Sensor Fusion")
    sub = parser.add_subparsers(dest="command", required=True)

    v = sub.add_parser("visualize", help="Project LiDAR points into a camera image")
    v.add_argument("--root", default="dataset")
    v.add_argument("--sequence", default="00")
    v.add_argument("--frame", type=int, default=0)
    for name in ("roll", "pitch", "yaw", "tx", "ty", "tz"):
        v.add_argument(f"--{name}", type=float, default=0.0)
    v.set_defaults(func=command_visualize)

    t = sub.add_parser("train", help="Train on synthetic calibration drift")
    t.add_argument("--root", default="dataset")
    t.add_argument("--sequence", default="00")
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--limit", type=int, default=300)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.set_defaults(func=command_train)

    p = sub.add_parser("predict", help="Predict correction for a perturbed calibration")
    p.add_argument("--root", default="dataset")
    p.add_argument("--sequence", default="00")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--weights", default="checkpoints/best.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for name in ("roll", "pitch", "yaw", "tx", "ty", "tz"):
        p.add_argument(f"--{name}", type=float, default=0.0)
    p.set_defaults(func=command_predict)

    e = sub.add_parser("evaluate", help="Evaluate on frames from the selected sequence")
    e.add_argument("--root", default="dataset")
    e.add_argument("--sequence", default="00")
    e.add_argument("--weights", default="checkpoints/best.pt")
    e.add_argument("--limit", type=int, default=100)
    e.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    e.set_defaults(func=command_evaluate)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
