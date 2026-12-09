import numpy as np


def euler_xyz_to_matrix(roll_deg, pitch_deg, yaw_deg):
    r, p, y = np.deg2rad([roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def params_to_transform(params):
    roll, pitch, yaw, tx, ty, tz = [float(x) for x in params]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = euler_xyz_to_matrix(roll, pitch, yaw)
    T[:3, 3] = [tx, ty, tz]
    return T


def perturb_extrinsic(T, roll=0, pitch=0, yaw=0, tx=0, ty=0, tz=0):
    """Apply a small left-multiplied perturbation in camera coordinates."""
    return params_to_transform([roll, pitch, yaw, tx, ty, tz]) @ T


def transform_points(points, T):
    xyz1 = np.concatenate([points[:, :3], np.ones((len(points), 1))], axis=1)
    return (T @ xyz1.T).T[:, :3]


def project_lidar(points, width, height, P2, R0_rect, T_cam_velo):
    """Return sparse depth image; nearer points win at duplicate pixels."""
    cam = transform_points(points, T_cam_velo)
    rect = np.eye(4)
    rect[:3, :3] = R0_rect
    cam_rect = transform_points(cam, rect)
    valid = cam_rect[:, 2] > 0.1
    cam_rect = cam_rect[valid]
    if len(cam_rect) == 0:
        return np.zeros((height, width), dtype=np.float32)
    uvw = (P2 @ np.c_[cam_rect, np.ones(len(cam_rect))].T).T
    u = np.round(uvw[:, 0] / uvw[:, 2]).astype(np.int32)
    v = np.round(uvw[:, 1] / uvw[:, 2]).astype(np.int32)
    z = cam_rect[:, 2]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (uvw[:, 2] > 0)
    depth = np.zeros((height, width), dtype=np.float32)
    # Sort far-to-near so nearer points overwrite farther points.
    order = np.argsort(z[inside])[::-1]
    uu, vv, zz = u[inside][order], v[inside][order], z[inside][order]
    depth[vv, uu] = zz
    return depth
