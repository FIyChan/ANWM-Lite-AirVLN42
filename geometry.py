"""相机光学坐标为 x 向右、y 向下、z 向前。位姿把相机坐标变换到世界坐标。"""
import numpy as np


def camera_pose(row):
    tx, ty, tz, x, y, z, w = row
    norm = np.linalg.norm([x, y, z, w])
    if norm < 1e-8 or not np.isfinite(row).all():
        raise ValueError("Invalid camera pose")
    x, y, z, w = np.array([x, y, z, w]) / norm
    pose = np.eye(4)
    pose[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ]
    pose[:3, 3] = [tx, ty, tz]
    return pose


def relative_action(source, target):
    offset = source[:3, :3].T @ (target[:3, 3] - source[:3, 3])
    # Vicon 世界 z 轴向上，用光轴在水平面上的投影计算航向。
    a = np.arctan2(source[1, 2], source[0, 2])
    b = np.arctan2(target[1, 2], target[0, 2])
    return np.array([*offset, np.arctan2(np.sin(b-a), np.cos(b-a))], np.float32)


def project_frame(color, depth, source, target, intrinsics):
    """前向投影，多个源像素撞到同一目标像素时只保留最近的深度。"""
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics
    y, x = np.nonzero((depth > 0) & np.isfinite(depth))
    z = depth[y, x]
    points = np.stack([(x-cx)*z/fx, (y-cy)*z/fy, z])
    rotation = target[:3, :3].T
    moved = (rotation @ source[:3, :3]) @ points
    moved += (rotation @ (source[:3, 3] - target[:3, 3]))[:, None]
    front = moved[2] > 1e-5
    X, Y, Z = moved[:, front]
    u = np.rint(fx*X/Z + cx).astype(int)
    v = np.rint(fy*Y/Z + cy).astype(int)
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    dest = v[valid]*w + u[valid]
    nearest = np.lexsort((Z[valid], dest))
    pixels, first = np.unique(dest[nearest], return_index=True)
    output = np.zeros_like(color)
    output.reshape(-1, 3)[pixels] = color[y[front], x[front]][valid][nearest[first]]
    mask = np.zeros(h*w, dtype=bool)
    mask[pixels] = True
    return output, mask.reshape(h, w)
