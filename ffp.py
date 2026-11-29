import numpy as np


class SceneProjection:
    """Cache the visible surfaces of the initial RGB-D window in world coordinates."""
    def __init__(self, colors, depths, poses, intrinsics):
        self.intrinsics = intrinsics
        self.height, self.width = depths.shape[1:]
        fx, fy, cx, cy = intrinsics
        points, values = [], []
        # Prefer recent observations when two samples tie in depth.
        for rgb, depth, pose in zip(colors[::-1], depths[::-1], poses[::-1]):
            y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
            z = depth[y, x]
            local = np.stack(((x-cx)*z/fx, (y-cy)*z/fy, z), axis=1)
            points.append(local @ pose[:3, :3].T + pose[:3, 3])
            values.append(rgb[y, x])
        self.points = np.concatenate(points)
        self.colors = np.concatenate(values)
        y, x = np.indices((self.height, self.width))
        self.rays = np.stack(((x-cx)/fx, (y-cy)/fy, np.ones_like(x)), axis=-1)

    def render(self, target):
        fx, fy, cx, cy = self.intrinsics
        local = (self.points - target[:3, 3]) @ target[:3, :3]
        front = np.flatnonzero(local[:, 2] > 1e-5)
        x, y, z = local[front].T
        u = np.rint(fx*x/z + cx).astype(int)
        v = np.rint(fy*y/z + cy).astype(int)
        keep = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        dest = v[keep]*self.width + u[keep]
        order = np.lexsort((z[keep], dest))
        pixels, first = np.unique(dest[order], return_index=True)
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask.flat[pixels] = True
        image.reshape(-1, 3)[pixels] = self.colors[front[keep][order[first]]]
        return image, mask

