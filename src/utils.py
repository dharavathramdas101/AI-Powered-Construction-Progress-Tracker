"""
Shared geometry utilities used across pipeline stages.
"""

from pathlib import Path
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[Path]:
    """Return sorted list of image files in a folder."""
    return sorted(
        f for f in folder.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    )


def pinhole_project(
    P_world: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    fx: float, fy: float,
    cx: float, cy: float,
) -> tuple[float, float] | None:
    """
    Project a 3D world point to image pixel (u, v) using pinhole camera model.
    Returns None if the point is behind the camera (z <= 0).

    P_cam = R @ P_world + t
    u = fx * (P_cam.x / P_cam.z) + cx
    v = fy * (P_cam.y / P_cam.z) + cy
    """
    P_cam = R @ P_world + t
    if P_cam[2] <= 0:
        return None
    u = fx * (P_cam[0] / P_cam[2]) + cx
    v = fy * (P_cam[1] / P_cam[2]) + cy
    return u, v


def bbox_contains(u: float, v: float, bbox: list[float]) -> bool:
    """Check if pixel (u, v) falls inside an axis-aligned bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return x1 <= u <= x2 and y1 <= v <= y2


def voxelize(points: np.ndarray, voxel_size: float) -> set[tuple[int, int, int]]:
    """Convert an Nx3 point array to a set of occupied voxel grid indices."""
    idxs = np.floor(points / voxel_size).astype(int)
    return set(map(tuple, idxs))
