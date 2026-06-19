"""
Stage 3: Back-project 2D YOLO detections into 3D using COLMAP camera poses.

Why this approach works without a 3D detector:
  COLMAP's sparse reconstruction creates "tracks" — each 3D point knows which
  images it was observed in and its 2D pixel location in each. We exploit this:
  for every 3D point, re-project it into every image it appears in using the
  estimated camera pose (R, t) and intrinsics (K), then check whether the
  projected pixel falls inside any YOLO bounding box. If it does, that detection's
  class label votes for that 3D point (weighted by detection confidence). After
  processing all images, each point gets the label with the most accumulated votes.

  This is NOT 3D detection — it's label propagation via multi-view geometry.
  It works well because COLMAP's points cluster on actual physical surfaces,
  so points inside a "wall" bounding box in multiple views really are wall points.

Projection math (pinhole camera model):
  Given world point P_w, camera rotation R, translation t, intrinsics (fx, fy, cx, cy):
    P_cam = R @ P_w + t          # world → camera frame
    u = fx * (P_cam[0] / P_cam[2]) + cx   # project to image plane
    v = fy * (P_cam[1] / P_cam[2]) + cy

Usage:
  python src/03_project_to_3d.py \\
    --reconstruction data/colmap_t1/sparse/0 \\
    --pointcloud data/colmap_t1/dense/fused.ply \\
    --detections outputs/detections_t1.json \\
    --output-ply outputs/pointclouds/t1_labeled.ply \\
    --output-summary outputs/t1_class_summary.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# RGB color map per class label (for visualizing in 3D viewers)
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "wall":        (160, 160, 160),   # gray
    "rebar":       (220, 120, 30),    # orange
    "scaffolding": (30, 100, 220),    # blue
    "column":      (30, 180, 80),     # green
    "machinery":   (200, 40, 40),     # red
    "vehicle":     (180, 60, 60),     # dark red
    "person":      (240, 220, 30),    # yellow
    "worker":      (240, 200, 30),
    "hardhat":     (255, 165, 0),     # orange
    "vest":        (255, 255, 0),
    "truck":       (150, 50, 50),
    "car":         (130, 40, 40),
    "unlabeled":   (150, 150, 150),   # mid-gray (visible on light background)
}
DEFAULT_COLOR = (200, 200, 200)


def get_color(class_name: str) -> tuple[int, int, int]:
    # Partial match: "safety vest" → "vest", "mobile crane" → "machinery"
    for key, color in CLASS_COLORS.items():
        if key in class_name.lower():
            return color
    return DEFAULT_COLOR


def project_point(
    P_world: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
) -> tuple[float, float] | None:
    """Project a 3D world point into image coordinates. Returns (u, v) or None if behind camera."""
    P_cam = R @ P_world + t
    if P_cam[2] <= 0:
        return None
    u = fx * (P_cam[0] / P_cam[2]) + cx
    v = fy * (P_cam[1] / P_cam[2]) + cy
    return u, v


def point_in_bbox(u: float, v: float, bbox: list[float]) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= u <= x2 and y1 <= v <= y2


def load_colmap_reconstruction(rec_dir: Path):
    """Load COLMAP sparse model via pycolmap."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(rec_dir))
    return rec


def _cam_from_world(image):
    """Return the Rigid3d cam_from_world transform.
    pycolmap 4.0.x: cam_from_world is a callable method, not a property.
    """
    cfw = image.cam_from_world
    return cfw() if callable(cfw) else cfw


def build_rotation_matrix(image) -> np.ndarray:
    """Extract 3x3 world-to-camera rotation from a pycolmap Image."""
    if hasattr(image, "cam_from_world"):
        return np.array(_cam_from_world(image).rotation.matrix())
    return np.array(image.rotation_matrix())


def build_translation(image) -> np.ndarray:
    """Extract world-to-camera translation vector from a pycolmap Image."""
    if hasattr(image, "cam_from_world"):
        return np.array(_cam_from_world(image).translation)
    return np.array(image.tvec)


def get_point3d_ids_for_image(image) -> list[int]:
    """Return list of 3D point IDs visible in this image (-1 = unmatched keypoint).
    pycolmap 4.x: image.points2D is a list of Point2D objects with .point3D_id attribute.
    Older: image.point3D_ids was a direct array.
    """
    p2d = image.points2D
    if callable(p2d):
        p2d = p2d()
    if p2d and hasattr(p2d[0], "point3D_id"):
        return [p.point3D_id for p in p2d]
    return list(p2d)


def get_camera_intrinsics(camera) -> tuple[float, float, float, float]:
    """Extract (fx, fy, cx, cy) from a pycolmap Camera."""
    # pycolmap Camera.params layout depends on model:
    # SIMPLE_PINHOLE / SIMPLE_RADIAL: [f, cx, cy, ...]
    # PINHOLE:                         [fx, fy, cx, cy]
    # RADIAL / OPENCV:                 [f, cx, cy, k1, ...]
    params = camera.params
    # pycolmap 4.x: camera.model_name is a string; older: camera.model.name or str(camera.model)
    if hasattr(camera, "model_name"):
        model = camera.model_name
    elif hasattr(camera.model, "name"):
        model = camera.model.name
    else:
        model = str(camera.model)

    if "SIMPLE_PINHOLE" in model or "SIMPLE_RADIAL" in model:
        f, cx, cy = params[0], params[1], params[2]
        return f, f, cx, cy
    elif "PINHOLE" in model:
        return params[0], params[1], params[2], params[3]
    elif "RADIAL" in model or "OPENCV" in model:
        f, cx, cy = params[0], params[1], params[2]
        return f, f, cx, cy
    else:
        f = params[0]
        cx = camera.width / 2.0
        cy = camera.height / 2.0
        return f, f, cx, cy


def label_sparse_points(
    rec,
    detections: dict[str, list],
) -> dict[int, str]:
    """
    For every 3D point visible in a registered image, project it into that image
    and check against YOLO bboxes. Accumulate confidence-weighted votes per class.
    Return dict: {point3d_id: winning_class_label}.
    """
    # votes[point_id][class_name] = accumulated confidence
    votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    images = rec.images      # {image_id: Image}
    cameras = rec.cameras    # {camera_id: Camera}
    points3D = rec.points3D  # {point3d_id: Point3D}

    total_images = len(images)
    print(f"  Processing {total_images} registered images...")

    for idx, (img_id, image) in enumerate(images.items()):
        img_name = image.name
        img_dets = detections.get(img_name, [])
        if not img_dets:
            continue  # no detections for this image — skip projection

        # Get camera pose and intrinsics
        camera = cameras[image.camera_id]
        R  = build_rotation_matrix(image)
        t  = build_translation(image)
        fx, fy, cx, cy = get_camera_intrinsics(camera)
        W, H = camera.width, camera.height

        # Iterate over 3D points visible in this image via keypoint tracks
        for pt3d_id in get_point3d_ids_for_image(image):
            if pt3d_id == -1:  # unmatched keypoint
                continue
            if pt3d_id not in points3D:
                continue

            P_world = np.array(points3D[pt3d_id].xyz)
            uv = project_point(P_world, R, t, fx, fy, cx, cy)
            if uv is None:
                continue
            u, v = uv

            # Clip to image bounds
            if not (0 <= u < W and 0 <= v < H):
                continue

            # Check against all detections in this image
            for det in img_dets:
                if point_in_bbox(u, v, det["bbox"]):
                    votes[pt3d_id][det["class"]] += det["confidence"]

        if (idx + 1) % max(1, total_images // 10) == 0:
            print(f"    [{idx+1}/{total_images}] images processed, {len(votes)} points labeled so far")

    # Resolve votes → single label per point
    labels: dict[int, str] = {}
    for pt3d_id, class_votes in votes.items():
        labels[pt3d_id] = max(class_votes, key=class_votes.get)

    return labels


def save_labeled_ply(
    dense_ply: Path,
    sparse_labels: dict[int, str],
    rec,
    output_ply: Path,
) -> dict[str, int]:
    """
    Load the dense fused.ply, then for each dense point find the nearest sparse
    labeled point (KD-tree) and inherit its label. Save colorized PLY.

    Returns class point counts.
    """
    import open3d as o3d

    print(f"\n  Loading dense point cloud: {dense_ply}")
    dense_cloud = o3d.io.read_point_cloud(str(dense_ply))
    dense_pts = np.asarray(dense_cloud.points)
    print(f"  Dense cloud: {len(dense_pts):,} points")

    if not sparse_labels:
        print("  [WARN] No sparse points were labeled — all dense points will be 'unlabeled'")
        labeled_names = ["unlabeled"] * len(dense_pts)
    else:
        # Build KD-tree from labeled sparse points for nearest-neighbor lookup
        points3D = rec.points3D
        labeled_ids = list(sparse_labels.keys())
        sparse_xyz = np.array([points3D[pid].xyz for pid in labeled_ids])
        sparse_label_arr = [sparse_labels[pid] for pid in labeled_ids]

        print(f"  Building KD-tree from {len(sparse_xyz):,} labeled sparse points...")
        from scipy.spatial import cKDTree
        tree = cKDTree(sparse_xyz)

        # For each dense point, find nearest labeled sparse point
        # Use a max_distance threshold to avoid labeling points far from any sparse support
        MAX_DIST = 0.5  # meters — tune based on scale of scene
        dists, indices = tree.query(dense_pts, k=1, workers=-1)

        labeled_names = []
        for dist, idx in zip(dists, indices):
            if dist < MAX_DIST:
                labeled_names.append(sparse_label_arr[idx])
            else:
                labeled_names.append("unlabeled")

    # Colorize by class
    colors = np.array([get_color(lbl) for lbl in labeled_names], dtype=np.float64) / 255.0

    labeled_cloud = o3d.geometry.PointCloud()
    labeled_cloud.points = o3d.utility.Vector3dVector(dense_pts)
    labeled_cloud.colors = o3d.utility.Vector3dVector(colors)

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_ply), labeled_cloud)
    print(f"  Saved labeled cloud: {output_ply}")

    # Count points per class
    class_counts: dict[str, int] = {}
    for lbl in labeled_names:
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    return class_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Back-project YOLO detections into 3D using COLMAP camera poses."
    )
    parser.add_argument("--reconstruction", required=True, type=Path,
                        help="COLMAP sparse model dir (e.g. data/colmap_t1/sparse/0)")
    parser.add_argument("--pointcloud", required=True, type=Path,
                        help="Dense fused PLY (e.g. data/colmap_t1/dense/fused.ply)")
    parser.add_argument("--detections", required=True, type=Path,
                        help="JSON from 02_detect.py (e.g. outputs/detections_t1.json)")
    parser.add_argument("--output-ply", required=True, type=Path,
                        help="Output colorized PLY (e.g. outputs/pointclouds/t1_labeled.ply)")
    parser.add_argument("--output-summary", required=True, type=Path,
                        help="Output class count JSON (e.g. outputs/t1_class_summary.json)")
    args = parser.parse_args()

    for p in [args.reconstruction, args.pointcloud, args.detections]:
        if not p.exists():
            print(f"[ERROR] Not found: {p}")
            sys.exit(1)

    print("[1/3] Loading COLMAP reconstruction...")
    rec = load_colmap_reconstruction(args.reconstruction)
    print(f"      {len(rec.images)} registered images, {len(rec.points3D)} sparse 3D points")

    print("\n[2/3] Loading detections...")
    with open(args.detections) as f:
        detections = json.load(f)
    total_dets = sum(len(v) for v in detections.values())
    print(f"      {total_dets} detections across {len(detections)} images")

    print("\n[3/3] Labeling sparse points via back-projection...")
    sparse_labels = label_sparse_points(rec, detections)
    labeled_count = len(sparse_labels)
    print(f"      {labeled_count}/{len(rec.points3D)} sparse points received a label")

    print("\n[4/4] Propagating labels to dense cloud via KD-tree nearest neighbor...")
    class_counts = save_labeled_ply(args.pointcloud, sparse_labels, rec, args.output_ply)

    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_summary, "w") as f:
        json.dump(class_counts, f, indent=2)

    print(f"\n[DONE] Back-projection complete")
    print(f"  Labeled PLY    : {args.output_ply}")
    print(f"  Class summary  : {args.output_summary}")
    print(f"  Class counts   : {dict(sorted(class_counts.items(), key=lambda x: -x[1]))}")


if __name__ == "__main__":
    main()
