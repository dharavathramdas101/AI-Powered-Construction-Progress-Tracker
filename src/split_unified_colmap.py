"""
Split the unified ETH3D COLMAP reconstruction into T1 and T2 point clouds
that share the same coordinate frame — no ICP alignment needed.

Strategy:
  - Sort registered images by filename → even-index images = T1, odd = T2
  - Each 3D point assigned to T1 or T2 by majority-vote over its observer images
  - Labels applied using merged T1+T2 detection JSONs via back-projection
  - Both output PLYs are in the same COLMAP coordinate frame

Usage:
  python src/split_unified_colmap.py
"""

import importlib.util, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RECON_DIR  = Path("data/colmap_eth3d/sparse/0")
DET_T1     = Path("outputs/detections_t1.json")
DET_T2     = Path("outputs/detections_t2.json")
OUT_DIR    = Path("outputs/pointclouds")
OUT_T1_PLY = OUT_DIR / "t1_labeled.ply"
OUT_T2_PLY = OUT_DIR / "t2_labeled.ply"
OUT_T1_SUM = Path("outputs/t1_class_summary.json")
OUT_T2_SUM = Path("outputs/t2_class_summary.json")


def load_module():
    """Import label_sparse_points and get_color from 03_project_to_3d.py."""
    spec = importlib.util.spec_from_file_location(
        "project_to_3d",
        Path(__file__).parent / "03_project_to_3d.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_track_elements(pt):
    """Return list of TrackElement for a Point3D. Handles callable vs property."""
    elems = pt.track.elements
    return elems() if callable(elems) else elems


def main():
    import pycolmap
    import open3d as o3d

    if not RECON_DIR.exists():
        print(f"[ERROR] Unified reconstruction not found: {RECON_DIR}")
        print("        Run:  python src/01_reconstruct.py --images data/eth3d/dslr_images --workspace data/colmap_eth3d --sparse-only")
        sys.exit(1)

    mod = load_module()
    label_sparse_points = mod.label_sparse_points
    get_color = mod.get_color

    print("[1/5] Loading unified COLMAP reconstruction...")
    rec = pycolmap.Reconstruction(str(RECON_DIR))
    print(f"      {len(rec.images)} registered images, {len(rec.points3D):,} 3D points")

    # ── Assign T1/T2 parity by sorted filename index ─────────────────────────
    print("\n[2/5] Assigning images to T1 (even) / T2 (odd) by filename sort order...")
    sorted_ids = sorted(rec.images.keys(), key=lambda iid: rec.images[iid].name)
    id_to_tag = {iid: ("t1" if i % 2 == 0 else "t2") for i, iid in enumerate(sorted_ids)}

    t1_names = sorted(rec.images[iid].name for iid, tag in id_to_tag.items() if tag == "t1")
    t2_names = sorted(rec.images[iid].name for iid, tag in id_to_tag.items() if tag == "t2")
    print(f"      T1: {len(t1_names)} images  (e.g. {t1_names[0]}, {t1_names[1]}, ...)")
    print(f"      T2: {len(t2_names)} images  (e.g. {t2_names[0]}, {t2_names[1]}, ...)")

    # ── Split 3D points by majority observer ─────────────────────────────────
    print("\n[3/5] Splitting 3D points by majority-vote T1/T2 observer...")
    t1_ids, t2_ids = set(), set()
    for pt_id, pt in rec.points3D.items():
        elems = get_track_elements(pt)
        t1_count = sum(1 for e in elems if id_to_tag.get(e.image_id) == "t1")
        t2_count = sum(1 for e in elems if id_to_tag.get(e.image_id) == "t2")
        (t1_ids if t1_count >= t2_count else t2_ids).add(pt_id)
    print(f"      T1 points: {len(t1_ids):,}  |  T2 points: {len(t2_ids):,}")

    # ── Label all points using merged detections ──────────────────────────────
    print("\n[4/5] Labeling points via back-projection (merged T1+T2 detections)...")
    merged_dets: dict = {}
    for path in [DET_T1, DET_T2]:
        if path.exists():
            with open(path) as f:
                merged_dets.update(json.load(f))
        else:
            print(f"      [WARN] Detection file not found: {path}")

    total_dets = sum(len(v) for v in merged_dets.values())
    print(f"      {total_dets} detections across {len(merged_dets)} images")
    all_labels = label_sparse_points(rec, merged_dets)
    print(f"      {len(all_labels)}/{len(rec.points3D)} points received a label")

    # ── Export T1 and T2 PLYs ────────────────────────────────────────────────
    print("\n[5/5] Exporting T1 and T2 labeled + RGB PLYs...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for tag, pt_ids, out_ply, out_sum in [
        ("t1", t1_ids, OUT_T1_PLY, OUT_T1_SUM),
        ("t2", t2_ids, OUT_T2_PLY, OUT_T2_SUM),
    ]:
        xyz_list, color_list, rgb_list, labels_list = [], [], [], []
        for pt_id in pt_ids:
            pt = rec.points3D[pt_id]
            label = all_labels.get(pt_id, "unlabeled")
            # Labeled PLY: class color for labeled, COLMAP RGB for unlabeled
            if label == "unlabeled":
                raw = pt.color
                color = (int(raw[0]), int(raw[1]), int(raw[2]))
            else:
                color = get_color(label)
            xyz_list.append(pt.xyz)
            color_list.append(color)
            labels_list.append(label)
            # Pure-RGB PLY: always COLMAP's original color
            raw = pt.color
            rgb_list.append((int(raw[0]), int(raw[1]), int(raw[2])))

        pts = np.array(xyz_list)

        # Labeled PLY (class colors for labeled, scene RGB for unlabeled)
        labeled_cloud = o3d.geometry.PointCloud()
        labeled_cloud.points = o3d.utility.Vector3dVector(pts)
        labeled_cloud.colors = o3d.utility.Vector3dVector(
            np.array(color_list, dtype=float) / 255.0
        )
        o3d.io.write_point_cloud(str(out_ply), labeled_cloud)

        # Pure scene-RGB PLY (for "Scene colors" view in dashboard)
        rgb_ply = out_ply.parent / out_ply.name.replace("_labeled.ply", "_rgb.ply")
        rgb_cloud = o3d.geometry.PointCloud()
        rgb_cloud.points = o3d.utility.Vector3dVector(pts)
        rgb_cloud.colors = o3d.utility.Vector3dVector(
            np.array(rgb_list, dtype=float) / 255.0
        )
        o3d.io.write_point_cloud(str(rgb_ply), rgb_cloud)

        class_counts: dict[str, int] = {}
        for lbl in labels_list:
            class_counts[lbl] = class_counts.get(lbl, 0) + 1

        out_sum.parent.mkdir(parents=True, exist_ok=True)
        with open(out_sum, "w") as f:
            json.dump(class_counts, f, indent=2)

        labeled = sum(v for k, v in class_counts.items() if k != "unlabeled")
        print(f"      [{tag.upper()}] {len(pts):,} pts → {out_ply.name} (labeled) + {rgb_ply.name} (RGB)")
        print(f"             class counts: {dict(sorted(class_counts.items(), key=lambda x: -x[1]))}")

    print("\n[DONE] Both clouds are in the same COLMAP coordinate frame.")
    print("       Run Stage 4 with --skip-alignment to compute voxel diff directly.")


if __name__ == "__main__":
    main()
