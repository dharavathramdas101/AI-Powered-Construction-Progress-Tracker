"""
Stage 4: Align T1 and T2 point clouds, then compute progress metrics.

Why ICP instead of assuming a shared coordinate frame:
  Each COLMAP reconstruction runs independently — the resulting coordinate
  system (origin, scale, orientation) is arbitrary and different between runs.
  Even if you stood in exactly the same spot, COLMAP will produce a different
  coordinate frame. ICP (Iterative Closest Point) finds the rigid transform
  that best aligns T2 onto T1's frame.

  Two-stage approach:
  1. Global registration (RANSAC + FPFH features): finds a coarse alignment
     without needing a good initial guess — handles large pose differences.
  2. Point-to-plane ICP refinement: refines the alignment to millimeter
     precision using surface normals.

Why voxel occupancy instead of mesh volume:
  Dense MVS point clouds are noisy — meshing them produces artifacts and
  requires threshold tuning. Voxel occupancy is simpler, interpretable,
  and directly comparable between captures: a voxel is either "occupied"
  (has points) or not. Volume proxy = occupied voxels × voxel_size³.

  NOTE: This is a relative proxy, not absolute completion percentage.
  A production system anchors this against BIM-derived target volumes to
  compute "% complete" per element. That requires a BIM model in IFC/RVT
  format — handled by Stage 6 (06_bim_compare.py) in this pipeline.

Usage:
  python src/04_compare_progress.py \\
    --t1-ply outputs/pointclouds/t1_labeled.ply \\
    --t2-ply outputs/pointclouds/t2_labeled.ply \\
    --t1-summary outputs/t1_class_summary.json \\
    --t2-summary outputs/t2_class_summary.json \\
    --output outputs/progress_report.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_cloud(ply_path: Path):
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(ply_path))
    if len(cloud.points) == 0:
        print(f"[ERROR] Empty point cloud: {ply_path}")
        sys.exit(1)
    print(f"  Loaded {len(cloud.points):,} points from {ply_path.name}")
    return cloud


def downsample(cloud, voxel_size: float):
    import open3d as o3d
    ds = cloud.voxel_down_sample(voxel_size)
    print(f"  Downsampled → {len(ds.points):,} points (voxel_size={voxel_size}m)")
    return ds


def compute_fpfh(cloud, voxel_size: float):
    """Compute Fast Point Feature Histograms for global registration."""
    import open3d as o3d
    radius_normal = voxel_size * 2
    radius_feature = voxel_size * 5

    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
    )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        cloud,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100),
    )
    return fpfh


def global_registration(source, target, source_fpfh, target_fpfh, voxel_size: float):
    """RANSAC-based global registration using FPFH descriptors."""
    import open3d as o3d
    distance_threshold = voxel_size * 1.5
    print(f"  RANSAC global registration (distance threshold={distance_threshold:.3f}m)...")

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source, target, source_fpfh, target_fpfh,
        mutual_filter=True,
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4_000_000, 500),
    )
    print(f"  RANSAC fitness={result.fitness:.4f}, inlier_rmse={result.inlier_rmse:.4f}")
    return result


def icp_refine(source, target, init_transform, voxel_size: float):
    """Point-to-plane ICP refinement starting from the RANSAC coarse alignment."""
    import open3d as o3d
    distance_threshold = voxel_size * 0.4

    # Point-to-plane ICP requires normals on the target cloud
    target.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )

    print(f"  ICP refinement (distance threshold={distance_threshold:.3f}m)...")
    result = o3d.pipelines.registration.registration_icp(
        source, target,
        max_correspondence_distance=distance_threshold,
        init=init_transform,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200),
    )
    print(f"  ICP fitness={result.fitness:.4f}, inlier_rmse={result.inlier_rmse:.4f}")

    if result.fitness < 0.3:
        print("[WARN] Low ICP fitness score. Possible causes:")
        print("       - T1 and T2 scenes have little spatial overlap")
        print("       - Try a larger --voxel-size value (e.g. 0.1)")
        print("       - Ensure both captures cover the same area from similar viewpoints")

    return result


def voxel_coords(cloud, voxel_size: float) -> set[tuple[int, int, int]]:
    """Convert point cloud to set of occupied voxel grid coordinates."""
    pts = np.asarray(cloud.points)
    # Snap each point to its voxel index
    idxs = np.floor(pts / voxel_size).astype(int)
    return set(map(tuple, idxs))


def compare_progress(
    t1_ply: Path, t2_ply: Path,
    t1_summary: Path, t2_summary: Path,
    output_json: Path,
    voxel_size_align: float,
    voxel_size_compare: float,
    skip_alignment: bool = False,
) -> None:
    import open3d as o3d

    print("\n[1/5] Loading point clouds...")
    t1 = load_cloud(t1_ply)
    t2 = load_cloud(t2_ply)

    if skip_alignment:
        print("\n[2-4/5] Skipping alignment — clouds share a unified COLMAP coordinate frame.")
        align_fitness = 1.0
        align_rmse = 0.0
        align_note = "Pre-aligned (shared COLMAP coordinate frame from unified reconstruction)"
    else:
        print("\n[2/5] Downsampling for registration...")
        t1_ds = downsample(t1, voxel_size_align)
        t2_ds = downsample(t2, voxel_size_align)

        print("\n[3/5] Computing FPFH features for global registration...")
        t1_fpfh = compute_fpfh(t1_ds, voxel_size_align)
        t2_fpfh = compute_fpfh(t2_ds, voxel_size_align)

        print("\n[4/5] Aligning T2 onto T1 coordinate frame...")
        ransac_result = global_registration(t2_ds, t1_ds, t2_fpfh, t1_fpfh, voxel_size_align)
        icp_result = icp_refine(t2_ds, t1_ds, ransac_result.transformation, voxel_size_align)

        # Apply final transform to the FULL (not downsampled) T2 cloud
        t2.transform(icp_result.transformation)
        align_fitness = round(icp_result.fitness, 4)
        align_rmse = round(float(icp_result.inlier_rmse), 6)
        align_note = "ICP alignment (FPFH RANSAC + point-to-plane ICP)"

    print("\n[5/5] Computing voxel occupancy delta...")
    t1_voxels = voxel_coords(t1, voxel_size_compare)
    t2_voxels = voxel_coords(t2, voxel_size_compare)

    added = t2_voxels - t1_voxels       # new construction
    removed = t1_voxels - t2_voxels     # demolition / obstruction removed
    common = t1_voxels & t2_voxels

    voxel_vol = voxel_size_compare ** 3  # m³ per voxel
    net_change = (len(added) - len(removed)) * voxel_vol
    pct_growth = 100.0 * (len(added) - len(removed)) / max(len(t1_voxels), 1)

    print(f"  T1 voxels : {len(t1_voxels):,}")
    print(f"  T2 voxels : {len(t2_voxels):,}")
    print(f"  Added     : {len(added):,}  (+{len(added)*voxel_vol:.3f} m³)")
    print(f"  Removed   : {len(removed):,}  (-{len(removed)*voxel_vol:.3f} m³)")
    print(f"  Net change: {net_change:+.3f} m³  ({pct_growth:+.1f}%)")

    # Per-class point count deltas
    class_deltas: dict[str, int] = {}
    if t1_summary.exists() and t2_summary.exists():
        with open(t1_summary) as f:
            t1_counts = json.load(f)
        with open(t2_summary) as f:
            t2_counts = json.load(f)
        all_classes = set(t1_counts) | set(t2_counts)
        for cls in sorted(all_classes):
            delta = t2_counts.get(cls, 0) - t1_counts.get(cls, 0)
            class_deltas[cls] = delta
        print(f"  Class deltas: {class_deltas}")
    else:
        print("  [WARN] Class summary JSONs not found — skipping per-class deltas")

    report = {
        "alignment_fitness": align_fitness,
        "alignment_rmse": align_rmse,
        "alignment_note": align_note,
        "t1_voxel_count": len(t1_voxels),
        "t2_voxel_count": len(t2_voxels),
        "added_voxels": len(added),
        "removed_voxels": len(removed),
        "common_voxels": len(common),
        "voxel_size_m": voxel_size_compare,
        "added_volume_m3": round(len(added) * voxel_vol, 4),
        "removed_volume_m3": round(len(removed) * voxel_vol, 4),
        "net_volume_change_m3": round(net_change, 4),
        "percent_volume_growth": round(pct_growth, 2),
        "class_deltas": class_deltas,
        "note": (
            "Volume growth is a relative proxy between T1 and T2, not an absolute "
            "completion percentage. A production system anchors this against "
            "BIM/drawing-derived target volumes per element to compute true "
            "percent complete. See Stage 6 (BIM element coverage) for that analysis."
        ),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[DONE] Progress report saved: {output_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align T1 and T2 point clouds and compute construction progress metrics."
    )
    parser.add_argument("--t1-ply", required=True, type=Path)
    parser.add_argument("--t2-ply", required=True, type=Path)
    parser.add_argument("--t1-summary", required=True, type=Path)
    parser.add_argument("--t2-summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="Output progress report JSON")
    parser.add_argument("--voxel-align", type=float, default=0.05,
                        help="Voxel size (m) for downsampling before registration (default: 0.05)")
    parser.add_argument("--voxel-compare", type=float, default=0.10,
                        help="Voxel size (m) for occupancy comparison (default: 0.10)")
    parser.add_argument("--skip-alignment", action="store_true",
                        help="Skip RANSAC+ICP — use when T1/T2 already share a coordinate frame")
    args = parser.parse_args()

    for p in [args.t1_ply, args.t2_ply]:
        if not p.exists():
            print(f"[ERROR] Not found: {p}")
            sys.exit(1)

    compare_progress(
        args.t1_ply, args.t2_ply,
        args.t1_summary, args.t2_summary,
        args.output,
        voxel_size_align=args.voxel_align,
        voxel_size_compare=args.voxel_compare,
        skip_alignment=args.skip_alignment,
    )


if __name__ == "__main__":
    main()
