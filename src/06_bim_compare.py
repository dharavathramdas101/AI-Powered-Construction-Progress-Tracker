"""
Stage 6: Synthetic BIM vs Current Scan Progress Analysis.

Creates a synthetic 3-element building BIM (Foundation, Walls, Upper Structure),
registers the current COLMAP point cloud against it, and computes per-element
completion percentage.

In production this would load an architect's IFC file. Here we generate the BIM
geometry in code to demonstrate the comparison algorithm.

Usage:
  python src/06_bim_compare.py
  python src/06_bim_compare.py --scan outputs/pointclouds/t2_labeled.ply --output outputs/bim_progress.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


# ── Synthetic BIM geometry ────────────────────────────────────────────────────

def build_synthetic_bim() -> dict[str, o3d.geometry.PointCloud]:
    """
    Create a simple 3-storey building BIM as labelled point clouds.
    Dimensions are arbitrary — what matters is the relative element coverage.

    Returns dict: element_name → PointCloud
    """
    meshes: dict[str, list[o3d.geometry.TriangleMesh]] = {
        "Foundation": [],
        "Walls": [],
        "Upper_Structure": [],
    }

    # Foundation slab: 10×10m, 0.5m thick at z=0
    slab = o3d.geometry.TriangleMesh.create_box(10.0, 10.0, 0.5)
    meshes["Foundation"].append(slab)

    # Walls: 4 sides, 4m tall starting at z=0.5
    wall_thickness = 0.4
    wall_height = 4.0
    z0 = 0.5
    walls_def = [
        (10.0, wall_thickness, wall_height, [0.0, 0.0, z0]),          # front
        (10.0, wall_thickness, wall_height, [0.0, 10.0 - wall_thickness, z0]),  # back
        (wall_thickness, 10.0, wall_height, [0.0, 0.0, z0]),          # left
        (wall_thickness, 10.0, wall_height, [10.0 - wall_thickness, 0.0, z0]),  # right
    ]
    for (w, d, h, t) in walls_def:
        m = o3d.geometry.TriangleMesh.create_box(w, d, h)
        m.translate(t)
        meshes["Walls"].append(m)

    # Upper structure: roof slab + short parapet walls at z=4.5
    z1 = 0.5 + wall_height
    roof = o3d.geometry.TriangleMesh.create_box(10.0, 10.0, 0.4)
    roof.translate([0.0, 0.0, z1])
    meshes["Upper_Structure"].append(roof)
    parapet_h = 1.0
    for (w, d, t) in [
        (10.0, 0.3, [0.0, 0.0, z1 + 0.4]),
        (10.0, 0.3, [0.0, 9.7, z1 + 0.4]),
        (0.3, 10.0, [0.0, 0.0, z1 + 0.4]),
        (0.3, 10.0, [9.7, 0.0, z1 + 0.4]),
    ]:
        m = o3d.geometry.TriangleMesh.create_box(w, d, parapet_h)
        m.translate(t)
        meshes["Upper_Structure"].append(m)

    # Convert each element to a dense point cloud by sampling the mesh surface
    element_clouds: dict[str, o3d.geometry.PointCloud] = {}
    for name, mesh_list in meshes.items():
        combined = o3d.geometry.TriangleMesh()
        for m in mesh_list:
            combined += m
        combined.compute_vertex_normals()
        pcd = combined.sample_points_uniformly(number_of_points=8000)
        element_clouds[name] = pcd

    return element_clouds


def merge_clouds(clouds: dict[str, o3d.geometry.PointCloud]) -> o3d.geometry.PointCloud:
    merged = o3d.geometry.PointCloud()
    for pcd in clouds.values():
        merged += pcd
    return merged


# ── Alignment ────────────────────────────────────────────────────────────────

def normalize_scan_to_bim(
    scan: o3d.geometry.PointCloud,
    bim: o3d.geometry.PointCloud,
) -> o3d.geometry.PointCloud:
    """
    Rescale and re-centre the scan so it occupies the same bounding box as the BIM.
    Used when the scan and BIM are in different coordinate frames (e.g. arbitrary
    COLMAP frame vs BIM origin). Preserves the structural proportions of the scan
    so per-element coverage reflects which parts of the building volume are occupied.
    """
    bim_pts = np.asarray(bim.points)
    bim_min, bim_max = bim_pts.min(axis=0), bim_pts.max(axis=0)
    bim_center = (bim_min + bim_max) / 2
    bim_scale  = (bim_max - bim_min).max()

    scan_pts = np.asarray(scan.points)
    scan_min, scan_max = scan_pts.min(axis=0), scan_pts.max(axis=0)
    scan_center = (scan_min + scan_max) / 2
    scan_scale  = (scan_max - scan_min).max()

    # Map scan into BIM coordinate space
    normalized = (scan_pts - scan_center) / scan_scale * bim_scale + bim_center

    aligned = o3d.geometry.PointCloud()
    aligned.points = o3d.utility.Vector3dVector(normalized)
    if scan.has_colors():
        aligned.colors = scan.colors
    print(f"  Scan normalised to BIM bounding box  "
          f"[{bim_min[0]:.1f},{bim_max[0]:.1f}] × [{bim_min[1]:.1f},{bim_max[1]:.1f}] × [{bim_min[2]:.1f},{bim_max[2]:.1f}]")
    return aligned


# ── Coverage computation ──────────────────────────────────────────────────────

def element_coverage(
    element_cloud: o3d.geometry.PointCloud,
    scan: o3d.geometry.PointCloud,
    threshold: float = 0.5,
) -> float:
    """
    Fraction of BIM element points that have a scan point within `threshold` metres.
    """
    bim_pts = np.asarray(element_cloud.points)
    if len(bim_pts) == 0:
        return 0.0

    scan_tree = o3d.geometry.KDTreeFlann(scan)
    covered = 0
    for pt in bim_pts:
        k, _, dist2 = scan_tree.search_radius_vector_3d(pt, threshold)
        if k > 0:
            covered += 1
    return round(covered / len(bim_pts) * 100, 1)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare COLMAP scan against synthetic BIM.")
    parser.add_argument("--scan", default="outputs/pointclouds/t2_labeled.ply",
                        help="Current site scan PLY (default: t2_labeled.ply)")
    parser.add_argument("--output", default="outputs/bim_progress.json",
                        help="Output JSON path")
    parser.add_argument("--coverage-threshold", type=float, default=2.5,
                        help="Distance threshold in metres for 'covered' after BIM-space normalisation (default: 2.5)")
    parser.add_argument("--skip-alignment", action="store_true",
                        help="Skip ICP alignment (use if clouds already co-registered)")
    args = parser.parse_args()

    scan_path = Path(args.scan)
    if not scan_path.exists():
        print(f"[ERROR] Scan not found: {scan_path}")
        print("        Run Stage 3 first to generate point clouds.")
        raise SystemExit(1)

    print("[1/4] Building synthetic BIM (Foundation + Walls + Upper Structure)...")
    element_clouds = build_synthetic_bim()
    bim_full = merge_clouds(element_clouds)
    total_bim_pts = sum(len(np.asarray(c.points)) for c in element_clouds.values())
    for name, pcd in element_clouds.items():
        print(f"      {name}: {len(np.asarray(pcd.points)):,} BIM points")

    print(f"\n[2/4] Loading scan: {scan_path}")
    scan = o3d.io.read_point_cloud(str(scan_path))
    print(f"      {len(scan.points):,} scan points")

    print("\n[3/4] Normalising scan into BIM coordinate space...")
    if args.skip_alignment:
        # already in BIM frame (e.g. user ran ICP manually)
        aligned_scan = scan
        print("  --skip-alignment: using scan as-is")
    else:
        aligned_scan = normalize_scan_to_bim(scan, bim_full)

    print(f"\n[4/4] Computing per-element coverage (threshold={args.coverage_threshold}m)...")
    results: dict[str, float] = {}
    for name, elem_cloud in element_clouds.items():
        pct = element_coverage(elem_cloud, aligned_scan, args.coverage_threshold)
        results[name] = pct
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"      {name:<20} {bar} {pct:.1f}%")

    overall = round(sum(results.values()) / len(results), 1)
    results["Overall"] = overall
    print(f"      {'Overall':<20} {'█' * int(overall/5)}{'░' * (20-int(overall/5))} {overall:.1f}%")

    output = {
        "scan": str(scan_path),
        "bim_type": "synthetic_3element",
        "coverage_threshold_m": args.coverage_threshold,
        "elements": results,
        "note": (
            "BIM is a synthetic 3-element building model (Foundation/Walls/Upper Structure). "
            "In production this would load the architect's IFC file and compare per IfcElement."
        ),
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    # Export normalized scan for dashboard BIM overlay
    bim_scan_ply = Path(args.output).parent / "bim_aligned_scan.ply"
    o3d.io.write_point_cloud(str(bim_scan_ply), aligned_scan)
    print(f"       Aligned scan PLY: {bim_scan_ply}")

    # Export colored BIM as PLY for dashboard 3D viewer
    bim_ply = Path(args.output).parent / "bim_model.ply"
    colors = {
        "Foundation":      [0.6, 0.4, 0.2],
        "Walls":           [0.8, 0.8, 0.8],
        "Upper_Structure": [0.4, 0.6, 0.9],
    }
    colored_bim = o3d.geometry.PointCloud()
    for name, pcd in element_clouds.items():
        pts = np.asarray(pcd.points)
        cols = np.tile(colors[name], (len(pts), 1))
        elem_colored = o3d.geometry.PointCloud()
        elem_colored.points = o3d.utility.Vector3dVector(pts)
        elem_colored.colors = o3d.utility.Vector3dVector(cols)
        colored_bim += elem_colored
    o3d.io.write_point_cloud(str(bim_ply), colored_bim)

    print(f"\n[DONE] BIM progress saved: {args.output}")
    print(f"       BIM model PLY: {bim_ply}")
    print(f"       Overall completion: {overall:.1f}%")


if __name__ == "__main__":
    main()
