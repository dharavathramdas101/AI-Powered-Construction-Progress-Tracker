import pycolmap, open3d as o3d, numpy as np, pathlib

def best_submodel(sparse_dir: pathlib.Path):
    """Return the sub-model directory (sparse/0, sparse/1, ...) with the most 3D points."""
    best_dir, best_count = None, -1
    for sub in sorted(sparse_dir.iterdir()):
        if not sub.is_dir():
            continue
        try:
            rec = pycolmap.Reconstruction(str(sub))
            n = len(rec.points3D)
            print(f"  {sub.name}: {len(rec.images)} images, {n} points")
            if n > best_count:
                best_dir, best_count = sub, n
        except Exception as e:
            print(f"  {sub.name}: failed ({e})")
    return best_dir

for tag in ['t1', 't2']:
    sparse_dir = pathlib.Path(f'data/colmap_{tag}/sparse')
    print(f"\n[{tag.upper()}] Scanning sub-models in {sparse_dir}:")
    model_dir = best_submodel(sparse_dir)
    if model_dir is None:
        print(f"  ERROR: no valid sub-model found")
        continue

    rec = pycolmap.Reconstruction(str(model_dir))
    pts = np.array([p.xyz for p in rec.points3D.values()])
    cols = np.array([p.color for p in rec.points3D.values()], dtype=float) / 255.0
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pts)
    cloud.colors = o3d.utility.Vector3dVector(cols)
    out = f'data/colmap_{tag}/sparse_points.ply'
    o3d.io.write_point_cloud(out, cloud)
    print(f"  => exported {len(pts)} points to {out}  (from {model_dir.name})")
