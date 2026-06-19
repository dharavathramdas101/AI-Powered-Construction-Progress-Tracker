"""
Stage 1: COLMAP Structure-from-Motion + Multi-View Stereo reconstruction.

Pipeline:
  feature_extractor  → detect SIFT keypoints per image
  exhaustive_matcher → match keypoints across all image pairs
  mapper             → incremental SfM → sparse point cloud + camera poses
  image_undistorter  → prepare undistorted images for dense stereo
  patch_match_stereo → per-pair depth estimation (GPU) or CPU fallback
  stereo_fusion      → fuse depth maps into dense fused.ply

Run once for ETH3D validation, then once each for T1 and T2 captures.

Usage:
  python src/01_reconstruct.py --images data/raw_images_t1 --workspace data/colmap_t1
  python src/01_reconstruct.py --images data/eth3d --workspace data/colmap_eth3d --no-gpu
"""

import argparse
import subprocess
import sys
from pathlib import Path


MIN_IMAGES = 10

# Classes that can be used for construction site data
COLMAP_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def count_images(image_dir: Path) -> int:
    return sum(
        1 for f in image_dir.iterdir()
        if f.suffix.lower() in COLMAP_IMAGE_EXTENSIONS
    )


def run_cmd(cmd: list[str], step: str) -> None:
    """Run a COLMAP command, streaming stdout/stderr. Raise on failure."""
    print(f"\n{'='*60}")
    print(f"[COLMAP] {step}")
    print(f"  cmd: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[ERROR] {step} failed (exit {result.returncode})")
        sys.exit(1)


def reconstruct(image_dir: Path, workspace: Path, use_gpu: bool, sparse_only: bool = False) -> None:
    gpu_index = "0" if use_gpu else "-1"

    # Validate input
    n_images = count_images(image_dir)
    if n_images < MIN_IMAGES:
        print(f"[ERROR] Only {n_images} images found in {image_dir}. Need >= {MIN_IMAGES}.")
        print("        Add more overlapping photos and retry.")
        sys.exit(1)
    print(f"[OK] Found {n_images} images in {image_dir}")

    # Create workspace subdirs COLMAP expects
    sparse_dir = workspace / "sparse"
    dense_dir = workspace / "dense"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)

    database = workspace / "database.db"

    # --- Step 1: Feature extraction ---
    # SIFT keypoints detected in each image; stored in database.db
    # COLMAP 3.10+ renamed SiftExtraction.use_gpu → FeatureExtraction.use_gpu
    run_cmd([
        "colmap", "feature_extractor",
        "--database_path", str(database),
        "--image_path", str(image_dir),
        "--ImageReader.single_camera", "1",
        "--FeatureExtraction.use_gpu", "1" if use_gpu else "0",
        "--FeatureExtraction.gpu_index", gpu_index,
    ], "Feature extraction")

    # --- Step 2: Exhaustive matching ---
    # Every image pair matched; fine for <200 images, use vocab_tree_matcher for larger sets
    # COLMAP 3.10+ renamed SiftMatching.use_gpu → FeatureMatching.use_gpu
    run_cmd([
        "colmap", "exhaustive_matcher",
        "--database_path", str(database),
        "--FeatureMatching.use_gpu", "1" if use_gpu else "0",
        "--FeatureMatching.gpu_index", gpu_index,
    ], "Exhaustive feature matching")

    # --- Step 3: Sparse reconstruction (SfM) ---
    # Incremental SfM: registers images one-by-one, triangulates 3D points,
    # and refines camera poses via bundle adjustment. Output: sparse/0/ folder
    # with cameras.bin, images.bin, points3D.bin.
    run_cmd([
        "colmap", "mapper",
        "--database_path", str(database),
        "--image_path", str(image_dir),
        "--output_path", str(sparse_dir),
    ], "Sparse reconstruction (SfM mapper)")

    if sparse_only:
        print("\n[sparse-only] Skipping dense MVS (undistortion, PatchMatch, fusion).")
        sparse_model_dir = sparse_dir / "0"
        if sparse_model_dir.exists():
            try:
                import pycolmap
                rec = pycolmap.Reconstruction(str(sparse_model_dir))
                print(f"\n[DONE] Sparse reconstruction complete!")
                print(f"  Registered images : {len(rec.images)}")
                print(f"  Sparse 3D points  : {len(rec.points3D)}")
                print(f"  Sparse model      : {sparse_model_dir}")
            except ImportError:
                print(f"[DONE] Sparse model at: {sparse_model_dir}")
        return

    # Validate sparse output — pycolmap reads the binary model
    sparse_model_dir = sparse_dir / "0"
    if not sparse_model_dir.exists():
        print("[ERROR] Sparse model not created. COLMAP failed to register any images.")
        print("        Check image overlap — consecutive shots need ~60-80% overlap.")
        sys.exit(1)

    try:
        import pycolmap
        rec = pycolmap.Reconstruction(str(sparse_model_dir))
        n_registered = len(rec.images)
        n_points = len(rec.points3D)
        print(f"\n[OK] Sparse model: {n_registered} registered images, {n_points} 3D points")
        if n_registered < 5:
            print("[WARN] Very few images registered. Reconstruction may be poor quality.")
            print("       Ensure images have sufficient overlap and texture.")
    except ImportError:
        print("[WARN] pycolmap not installed — skipping registration count check.")
        print(f"       Sparse model at: {sparse_model_dir}")

    # --- Step 4: Image undistortion ---
    # Undistort images using estimated camera intrinsics; required for PatchMatch
    run_cmd([
        "colmap", "image_undistorter",
        "--image_path", str(image_dir),
        "--input_path", str(sparse_model_dir),
        "--output_path", str(dense_dir),
        "--output_type", "COLMAP",
    ], "Image undistortion")

    # --- Step 5: Dense depth estimation (PatchMatch Stereo) ---
    # For each image pair, estimates a depth map via plane-sweep stereo.
    # GPU is strongly recommended; CPU is 10-100x slower.
    # max_image_size caps the resolution used for stereo (not the output cloud).
    # 1000 gives a good speed/quality balance for validation; use 2000+ for production.
    if not use_gpu:
        print("\n[WARN] Running PatchMatch Stereo on CPU — this will be slow.")
        print("       Consider using --gpu flag if a CUDA GPU is available.")

    run_cmd([
        "colmap", "patch_match_stereo",
        "--workspace_path", str(dense_dir),
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.gpu_index", gpu_index,
        "--PatchMatchStereo.max_image_size", "1000",
        "--PatchMatchStereo.geom_consistency", "true",
    ], "Dense depth estimation (PatchMatch Stereo)")

    # --- Step 6: Stereo fusion ---
    # Fuses all depth maps into a single dense point cloud: dense/fused.ply
    fused_ply = dense_dir / "fused.ply"
    run_cmd([
        "colmap", "stereo_fusion",
        "--workspace_path", str(dense_dir),
        "--workspace_format", "COLMAP",
        "--input_type", "geometric",
        "--output_path", str(fused_ply),
    ], "Stereo fusion → fused.ply")

    # Validate output
    if not fused_ply.exists() or fused_ply.stat().st_size == 0:
        print(f"[ERROR] Expected dense point cloud not found: {fused_ply}")
        sys.exit(1)

    size_mb = fused_ply.stat().st_size / 1e6
    print(f"\n{'='*60}")
    print(f"[DONE] Reconstruction complete!")
    print(f"  Sparse model : {sparse_model_dir}")
    print(f"  Dense cloud  : {fused_ply}  ({size_mb:.1f} MB)")
    print(f"{'='*60}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run COLMAP SfM + MVS reconstruction on a folder of images."
    )
    parser.add_argument(
        "--images", required=True, type=Path,
        help="Path to folder of input images (JPG/PNG)"
    )
    parser.add_argument(
        "--workspace", required=True, type=Path,
        help="Path to COLMAP workspace folder (will be created)"
    )
    parser.add_argument(
        "--no-gpu", action="store_true",
        help="Disable GPU (CPU fallback — much slower for PatchMatch Stereo)"
    )
    parser.add_argument(
        "--sparse-only", action="store_true",
        help="Run only SfM (feature extraction + matching + mapper). Skip dense MVS. "
             "Use for validation — completes in ~5 min instead of hours."
    )
    args = parser.parse_args()

    if not args.images.exists():
        print(f"[ERROR] Image directory not found: {args.images}")
        sys.exit(1)

    args.workspace.mkdir(parents=True, exist_ok=True)
    reconstruct(args.images, args.workspace, use_gpu=not args.no_gpu, sparse_only=args.sparse_only)


if __name__ == "__main__":
    main()
