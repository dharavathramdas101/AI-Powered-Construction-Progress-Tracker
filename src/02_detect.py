"""
Stage 2: YOLOv8 object detection on all images in a capture folder.

Outputs one JSON file mapping image filename → list of detections (bbox, class, confidence).
Kept decoupled from reconstruction so weights can be swapped without re-running COLMAP.

Model options:
  yolov8s.pt                     COCO pretrained (default) — 80 classes
  construction-safety-yolov8s.pt  Roboflow "Construction Site Safety" pretrained weights
                                  classes: hardhat, vest, machinery, vehicle, worker, etc.

Usage:
  python src/02_detect.py --images data/raw_images_t1 --output outputs/detections_t1.json
  python src/02_detect.py --images data/raw_images_t1 --output outputs/detections_t1.json \
      --weights path/to/construction-safety-yolov8s.pt --conf 0.3
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PREVIEW_COUNT = 5  # save annotated previews for the first N images with detections

# Distinct BGR colors for instance mask fills
MASK_COLORS = [
    (255, 100, 100), (100, 255, 100), (100, 100, 255),
    (255, 200, 50),  (50, 200, 255),  (200, 50, 255),
    (255, 80, 200),  (80, 255, 200),  (200, 255, 80),
]

CONSTRUCTION_CLASSES = [
    "hardhat", "safety helmet", "safety vest", "worker", "person",
    "scaffolding", "crane", "excavator", "bulldozer", "truck",
    "concrete mixer", "machinery", "vehicle", "ladder", "rebar",
]


def run_detection(
    image_dir: Path,
    output_json: Path,
    weights: str,
    conf_threshold: float,
    preview_dir: Path,
    seg_preview_weights: str = "",
) -> None:
    from ultralytics import YOLO

    model = YOLO(weights)
    is_world = "world" in weights.lower()
    is_seg = "seg" in weights.lower()
    if is_world:
        model.set_classes(CONSTRUCTION_CLASSES)
        print(f"[OK] YOLOv8-World model loaded: {weights}")
        print(f"     Custom classes: {CONSTRUCTION_CLASSES}")
    else:
        print(f"[OK] {'Segmentation' if is_seg else 'Detection'} model loaded: {weights}")
        print(f"     Classes: {list(model.names.values())[:10]}{'...' if len(model.names) > 10 else ''}")

    # Optional secondary seg model — used ONLY for drawing mask previews
    seg_model = None
    if seg_preview_weights and seg_preview_weights != weights:
        seg_model = YOLO(seg_preview_weights)
        print(f"[OK] Secondary seg model for mask previews: {seg_preview_weights}")

    images = sorted(
        f for f in image_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        print(f"[ERROR] No images found in {image_dir}")
        sys.exit(1)

    print(f"[OK] Processing {len(images)} images (conf >= {conf_threshold})")

    detections: dict[str, list] = {}
    preview_saved = 0

    for i, img_path in enumerate(images):
        try:
            results = model(str(img_path), conf=conf_threshold, verbose=False)
            if not results:
                print(f"  [skip] No result for {img_path.name}")
                detections[img_path.name] = []
                continue
            result = results[0]
        except Exception as e:
            print(f"  [skip] Failed to process {img_path.name}: {e}")
            detections[img_path.name] = []
            continue

        boxes = result.boxes
        masks_xy = result.masks.xy if result.masks is not None else None
        dets = []
        for j, box in enumerate(boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf = float(box.conf[0])
            det: dict = {
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "class": cls_name,
                "confidence": round(conf, 4),
            }
            if masks_xy is not None and j < len(masks_xy):
                det["mask"] = [[round(float(x), 1), round(float(y), 1)]
                               for x, y in masks_xy[j]]
            dets.append(det)

        detections[img_path.name] = dets

        # Save annotated previews for the first N images that have detections
        if dets and preview_saved < PREVIEW_COUNT:
            preview_path = preview_dir / f"det_preview_{img_path.stem}.jpg"
            img_bgr = cv2.imread(str(img_path))

            # Determine mask source: secondary seg model > primary seg > none
            active_masks_xy = masks_xy
            if seg_model is not None:
                try:
                    seg_res = seg_model(str(img_path), conf=conf_threshold, verbose=False)
                    if seg_res and seg_res[0].masks is not None:
                        active_masks_xy = seg_res[0].masks.xy
                except Exception:
                    pass

            if active_masks_xy is not None and len(active_masks_xy) > 0:
                overlay = img_bgr.copy()
                for j, mask_pts in enumerate(active_masks_xy):
                    pts = np.array(mask_pts, dtype=np.int32)
                    color = MASK_COLORS[j % len(MASK_COLORS)]
                    cv2.fillPoly(overlay, [pts], color)
                blended = cv2.addWeighted(overlay, 0.40, img_bgr, 0.60, 0)
                annotated = result.plot(img=blended)
            else:
                annotated = result.plot()
            cv2.imwrite(str(preview_path), annotated)
            preview_saved += 1
            print(f"  [preview] saved {preview_path.name}")

        if (i + 1) % 10 == 0 or (i + 1) == len(images):
            total_dets = sum(len(v) for v in detections.values())
            print(f"  [{i+1}/{len(images)}] {total_dets} detections so far")

    # Summary stats
    total = sum(len(v) for v in detections.values())
    images_with_dets = sum(1 for v in detections.values() if v)
    class_counts: dict[str, int] = {}
    for dets in detections.values():
        for d in dets:
            class_counts[d["class"]] = class_counts.get(d["class"], 0) + 1

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(detections, f, indent=2)

    print(f"\n[DONE] Detection complete")
    print(f"  Output      : {output_json}")
    print(f"  Total dets  : {total} across {images_with_dets}/{len(images)} images")
    print(f"  Class counts: {dict(sorted(class_counts.items(), key=lambda x: -x[1]))}")
    print(f"  Previews    : {preview_dir}/det_preview_*.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 detection on a folder of images and save results to JSON."
    )
    parser.add_argument(
        "--images", required=True, type=Path,
        help="Folder of input images"
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Output JSON file path (e.g. outputs/detections_t1.json)"
    )
    parser.add_argument(
        "--weights", default="yolov8s-seg.pt",
        help="YOLOv8 weights file or model name (default: yolov8s-seg.pt)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.3,
        help="Confidence threshold (default: 0.3)"
    )
    parser.add_argument(
        "--preview-dir", type=Path, default=Path("outputs/visualizations"),
        help="Directory to save annotated preview images"
    )
    parser.add_argument(
        "--seg-preview-weights", default="yolov8s-seg.pt",
        help="Secondary YOLOv8-seg model used ONLY for drawing mask fills on preview images "
             "(default: yolov8s-seg.pt). Set to '' to disable."
    )
    args = parser.parse_args()

    if not args.images.exists():
        print(f"[ERROR] Image directory not found: {args.images}")
        sys.exit(1)

    args.preview_dir.mkdir(parents=True, exist_ok=True)
    run_detection(args.images, args.output, args.weights, args.conf,
                  args.preview_dir, args.seg_preview_weights)


if __name__ == "__main__":
    main()
