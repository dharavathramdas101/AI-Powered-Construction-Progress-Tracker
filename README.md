# AI-Powered Construction Progress Tracker

An end-to-end computer vision pipeline that converts multi-view site photographs taken at two points in time into a quantitative progress report — with YOLOv8 object detection, COLMAP 3D reconstruction, BIM element coverage analysis, and an interactive Streamlit dashboard.

---

## What Is This Project?

Construction projects lose billions annually to schedule overruns that go undetected until it's too late. Traditional progress tracking relies on manual site visits and subjective reports. This project demonstrates an AI-based alternative:

**Input:** Two sets of overlapping photos of the same construction site (Day 1 vs Day 30).

**Output:** A live dashboard showing:
- Volume of structure built (voxel-based delta between 3D scans)
- What was detected on site — workers, excavators, trucks, safety equipment
- How far along each structural element is (Foundation / Walls / Upper Structure)
- Which elements are behind schedule and by how much
- An interactive 3D point cloud viewer of the reconstructed scene

No LiDAR scanner. No survey crew. Just photos and open-source AI.

---

## Why This Project?

Modern construction monitoring platforms combine photogrammetry (SfM), object detection, and BIM (Building Information Modeling) to automate what used to take days of manual survey work. This project implements each of those layers from scratch using open-source tools:

| What industry platforms do | How this project does it |
|---------------------------|--------------------------|
| Reality capture (drone/phone photos → 3D model) | COLMAP Structure-from-Motion + Multi-View Stereo |
| AI perception (detect elements, workers, equipment) | YOLOv8-World open-vocabulary detection + instance segmentation |
| 3D labeling (tag geometry with element classes) | 2D→3D back-projection using COLMAP camera poses |
| BIM comparison (scan vs design model) | KDTree radius search: scan coverage per BIM element zone |
| Progress dashboard | Streamlit + Plotly interactive 3D viewer |

The pipeline runs entirely on a laptop — no cloud, no paid APIs beyond an optional Roboflow model download.

---

## Dashboard Screenshots

### Summary Metrics

Top-line KPIs: scan counts, volume delta, BIM overall coverage, detected objects.

![Summary Metrics](docs/screenshots/01_summary_metrics.png)

---

### Day 1 — Excavation Phase Detections

YOLOv8-World detection + YOLOv8-seg instance segmentation masks. Detects excavators, trucks, ladders, workers, safety helmets.

![Day 1 Detections](docs/screenshots/02_day1_detections.png)

---

### Day 30 — Structural Phase Detections

Same pipeline on later-stage images: scaffolding crews, structural workers, trucks on site.

![Day 30 Detections](docs/screenshots/03_day30_detections.png)

---

### Object Detection Bar Chart: Day 1 vs Day 30

Grouped bar chart comparing detection counts per class across both time points. Excavators appear only in Day 1; person count jumps from 5 → 18 by Day 30 as structural work begins.

![Object Bar Chart](docs/screenshots/04_object_bar_chart.png)

---

### BIM Progress Analysis

Donut gauge shows overall BIM element coverage (35.7%). Progress bars break down by element: Foundation 47.1%, Walls 23.0%, Upper Structure 37.1%.

![BIM Donut Progress](docs/screenshots/05_bim_donut_progress.png)

---

### BIM 3D Viewer

Interactive Plotly Scatter3d viewer showing the synthetic BIM model (Foundation = brown, Walls = gray, Upper Structure = blue). Toggle between BIM only / Scan only / BIM + Scan overlay.

![BIM 3D Viewer](docs/screenshots/06_bim_3d_viewer.png)

---

### Site Grid Progress Map

4×4 heatmap mapping BIM element coverage to vertical height zones across the site footprint. Foundation zone (bottom rows): ~47%. Walls zone (middle): ~23%. Upper Structure (top): ~37%. Red = behind, yellow = partial, green = on track.

![Site Grid Heatmap](docs/screenshots/07_site_grid_heatmap.png)

---

### Schedule vs Actual — Deviation Alerts

Compares current BIM coverage against Day-30 planned targets. Foundation and Walls are behind plan (⚠️); Upper Structure exceeds the early-stage target (✅).

![Deviation Alerts](docs/screenshots/08_deviation_alerts.png)

---

### Interactive 3D Point Cloud Viewer

Plotly Scatter3d rendering of the COLMAP sparse reconstruction. Color by class label (each construction element class = distinct color) or raw scene RGB. Toggle T1 only / T2 only / T1+T2 overlay.

![3D Point Cloud](docs/screenshots/09_pointcloud_3d.png)

---

## Architecture

```
Multi-view photos (T1, Day 1) ─┐
                                ├─► Stage 1: COLMAP SfM + MVS
Multi-view photos (T2, Day 30) ─┘   └─► Sparse + Dense point clouds
                                          Camera poses (R, t, K) per image
                                │
                                ▼
                    Stage 2: YOLOv8-World Detection
                    Open-vocabulary detection on source images
                    Classes: excavator, person, truck, safety_helmet, ladder...
                    YOLOv8-seg adds colored instance masks to previews
                    Output: detections_day01.json, detections_day30.json
                                │
                                ▼
                    Stage 3: 2D → 3D Back-Projection
                    For each 3D point, project into all cameras via pinhole model:
                      P_cam = R @ P_world + t
                      u = fx*(Px/Pz)+cx,  v = fy*(Py/Pz)+cy
                    If (u,v) falls inside a detection box → point gets that class vote
                    Multi-view majority vote assigns final class label
                    Dense cloud inherits labels via KD-tree nearest neighbor
                    Output: t1_labeled.ply, t2_labeled.ply
                                │
                                ▼
                    Stage 4: T1/T2 Progress Comparison
                    T1 and T2 share one COLMAP coordinate frame (unified reconstruction)
                    Voxelize both clouds at 10cm → compute set difference:
                      Added voxels  = T2 \ T1  (new construction)
                      Removed voxels = T1 \ T2  (cleared material)
                    Output: progress_report.json (volume delta, class deltas)
                                │
                                ▼
                    Stage 5: BIM Element Coverage
                    Synthetic BIM model: 3 zones (Foundation/Walls/Upper Structure)
                    normalize_scan_to_bim(): rescale ETH3D scan into BIM bounding box
                    KDTree radius search (2.5m) — % of BIM points with nearby scan point
                    Output: bim_progress.json (per-element coverage %)
                                │
                                ▼
                    Stage 6: Streamlit Dashboard
                    Summary metrics · Detection gallery (Day 1 / Day 30)
                    Grouped bar chart · BIM donut gauge + progress bars
                    Site Grid heatmap · Deviation Alerts
                    Interactive 3D point cloud viewer (Plotly Scatter3d)
```

---

## Stack

| Tool | Role |
|------|------|
| **COLMAP** | Structure-from-Motion + Multi-View Stereo reconstruction |
| **pycolmap** | Read COLMAP sparse model — camera poses, intrinsics, point tracks |
| **Ultralytics YOLOv8** | Object detection (YOLOv8-World) + instance segmentation (YOLOv8-seg) |
| **Open3D** | Point cloud I/O, KDTree, voxelization, ICP |
| **SciPy** | KDTree for BIM coverage radius search |
| **Plotly** | Interactive Scatter3d viewer, donut chart, heatmap, bar chart |
| **Streamlit** | Dashboard web app |
| **NumPy / OpenCV** | Geometry, image processing |

---

## Setup

### Requirements
- Windows 10/11 or Linux
- NVIDIA GPU + CUDA 11.8+ recommended for dense reconstruction
- Anaconda or Miniconda

### Environment

```powershell
conda create -n cpt_env python=3.11 -y
conda activate cpt_env
pip install open3d pycolmap ultralytics streamlit plotly opencv-python-headless numpy Pillow scipy

# COLMAP binary
conda install -c conda-forge colmap -y
# OR: download Windows CUDA binary from https://github.com/colmap/colmap/releases
```

### API Key (optional — for Roboflow model download)

```powershell
# Create .env file — never commit this
echo ROBOFLOW_API_KEY=your_key_here > .env
```

### Verify

```powershell
colmap --version
python -c "import open3d, pycolmap, ultralytics, streamlit, plotly; print('All OK')"
```

---

## Run the Pipeline

### 0. Place images
```
data/eth3d/          ← ETH3D validation images (or any multi-view photo set)
data/raw_images_t1/  ← Day 1 site photos (30–60 overlapping images)
data/raw_images_t2/  ← Day 30 site photos
```

**Capture guidance:** Walk around in a full arc. 60–80% overlap between shots. Avoid motion blur. Translate the camera — don't pan in place.

### 1. Reconstruct (COLMAP SfM + MVS)
```powershell
python src/01_reconstruct.py --images data/raw_images_t1 --workspace data/colmap_t1
python src/01_reconstruct.py --images data/raw_images_t2 --workspace data/colmap_t2
```

### 2. Download detection model weights
```powershell
# With Roboflow key (set ROBOFLOW_API_KEY in .env first):
python src/download_model.py

# Without a key — automatically falls back to HuggingFace:
python src/download_model.py
```

### 3. Detect objects
```powershell
python src/02_detect.py --images data/raw_images_t1 --output outputs/detections_t1.json
python src/02_detect.py --images data/raw_images_t2 --output outputs/detections_t2.json
```

Preview annotated images at `outputs/visualizations/det_preview_*.jpg`.

### 4. Back-project detections → 3D labels
```powershell
python src/03_project_to_3d.py \
  --reconstruction data/colmap_t1/sparse/0 \
  --pointcloud data/colmap_t1/dense/fused.ply \
  --detections outputs/detections_t1.json \
  --output-ply outputs/pointclouds/t1_labeled.ply \
  --output-summary outputs/t1_class_summary.json

python src/03_project_to_3d.py \
  --reconstruction data/colmap_t2/sparse/0 \
  --pointcloud data/colmap_t2/dense/fused.ply \
  --detections outputs/detections_t2.json \
  --output-ply outputs/pointclouds/t2_labeled.ply \
  --output-summary outputs/t2_class_summary.json
```

### 5. Compare progress
```powershell
python src/04_compare_progress.py \
  --t1-ply outputs/pointclouds/t1_labeled.ply \
  --t2-ply outputs/pointclouds/t2_labeled.ply \
  --t1-summary outputs/t1_class_summary.json \
  --t2-summary outputs/t2_class_summary.json \
  --output outputs/progress_report.json \
  --skip-alignment
```

### 6. BIM comparison
```powershell
python src/06_bim_compare.py
```

### 7. Launch dashboard
```powershell
streamlit run src/05_visualize.py
```

---

## Pipeline vs Industry Platform Mapping

| This pipeline | Industry equivalent |
|---------------|---------------------|
| COLMAP SfM + MVS | Reality capture / photogrammetry engine |
| YOLOv8-World detection | AI perception layer (open-vocabulary) |
| 2D→3D back-projection | Element tracking — 3D geometry tagged with classes |
| T1/T2 voxel delta | Volume-based progress metrics |
| BIM element coverage | BIM-anchored percent complete per structural element |
| Deviation Alerts | Schedule vs actual flagging |
| Streamlit dashboard | Spatially referenced progress reporting UI |

**What production systems add:** LiDAR fusion, SLAM for continuous video input, GPS/GCP georeferencing, IFC model parsing for per-element target volumes, deviation detection against design geometry.

---

## Known Limitations

1. **Mixed datasets:** Object detection (gallery, bar chart) runs on real construction site photos — excavation phase (Day 1) and structural phase (Day 30). The 3D reconstruction and BIM analysis use the ETH3D multi-view stereo benchmark, a standard SfM validation dataset, since running COLMAP on the same construction images requires a full GPU capture session. In production, all stages use the same site photos.

2. **BIM is synthetic:** The BIM model has 3 generic zones (Foundation / Walls / Upper Structure). Production uses an architect's IFC model with per-element target geometry.

3. **Volume metric is relative:** "63% volume removed" means the point cloud shrank between T1 and T2 (proxy dataset artifact), not that 63% of the building was demolished. With real before/after site photos, the metric shows construction growth.

4. **Dense reconstruction needs GPU:** `patch_match_stereo` is 10–100× slower on CPU. A 60-image set takes ~5 min on RTX 3070 vs several hours on CPU.

5. **Detection classes:** YOLOv8-World detects general construction objects (person, truck, excavator). Fine-grained element tracking (formwork, rebar, MEP) requires custom annotation and fine-tuning.
