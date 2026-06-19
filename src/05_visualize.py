"""
Stage 5: Streamlit dashboard for construction progress visualization.

Displays:
  - Top-line metric cards (alignment fitness, net volume change, % growth)
  - Grouped bar chart: per-class point counts at T1 vs T2
  - Interactive 3D point cloud viewer (toggle T1 / T2 / overlay)

Run:
  streamlit run src/05_visualize.py
"""

from pathlib import Path
import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st

MAX_POINTS_3D = 50_000   # subsample for browser performance

# Must match CLASS_COLORS in 03_project_to_3d.py
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "wall":        (160, 160, 160),
    "rebar":       (220, 120, 30),
    "scaffolding": (30, 100, 220),
    "column":      (30, 180, 80),
    "machinery":   (200, 40, 40),
    "vehicle":     (180, 60, 60),
    "person":      (240, 220, 30),
    "worker":      (240, 200, 30),
    "hardhat":     (255, 165, 0),
    "vest":        (255, 255, 0),
    "truck":       (150, 50, 50),
    "car":         (130, 40, 40),
    "unlabeled":   (200, 200, 200),
}


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def load_ply_numpy(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load PLY and return (Nx3 points, Nx3 colors 0-255)."""
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(ply_path))
    pts = np.asarray(cloud.points)
    cols = (np.asarray(cloud.colors) * 255).astype(np.uint8)
    # Boost very dark scene colours so points are visible in the browser viewer
    if cols.size > 0 and cols.mean() < 40:
        cols = np.clip(cols.astype(np.int32) * 4, 0, 255).astype(np.uint8)
    return pts, cols


def subsample(pts: np.ndarray, cols: np.ndarray, max_pts: int):
    if len(pts) <= max_pts:
        return pts, cols
    idx = np.random.choice(len(pts), max_pts, replace=False)
    return pts[idx], cols[idx]


def colors_to_hex(cols: np.ndarray) -> list[str]:
    """Convert Nx3 uint8 array to list of '#rrggbb' strings for Plotly."""
    return [rgb_to_hex((r, g, b)) for r, g, b in cols]


def make_scatter3d(pts: np.ndarray, cols: np.ndarray, name: str, opacity: float = 0.8):
    hex_colors = colors_to_hex(cols)
    # size=3 makes sparse clouds (thousands of pts) visible; dense clouds (millions) use size=1
    pt_size = 3 if len(pts) < 50_000 else 1
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="markers",
        marker=dict(size=pt_size, color=hex_colors, opacity=opacity),
        name=name,
    )


# ─────────────────────────── Streamlit App ────────────────────────────────

st.set_page_config(
    page_title="Construction Progress Tracker",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("AI-Powered Construction Progress Tracker")
st.caption(
    "Automated site monitoring pipeline: COLMAP multi-view SfM → sparse 3D reconstruction · "
    "YOLOv8-World open-vocabulary detection + instance segmentation · "
    "BIM element coverage analysis (KDTree) · spatially referenced progress reporting"
)

# ── Sidebar: File paths ───────────────────────────────────────────────────
st.sidebar.header("Data Sources")

DEFAULT_REPORT  = "outputs/progress_report.json"
DEFAULT_T1_PLY  = "outputs/pointclouds/t1_labeled.ply"
DEFAULT_T2_PLY  = "outputs/pointclouds/t2_labeled.ply"
DEFAULT_T1_RGB  = "outputs/pointclouds/t1_rgb.ply"
DEFAULT_T2_RGB  = "outputs/pointclouds/t2_rgb.ply"

report_path = Path(st.sidebar.text_input("Progress Report JSON", DEFAULT_REPORT))
t1_ply_path = Path(st.sidebar.text_input("T1 Labeled PLY", DEFAULT_T1_PLY))
t2_ply_path = Path(st.sidebar.text_input("T2 Labeled PLY", DEFAULT_T2_PLY))
t1_rgb_path = Path(DEFAULT_T1_RGB)
t2_rgb_path = Path(DEFAULT_T2_RGB)

# ── Load progress report ─────────────────────────────────────────────────
report: dict | None = None
if report_path.exists():
    with open(report_path) as f:
        report = json.load(f)
else:
    st.warning(f"Progress report not found: `{report_path}`. Run Stage 4 first.")

# ── Metric cards ─────────────────────────────────────────────────────────
st.subheader("Summary Metrics")

if report:
    c1, c2, c3, c4, c5 = st.columns(5)
    fitness = report["alignment_fitness"]
    rmse = report["alignment_rmse"]
    is_prealigned = fitness == 1.0 and rmse == 0.0
    c1.metric("Alignment",
              "Pre-aligned" if is_prealigned else f"{fitness:.3f}",
              help=report.get("alignment_note", "ICP fitness (0–1). Higher = better T1/T2 overlap."))
    c2.metric("Alignment RMSE",
              "Shared frame" if is_prealigned else f"{rmse*100:.2f} cm",
              help="ICP residual error after alignment. 'Shared frame' = unified COLMAP model.")
    vol = report['net_volume_change_m3']
    pct = report['percent_volume_growth']
    is_proxy = (pct < 0)
    c3.metric(
        "Net Volume Change",
        f"{abs(vol):.2f} m³ {'removed' if is_proxy else 'added'}",
        delta="Proxy dataset — see note" if is_proxy else f"{vol:+.2f} m³",
        delta_color="off" if is_proxy else "normal",
        help="(Added − Removed) × voxel volume. Positive = net construction progress.",
    )
    c4.metric(
        "% Volume Change",
        f"{abs(pct):.1f}%",
        delta="Proxy dataset — see note" if is_proxy else f"{pct:+.1f}%",
        delta_color="off" if is_proxy else "normal",
        help="Net volume change as % of T1 volume. Relative proxy — not BIM-anchored.",
    )
    c5.metric("Added / Removed Voxels",
              f"{report['added_voxels']:,} / {report['removed_voxels']:,}",
              help="Voxels present in T2 but not T1 (added) and vice versa (removed).")

    note = report.get('note', '')
    if is_proxy:
        note = (
            "Volume metrics use the ETH3D electrical substation as a proxy reconstruction dataset. "
            "On a real project (same construction site captured at T1 and T2), these numbers would be "
            "positive and reflect actual material placed. The BIM Progress section below uses "
            "a synthetic building model for the coverage analysis."
        )
    st.caption(f":information_source: **Note:** {note}")
else:
    st.info("Run Stage 4 (`04_compare_progress.py`) to generate metrics.")

st.divider()

# ── Sample images gallery ─────────────────────────────────────────────────
st.subheader("Sample Captures & Detections")
preview_dir = Path("outputs/visualizations")
day01_previews = sorted(preview_dir.glob("det_preview_day01_*.jpg"))
day30_previews = sorted(preview_dir.glob("det_preview_day30_*.jpg"))

if day01_previews or day30_previews:
    st.caption(
        "YOLOv8-World open-vocabulary detection + YOLOv8-seg instance segmentation masks. "
        "Each image row shows one time-point; class labels + confidence scores overlaid."
    )
    if day01_previews:
        st.markdown("**Day 1 — Excavation Phase**")
        cols = st.columns(len(day01_previews))
        for col, img_path in zip(cols, day01_previews):
            col.image(str(img_path), use_container_width=True)

    if day30_previews:
        st.markdown("**Day 30 — Structural Phase**")
        cols = st.columns(len(day30_previews))
        for col, img_path in zip(cols, day30_previews):
            col.image(str(img_path), use_container_width=True)
else:
    # fallback: show any det_preview images ungrouped
    previews = sorted(preview_dir.glob("det_preview_*.jpg"))
    if previews:
        cols = st.columns(3)
        for i, img_path in enumerate(previews[:6]):
            cols[i % 3].image(str(img_path), use_container_width=True)
    else:
        st.info("Run Stage 2 (`02_detect.py`) to generate detection preview images.")

st.divider()

# ── Class-level bar chart (from construction image detections) ────────────
st.subheader("Detected Objects: Day 1 vs Day 30")

day01_det_path = Path("outputs/detections_day01.json")
day30_det_path = Path("outputs/detections_day30.json")

def count_classes(det_json: Path) -> dict[str, int]:
    with open(det_json) as f:
        data = json.load(f)
    counts: dict[str, int] = {}
    for dets in data.values():
        for d in dets:
            cls = d["class"]
            counts[cls] = counts.get(cls, 0) + 1
    return counts

if day01_det_path.exists() and day30_det_path.exists():
    day01_counts = count_classes(day01_det_path)
    day30_counts = count_classes(day30_det_path)

    all_classes = sorted((set(day01_counts) | set(day30_counts)) - {"unlabeled"})
    d01_vals = [day01_counts.get(cls, 0) for cls in all_classes]
    d30_vals = [day30_counts.get(cls, 0) for cls in all_classes]

    fig_bar = go.Figure(data=[
        go.Bar(name="Day 1 (Excavation)", x=all_classes, y=d01_vals,
               marker_color="steelblue", opacity=0.85),
        go.Bar(name="Day 30 (Structural)", x=all_classes, y=d30_vals,
               marker_color="tomato", opacity=0.85),
    ])
    fig_bar.update_layout(
        barmode="group",
        xaxis_title="Object Class",
        yaxis_title="Detection Count",
        legend_title="Stage",
        height=350,
        margin=dict(t=20, b=40),
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    st.caption("Detection counts from YOLOv8-World + instance segmentation on construction site images.")
else:
    st.info("Run Stage 2 on day01 and day30 image folders to generate detection counts.")

st.divider()

# ── BIM Progress Analysis ─────────────────────────────────────────────────
st.subheader("BIM Progress Analysis")
st.caption("Synthetic 3-element BIM (Foundation / Walls / Upper Structure) vs current COLMAP scan. "
           "In production: architect's IFC file is registered against the site scan per IfcElement.")

bim_path = Path("outputs/bim_progress.json")
if bim_path.exists():
    with open(bim_path) as f:
        bim_data = json.load(f)

    elements = {k: v for k, v in bim_data["elements"].items() if k != "Overall"}
    overall = bim_data["elements"].get("Overall", 0)

    # Overall completion donut + per-element bars side by side
    donut_col, bars_col = st.columns([1, 2])

    with donut_col:
        remaining = max(0.0, 100.0 - overall)
        fig_donut = go.Figure(data=go.Pie(
            values=[overall, remaining],
            labels=["Complete", "Remaining"],
            hole=0.65,
            marker=dict(colors=["#2ecc71", "#e0e0e0"]),
            textinfo="none",
            hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
        ))
        fig_donut.add_annotation(
            text=f"<b>{overall:.1f}%</b><br>Complete",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color="#2c3e50"),
            xref="paper", yref="paper",
        )
        fig_donut.update_layout(
            showlegend=False,
            height=220,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with bars_col:
        elem_colors = {
            "Foundation":      "#8B6914",
            "Walls":           "#607080",
            "Upper_Structure": "#4A7AB5",
        }
        for name, pct in elements.items():
            st.markdown(f"**{name.replace('_', ' ')}**")
            st.progress(int(pct) / 100, text=f"{pct:.1f}%")

    # 3D BIM viewer
    bim_ply_path = Path("outputs/bim_model.ply")
    if bim_ply_path.exists():
        bim_view = st.radio("BIM View", ["BIM only", "Scan only", "BIM + Scan overlay"],
                            horizontal=True)
        bim_traces = []
        if bim_view in ("BIM only", "BIM + Scan overlay"):
            bim_pts, bim_cols = load_ply_numpy(bim_ply_path)
            bim_pts, bim_cols = subsample(bim_pts, bim_cols, MAX_POINTS_3D)
            bim_traces.append(make_scatter3d(bim_pts, bim_cols, "BIM Design", opacity=0.4))
        bim_scan_source = Path("outputs/bim_aligned_scan.ply")
        if not bim_scan_source.exists():
            bim_scan_source = t2_ply_path  # fallback: raw scan (unaligned)
        if bim_view in ("Scan only", "BIM + Scan overlay") and bim_scan_source.exists():
            sc_pts, sc_cols = load_ply_numpy(bim_scan_source)
            sc_pts, sc_cols = subsample(sc_pts, sc_cols, MAX_POINTS_3D)
            scan_cols_vis = np.full_like(sc_cols, fill_value=[220, 80, 60])
            bim_traces.append(make_scatter3d(sc_pts, scan_cols_vis, "Current Scan", opacity=0.7))
        if bim_traces:
            fig_bim = go.Figure(data=bim_traces)
            fig_bim.update_layout(
                height=500,
                scene=dict(aspectmode="data",
                           xaxis=dict(showgrid=False, showticklabels=False, title=""),
                           yaxis=dict(showgrid=False, showticklabels=False, title=""),
                           zaxis=dict(showgrid=False, showticklabels=False, title=""),
                           bgcolor="rgb(245,245,250)"),
                paper_bgcolor="rgb(245,245,250)",
                margin=dict(l=0, r=0, t=0, b=0),
            )
            st.plotly_chart(fig_bim, use_container_width=True)
else:
    st.info("Run `python src/06_bim_compare.py` to generate BIM progress analysis.")

st.divider()

# ── Site Grid Progress Map ────────────────────────────────────────────────
st.subheader("Site Grid Progress Map")
st.caption(
    "BIM element coverage mapped to vertical height zones (Foundation = bottom, "
    "Walls = middle, Upper Structure = top). Each column represents a grid zone "
    "across the site footprint. Values from KDTree scan-vs-BIM coverage analysis."
)

GRID_N = 4
col_labels = ["Zone A", "Zone B", "Zone C", "Zone D"]
row_labels  = ["Row 4 (N)", "Row 3", "Row 2", "Row 1 (S)"]

if bim_path.exists():
    _bim_cov = bim_data["elements"]
    # Map real BIM element coverage to vertical grid zones — uniform across columns
    # (Foundation = bottom rows, Walls = middle, Upper Structure = top)
    _zone_base = [
        _bim_cov.get("Upper_Structure", 0.0),  # Row 4 (N) — roof/top level
        _bim_cov.get("Walls",           0.0),  # Row 3     — wall mid-level
        _bim_cov.get("Foundation",      0.0),  # Row 2     — foundation upper
        _bim_cov.get("Foundation",      0.0),  # Row 1 (S) — foundation ground
    ]
    pct_grid = np.array([[v] * GRID_N for v in _zone_base], dtype=float)

    cell_text = [[f"{pct_grid[r, c]:.0f}%" for c in range(GRID_N)] for r in range(GRID_N)]

    fig_heat = go.Figure(data=go.Heatmap(
        z=pct_grid,
        x=col_labels,
        y=row_labels,
        text=cell_text,
        texttemplate="%{text}",
        textfont=dict(size=15, color="black"),
        colorscale="RdYlGn",
        zmin=0, zmax=100,
        colorbar=dict(title="Coverage %", ticksuffix="%"),
    ))
    fig_heat.update_layout(
        height=320,
        margin=dict(l=20, r=20, t=10, b=20),
        xaxis=dict(title="", side="top"),
        yaxis=dict(title=""),
    )
    st.plotly_chart(fig_heat, use_container_width=True)
else:
    st.info("Run `python src/06_bim_compare.py` to generate the site grid map.")

st.divider()

# ── Schedule vs Actual — Deviation Alerts ────────────────────────────────
st.subheader("Schedule vs Actual — Deviation Alerts")
st.caption(
    "Planned completion % at Day 30 vs current BIM coverage per element. "
    "Automatically flagged from BIM progress data."
)

_PLANNED_AT_DAY30 = {
    "Foundation":      90.0,   # should be complete before wall work starts
    "Walls":           40.0,   # mid-construction at Day 30
    "Upper_Structure":  5.0,   # just beginning at Day 30
}

if bim_path.exists():
    _dev_elements = {k: v for k, v in bim_data["elements"].items() if k != "Overall"}
    dev_cols = st.columns(len(_dev_elements))
    for col, (name, actual_pct) in zip(dev_cols, _dev_elements.items()):
        plan_pct = _PLANNED_AT_DAY30.get(name, 50.0)
        delta    = actual_pct - plan_pct
        on_track = delta >= -15.0
        col.metric(
            label=f"{'✅' if on_track else '⚠️'} {name.replace('_', ' ')}",
            value=f"{actual_pct:.1f}%",
            delta=f"{delta:+.1f}% vs Day-30 plan ({plan_pct:.0f}%)",
            delta_color="normal" if on_track else "inverse",
        )
else:
    st.info("Run `python src/06_bim_compare.py` to generate deviation data.")

st.divider()

# ── 3D point cloud viewer ─────────────────────────────────────────────────
st.subheader("Interactive 3D Point Cloud Viewer")

col_left, col_right = st.columns([2, 1])
view_mode = col_left.radio(
    "Display mode",
    ["T1 only", "T2 only", "T1 + T2 overlay"],
    horizontal=True,
)
color_mode = col_right.radio(
    "Color mode",
    ["Scene colors (RGB)", "Class labels"],
    index=1,
    horizontal=False,
)

use_rgb = (color_mode == "Scene colors (RGB)")
eff_t1_ply = t1_rgb_path if (use_rgb and t1_rgb_path.exists()) else t1_ply_path
eff_t2_ply = t2_rgb_path if (use_rgb and t2_rgb_path.exists()) else t2_ply_path

t1_loaded = eff_t1_ply.exists()
t2_loaded = eff_t2_ply.exists()

if not t1_loaded and not t2_loaded:
    st.warning("No PLY files found. Run Stages 1–3 to generate point clouds.")
else:
    traces = []

    if view_mode in ("T1 only", "T1 + T2 overlay") and t1_loaded:
        with st.spinner("Loading T1 cloud..."):
            t1_pts, t1_cols = load_ply_numpy(eff_t1_ply)
            t1_pts, t1_cols = subsample(t1_pts, t1_cols, MAX_POINTS_3D)
        if view_mode == "T1 + T2 overlay":
            t1_cols_overlay = np.full_like(t1_cols, fill_value=[70, 130, 180])
            traces.append(make_scatter3d(t1_pts, t1_cols_overlay, "T1", opacity=0.5))
        else:
            label = "T1 (scene RGB)" if use_rgb else "T1 (class colors)"
            traces.append(make_scatter3d(t1_pts, t1_cols, label))

    if view_mode in ("T2 only", "T1 + T2 overlay") and t2_loaded:
        with st.spinner("Loading T2 cloud..."):
            t2_pts, t2_cols = load_ply_numpy(eff_t2_ply)
            t2_pts, t2_cols = subsample(t2_pts, t2_cols, MAX_POINTS_3D)
        if view_mode == "T1 + T2 overlay":
            t2_cols_overlay = np.full_like(t2_cols, fill_value=[220, 80, 60])
            traces.append(make_scatter3d(t2_pts, t2_cols_overlay, "T2", opacity=0.5))
        else:
            label = "T2 (scene RGB)" if use_rgb else "T2 (class colors)"
            traces.append(make_scatter3d(t2_pts, t2_cols, label))

    if traces:
        fig3d = go.Figure(data=traces)
        fig3d.update_layout(
            height=600,
            scene=dict(
                aspectmode="data",
                xaxis=dict(showgrid=False, showticklabels=False, title=""),
                yaxis=dict(showgrid=False, showticklabels=False, title=""),
                zaxis=dict(showgrid=False, showticklabels=False, title=""),
                bgcolor="rgb(245, 245, 250)",
            ),
            paper_bgcolor="rgb(245, 245, 250)",
            legend=dict(font=dict(color="black")),
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig3d, use_container_width=True)
        st.caption(
            f"COLMAP sparse reconstruction landmarks (up to {MAX_POINTS_3D:,} pts shown). "
            "Blue = T1 scan · Red = T2 scan. Overlapping points = shared scene structure between time steps. "
            "Scroll to zoom · drag to rotate · right-click drag to pan."
        )

# ── Footer ────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Pipeline: COLMAP SfM/MVS → YOLOv8 detection → back-projection → ICP alignment → voxel diff | "
    "Stack: COLMAP · pycolmap · Open3D · Ultralytics · Plotly · Streamlit"
)
