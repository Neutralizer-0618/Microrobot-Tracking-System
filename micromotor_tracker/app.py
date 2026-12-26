from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from micromotor_tracker.core.analysis import compute_population_summary, compute_track_statistics, filter_results_by_mean_speed
from micromotor_tracker.core.calibration import compute_calibration
from micromotor_tracker.core.detection import run_detection
from micromotor_tracker.core.export import export_msd_results, export_results, export_single_msd_results
from micromotor_tracker.core.msd import (
    compute_per_track_msd,
    compute_speed_observations,
    should_run_msd_pipeline,
    summarize_msd,
)
from micromotor_tracker.core.tracking import run_tracking
from micromotor_tracker.core.video_io import load_video_source, save_uploaded_file
from micromotor_tracker.core.visualization import (
    build_speed_distribution_table,
    create_motility_ratio_figure,
    create_msd_comparison_figure,
    create_msd_summary_figure,
    create_speed_distribution_figure,
    create_speed_heatmap_comparison_figure,
    draw_detection_overlay,
    draw_track_overlay,
    render_trajectory_overlay,
)
from micromotor_tracker.models.interactive_classifier import InteractiveClassifier
from micromotor_tracker.utils.canvas_compat import st_canvas
from micromotor_tracker.utils.config import (
    AnalysisConfig,
    CalibrationConfig,
    DetectionConfig,
    MSDConfig,
    TrackingConfig,
    serialize_parameters,
)
from micromotor_tracker.utils.i18n import translate
from micromotor_tracker.utils.geometry import Box, line_from_canvas_object, rect_from_canvas_object


st.set_page_config(page_title="Microrobot Tracking System", layout="wide")

CALIBRATION_COLOR = "#ff006e"
ROI_COLOR = "#3a86ff"
POSITIVE_COLOR = "#ff9f1c"
NEGATIVE_COLOR = "#d90429"
FEEDBACK_URL = "https://docs.google.com/forms/d/e/1FAIpQLSdrw2TUuxfJl4pZ7hjx17J7G0UuLERHxyn4YRcWcM23tD3BMw/viewform?usp=pp_url&entry.116500054=Microrobot%20Tracking%20System&hl=en"
WORKSPACES = ["Microrobot Tracking", "Tracer-particle MSD"]
MSD_CONDITIONS = {
    "active": "Active algae condition",
    "static": "Static/no-algae control",
}


# Streamlit reruns this script on language changes. Bind the viewer's language
# for this render so callbacks can format options outside the script context.
tr = partial(translate, language=st.session_state.get("ui_language", "English"))


def init_state() -> None:
    defaults = {
        "workspace": WORKSPACES[0],
        "uploaded_name": None,
        "video_source": None,
        "annotation_mode": "inspect",
        "canvas_revision": 0,
        "canvas_drawings": {},
        "last_canvas_seed_key": None,
        "roi_box": None,
        "roi_frame_index": None,
        "calibration": None,
        "calibration_frame_index": None,
        "positive_boxes_by_frame": {},
        "negative_boxes_by_frame": {},
        "classifier": None,
        "classifier_summary": None,
        "detections": pd.DataFrame(),
        "track_rows": pd.DataFrame(),
        "track_meta": pd.DataFrame(),
        "track_stats": pd.DataFrame(),
        "speed_table": pd.DataFrame(),
        "population_summary": pd.DataFrame(),
        "export_paths": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def init_msd_state() -> None:
    defaults = {
        "msd_shared_fps_calibration": False,
        "msd_edit_condition": "active",
        "msd_run_requested": False,
        "msd_results_ready": False,
        "msd_export_paths": None,
        "msd_drift_correction": True,
        "msd_active_source_info": {},
        "msd_static_source_info": {},
        "msd_single_source_info": {},
        "msd_active_detections": pd.DataFrame(),
        "msd_static_detections": pd.DataFrame(),
        "msd_active_track_rows": pd.DataFrame(),
        "msd_static_track_rows": pd.DataFrame(),
        "msd_per_track_msd": pd.DataFrame(),
        "msd_summary": pd.DataFrame(),
        "msd_active_speed_observations": pd.DataFrame(),
        "msd_static_speed_observations": pd.DataFrame(),
        "msd_active_representative_image": None,
        "msd_static_representative_image": None,
        "msd_parameters": None,
        "msd_active_frame_shape": None,
        "msd_static_frame_shape": None,
        "msd_active_fps_value": 30.0,
        "msd_static_fps_value": 30.0,
        "msd_single_fps_value": 30.0,
        "msd_active_representative_frame": 0,
        "msd_static_representative_frame": 0,
        "msd_single_representative_frame": 0,
        "single_msd_results_ready": False,
        "single_msd_export_paths": None,
        "single_msd_detections": pd.DataFrame(),
        "single_msd_track_rows": pd.DataFrame(),
        "single_msd_per_track_msd": pd.DataFrame(),
        "single_msd_summary": pd.DataFrame(),
        "single_msd_speed_observations": pd.DataFrame(),
        "single_msd_representative_image": None,
        "single_msd_frame_shape": None,
        "single_msd_parameters": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    for condition in [*MSD_CONDITIONS.keys(), "single"]:
        prefix = msd_prefix(condition)
        condition_defaults = {
            f"{prefix}uploaded_name": None,
            f"{prefix}video_source": None,
            f"{prefix}annotation_mode": "inspect",
            f"{prefix}canvas_revision": 0,
            f"{prefix}canvas_drawings": {},
            f"{prefix}last_canvas_seed_key": None,
            f"{prefix}roi_box": None,
            f"{prefix}roi_frame_index": None,
            f"{prefix}calibration": None,
            f"{prefix}calibration_frame_index": None,
            f"{prefix}positive_boxes_by_frame": {},
            f"{prefix}negative_boxes_by_frame": {},
            f"{prefix}classifier": None,
            f"{prefix}classifier_summary": None,
        }
        for key, value in condition_defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value


def reset_analysis_state() -> None:
    st.session_state["detections"] = pd.DataFrame()
    st.session_state["track_rows"] = pd.DataFrame()
    st.session_state["track_meta"] = pd.DataFrame()
    st.session_state["track_stats"] = pd.DataFrame()
    st.session_state["speed_table"] = pd.DataFrame()
    st.session_state["population_summary"] = pd.DataFrame()
    st.session_state["export_paths"] = None


def reset_msd_results_state() -> None:
    st.session_state["msd_results_ready"] = False
    st.session_state["msd_export_paths"] = None
    st.session_state["msd_active_detections"] = pd.DataFrame()
    st.session_state["msd_static_detections"] = pd.DataFrame()
    st.session_state["msd_active_track_rows"] = pd.DataFrame()
    st.session_state["msd_static_track_rows"] = pd.DataFrame()
    st.session_state["msd_per_track_msd"] = pd.DataFrame()
    st.session_state["msd_summary"] = pd.DataFrame()
    st.session_state["msd_active_speed_observations"] = pd.DataFrame()
    st.session_state["msd_static_speed_observations"] = pd.DataFrame()
    st.session_state["msd_active_representative_image"] = None
    st.session_state["msd_static_representative_image"] = None
    st.session_state["msd_parameters"] = None
    st.session_state["msd_active_frame_shape"] = None
    st.session_state["msd_static_frame_shape"] = None


def reset_single_msd_results_state() -> None:
    st.session_state["single_msd_results_ready"] = False
    st.session_state["single_msd_export_paths"] = None
    st.session_state["single_msd_detections"] = pd.DataFrame()
    st.session_state["single_msd_track_rows"] = pd.DataFrame()
    st.session_state["single_msd_per_track_msd"] = pd.DataFrame()
    st.session_state["single_msd_summary"] = pd.DataFrame()
    st.session_state["single_msd_speed_observations"] = pd.DataFrame()
    st.session_state["single_msd_representative_image"] = None
    st.session_state["single_msd_frame_shape"] = None
    st.session_state["single_msd_parameters"] = None


def reset_msd_condition_state(condition: str) -> None:
    prefix = msd_prefix(condition)
    for suffix in [
        "annotation_mode",
        "canvas_revision",
        "canvas_drawings",
        "last_canvas_seed_key",
        "roi_box",
        "roi_frame_index",
        "calibration",
        "calibration_frame_index",
        "positive_boxes_by_frame",
        "negative_boxes_by_frame",
        "classifier",
        "classifier_summary",
    ]:
        st.session_state[f"{prefix}{suffix}"] = {
            "annotation_mode": "inspect",
            "canvas_revision": 0,
            "canvas_drawings": {},
            "last_canvas_seed_key": None,
            "roi_box": None,
            "roi_frame_index": None,
            "calibration": None,
            "calibration_frame_index": None,
            "positive_boxes_by_frame": {},
            "negative_boxes_by_frame": {},
            "classifier": None,
            "classifier_summary": None,
        }[suffix]
    if condition == "single":
        reset_single_msd_results_state()
    else:
        reset_msd_results_state()


def bump_canvas_revision() -> None:
    st.session_state["canvas_revision"] += 1


def bump_msd_canvas_revision(prefix: str) -> None:
    st.session_state[f"{prefix}canvas_revision"] += 1


def scale_frame_for_canvas(frame, max_width: int = 900) -> tuple[Image.Image, float, float]:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    if width <= max_width:
        return Image.fromarray(rgb), 1.0, 1.0
    scale = max_width / width
    resized = cv2.resize(rgb, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return Image.fromarray(resized), width / resized.shape[1], height / resized.shape[0]


def box_to_original(box: Box, scale_x: float, scale_y: float) -> Box:
    x, y, w, h = box
    return (
        int(round(x * scale_x)),
        int(round(y * scale_y)),
        int(round(w * scale_x)),
        int(round(h * scale_y)),
    )


def point_to_original(point: Tuple[float, float], scale_x: float, scale_y: float) -> Tuple[float, float]:
    return point[0] * scale_x, point[1] * scale_y


def canvas_state_key(mode: str, frame_index: int) -> str:
    return f"{mode}:{frame_index}"


def msd_prefix(condition: str) -> str:
    return f"msd_{condition}_"


def clear_canvas_drawings(mode: str, frame_index: Optional[int] = None) -> None:
    if frame_index is None:
        st.session_state["canvas_drawings"] = {
            key: value for key, value in st.session_state["canvas_drawings"].items() if not key.startswith(f"{mode}:")
        }
        return
    st.session_state["canvas_drawings"].pop(canvas_state_key(mode, frame_index), None)


def clear_msd_canvas_drawings(prefix: str, mode: str, frame_index: Optional[int] = None) -> None:
    drawings_key = f"{prefix}canvas_drawings"
    if frame_index is None:
        st.session_state[drawings_key] = {
            key: value for key, value in st.session_state[drawings_key].items() if not key.startswith(f"{mode}:")
        }
        return
    st.session_state[drawings_key].pop(canvas_state_key(mode, frame_index), None)


def make_rect_object(box: Box, scale_x: float, scale_y: float, stroke: str) -> dict:
    x, y, w, h = box
    return {
        "type": "rect",
        "version": "4.4.0",
        "originX": "left",
        "originY": "top",
        "left": float(x / scale_x),
        "top": float(y / scale_y),
        "width": float(w / scale_x),
        "height": float(h / scale_y),
        "scaleX": 1.0,
        "scaleY": 1.0,
        "fill": "rgba(0,0,0,0)",
        "stroke": stroke,
        "strokeWidth": 2,
    }


def make_line_object(
    point_a: Tuple[float, float],
    point_b: Tuple[float, float],
    scale_x: float,
    scale_y: float,
    stroke: str,
) -> dict:
    return {
        "type": "line",
        "version": "4.4.0",
        "left": 0.0,
        "top": 0.0,
        "x1": float(point_a[0] / scale_x),
        "y1": float(point_a[1] / scale_y),
        "x2": float(point_b[0] / scale_x),
        "y2": float(point_b[1] / scale_y),
        "scaleX": 1.0,
        "scaleY": 1.0,
        "stroke": stroke,
        "strokeWidth": 3,
    }


def overlay_saved_annotations(frame, frame_index: int, exclude_mode: Optional[str] = None):
    canvas = frame.copy()
    if st.session_state["roi_box"] is not None and exclude_mode != "roi":
        x, y, w, h = st.session_state["roi_box"]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 170, 20), 2)
    calibration = st.session_state["calibration"]
    if (
        calibration is not None
        and st.session_state["calibration_frame_index"] == frame_index
        and exclude_mode != "calibration"
    ):
        p1 = (int(round(calibration.point_a[0])), int(round(calibration.point_a[1])))
        p2 = (int(round(calibration.point_b[0])), int(round(calibration.point_b[1])))
        cv2.line(canvas, p1, p2, (255, 0, 180), 2)
    if exclude_mode != "positive":
        for x, y, w, h in st.session_state["positive_boxes_by_frame"].get(frame_index, []):
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (20, 160, 255), 2)
    if exclude_mode != "negative":
        for x, y, w, h in st.session_state["negative_boxes_by_frame"].get(frame_index, []):
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 20, 220), 2)
    return canvas


def overlay_msd_annotations(prefix: str, frame, frame_index: int, exclude_mode: Optional[str] = None):
    canvas = frame.copy()
    roi_box = st.session_state[f"{prefix}roi_box"]
    calibration = st.session_state[f"{prefix}calibration"]
    if roi_box is not None and exclude_mode != "roi":
        x, y, w, h = roi_box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 170, 20), 2)
    if (
        calibration is not None
        and st.session_state[f"{prefix}calibration_frame_index"] == frame_index
        and exclude_mode != "calibration"
    ):
        p1 = (int(round(calibration.point_a[0])), int(round(calibration.point_a[1])))
        p2 = (int(round(calibration.point_b[0])), int(round(calibration.point_b[1])))
        cv2.line(canvas, p1, p2, (255, 0, 180), 2)
    if exclude_mode != "positive":
        for x, y, w, h in st.session_state[f"{prefix}positive_boxes_by_frame"].get(frame_index, []):
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (20, 160, 255), 2)
    if exclude_mode != "negative":
        for x, y, w, h in st.session_state[f"{prefix}negative_boxes_by_frame"].get(frame_index, []):
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 20, 220), 2)
    return canvas


def build_mode_initial_drawing(mode: str, frame_index: int, scale_x: float, scale_y: float) -> dict:
    objects: List[dict] = []
    if mode == "roi" and st.session_state["roi_box"] is not None:
        objects.append(make_rect_object(st.session_state["roi_box"], scale_x, scale_y, ROI_COLOR))
    elif mode == "calibration":
        calibration = st.session_state["calibration"]
        if calibration is not None and st.session_state["calibration_frame_index"] == frame_index:
            objects.append(make_line_object(calibration.point_a, calibration.point_b, scale_x, scale_y, CALIBRATION_COLOR))
    elif mode == "positive":
        for box in st.session_state["positive_boxes_by_frame"].get(frame_index, []):
            objects.append(make_rect_object(box, scale_x, scale_y, POSITIVE_COLOR))
    elif mode == "negative":
        for box in st.session_state["negative_boxes_by_frame"].get(frame_index, []):
            objects.append(make_rect_object(box, scale_x, scale_y, NEGATIVE_COLOR))
    return {"version": "4.4.0", "objects": objects}


def build_msd_mode_initial_drawing(prefix: str, mode: str, frame_index: int, scale_x: float, scale_y: float) -> dict:
    objects: List[dict] = []
    if mode == "roi" and st.session_state[f"{prefix}roi_box"] is not None:
        objects.append(make_rect_object(st.session_state[f"{prefix}roi_box"], scale_x, scale_y, ROI_COLOR))
    elif mode == "calibration":
        calibration = st.session_state[f"{prefix}calibration"]
        if calibration is not None and st.session_state[f"{prefix}calibration_frame_index"] == frame_index:
            objects.append(make_line_object(calibration.point_a, calibration.point_b, scale_x, scale_y, CALIBRATION_COLOR))
    elif mode == "positive":
        for box in st.session_state[f"{prefix}positive_boxes_by_frame"].get(frame_index, []):
            objects.append(make_rect_object(box, scale_x, scale_y, POSITIVE_COLOR))
    elif mode == "negative":
        for box in st.session_state[f"{prefix}negative_boxes_by_frame"].get(frame_index, []):
            objects.append(make_rect_object(box, scale_x, scale_y, NEGATIVE_COLOR))
    return {"version": "4.4.0", "objects": objects}


def parse_mode_rectangles_from_json(json_data, frame_shape, scale_x: float, scale_y: float) -> Optional[List[Box]]:
    if json_data is None:
        return None
    width = int(round(frame_shape[1] / scale_x))
    height = int(round(frame_shape[0] / scale_y))
    boxes: List[Box] = []
    for obj in json_data.get("objects", []):
        if obj.get("type") != "rect":
            continue
        box = rect_from_canvas_object(obj, width, height)
        if box is None:
            continue
        boxes.append(box_to_original(box, scale_x, scale_y))
    return boxes


def parse_mode_lines_from_json(
    json_data,
    scale_x: float,
    scale_y: float,
) -> Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
    if json_data is None:
        return None
    lines = []
    for obj in json_data.get("objects", []):
        line = line_from_canvas_object(obj)
        if line is None:
            continue
        lines.append((point_to_original(line[0], scale_x, scale_y), point_to_original(line[1], scale_x, scale_y)))
    return lines


def collect_labeled_samples(video_source, positive_boxes_by_frame, negative_boxes_by_frame):
    frame_indices = sorted(set(positive_boxes_by_frame.keys()) | set(negative_boxes_by_frame.keys()))
    samples = []
    for sample_frame_index in frame_indices:
        samples.append(
            (
                video_source.get_frame(sample_frame_index),
                positive_boxes_by_frame.get(sample_frame_index, []),
                negative_boxes_by_frame.get(sample_frame_index, []),
                sample_frame_index,
            )
        )
    return samples


def set_annotation_mode(mode: str) -> None:
    st.session_state["annotation_mode"] = mode
    bump_canvas_revision()


def set_msd_annotation_mode(prefix: str, mode: str) -> None:
    st.session_state[f"{prefix}annotation_mode"] = mode
    bump_msd_canvas_revision(prefix)


def mode_config(mode: str) -> tuple[str, str, str]:
    if mode == "calibration":
        return "line", CALIBRATION_COLOR, "Calibration mode: draw a line directly on the current video frame."
    if mode == "roi":
        return "rect", ROI_COLOR, "ROI mode: draw a rectangle directly on the current video frame."
    if mode == "positive":
        return "rect", POSITIVE_COLOR, "Positive mode: draw orange boxes around target objects."
    if mode == "negative":
        return "rect", NEGATIVE_COLOR, "Negative mode: draw red boxes around debris or artifacts."
    return "transform", "#ffffff", "Inspect mode: browse frames and review overlays."


def uploaded_file_signature(uploaded_file) -> tuple[str, str]:
    data = uploaded_file.getvalue()
    return uploaded_file.name, hashlib.sha256(data).hexdigest()


def uploaded_file_source_info(uploaded_file, saved_path: str) -> dict:
    file_name, digest = uploaded_file_signature(uploaded_file)
    return {
        "name": file_name,
        "sha256": digest,
        "short_hash": digest[:12],
        "saved_path": saved_path,
        "size_bytes": len(uploaded_file.getvalue()),
    }


def load_tracking_video(uploaded_file) -> None:
    if uploaded_file is not None:
        signature = uploaded_file_signature(uploaded_file)
        if signature == st.session_state["uploaded_name"]:
            return
        data = uploaded_file.getvalue()
        saved_path = save_uploaded_file(uploaded_file.name, data)
        st.session_state["video_source"] = load_video_source(saved_path)
        st.session_state["uploaded_name"] = signature
        st.session_state["annotation_mode"] = "inspect"
        st.session_state["canvas_revision"] = 0
        st.session_state["canvas_drawings"] = {}
        st.session_state["last_canvas_seed_key"] = None
        st.session_state["roi_box"] = None
        st.session_state["roi_frame_index"] = None
        st.session_state["calibration"] = None
        st.session_state["calibration_frame_index"] = None
        st.session_state["positive_boxes_by_frame"] = {}
        st.session_state["negative_boxes_by_frame"] = {}
        st.session_state["classifier"] = None
        st.session_state["classifier_summary"] = None
        reset_analysis_state()


def load_msd_video(uploaded_file, condition: str) -> None:
    prefix = msd_prefix(condition)
    uploaded_key = f"{prefix}uploaded_name"
    source_key = f"{prefix}video_source"
    if uploaded_file is not None:
        signature = uploaded_file_signature(uploaded_file)
        if signature == st.session_state[uploaded_key]:
            return
        data = uploaded_file.getvalue()
        saved_path = save_uploaded_file(uploaded_file.name, data)
        st.session_state[source_key] = load_video_source(saved_path)
        st.session_state[uploaded_key] = signature
        st.session_state[f"msd_{condition}_source_info"] = uploaded_file_source_info(uploaded_file, saved_path)
        st.session_state[f"{prefix}annotation_mode"] = "inspect"
        st.session_state[f"{prefix}canvas_revision"] = 0
        st.session_state[f"{prefix}canvas_drawings"] = {}
        st.session_state[f"{prefix}last_canvas_seed_key"] = None
        st.session_state[f"{prefix}roi_box"] = None
        st.session_state[f"{prefix}roi_frame_index"] = None
        st.session_state[f"{prefix}calibration"] = None
        st.session_state[f"{prefix}calibration_frame_index"] = None
        st.session_state[f"{prefix}positive_boxes_by_frame"] = {}
        st.session_state[f"{prefix}negative_boxes_by_frame"] = {}
        st.session_state[f"{prefix}classifier"] = None
        st.session_state[f"{prefix}classifier_summary"] = None
        metadata = st.session_state[source_key].metadata
        fps_value = float(metadata.fps if metadata.fps_reliable and metadata.fps > 0 else 30.0)
        st.session_state[f"msd_{condition}_fps_value"] = fps_value
        st.session_state[f"msd_{condition}_representative_frame"] = 0
        if condition == "single":
            reset_single_msd_results_state()
        else:
            reset_msd_results_state()


def render_tracking_workspace() -> None:
    st.subheader(tr("Microrobot Tracking"))
    st.write(
        tr("Calibrate the scale, mark examples, and track multiple objects across frames. Review the motion statistics before exporting.")
    )

    uploaded_file = st.file_uploader(tr("Load video"), type=["mp4", "avi", "mov", "tif", "tiff"], key="tracking_uploader")
    load_tracking_video(uploaded_file)

    video_source = st.session_state["video_source"]
    if video_source is None:
        st.info(tr("Load a microscopy video or TIFF stack to begin."))
        return

    metadata = video_source.metadata
    default_fps = float(metadata.fps if metadata.fps_reliable and metadata.fps > 0 else 30.0)
    fps_value = st.number_input(tr("Frame rate (fps)"), min_value=0.1, value=default_fps, step=0.1, key="tracking_fps")
    frame_index = st.slider(tr("Frame navigation"), 0, max(metadata.frame_count - 1, 0), 0, 1, key="tracking_frame_index")
    frame = video_source.get_frame(frame_index)

    if not metadata.fps_reliable:
        st.warning(tr("The file FPS was unavailable or unreliable. Please confirm the manual FPS value above before analysis."))

    info_cols = st.columns(5)
    info_cols[0].metric(tr("Frames"), metadata.frame_count)
    info_cols[1].metric(tr("FPS"), f"{fps_value:.2f}")
    info_cols[2].metric(tr("Duration"), f"{metadata.frame_count / fps_value:.2f} s")
    info_cols[3].metric(tr("Width"), metadata.width)
    info_cols[4].metric(tr("Height"), metadata.height)

    toolbar_cols = st.columns(5)
    if toolbar_cols[0].button(tr("Inspect"), key="tracking_mode_inspect"):
        set_annotation_mode("inspect")
    if toolbar_cols[1].button(tr("Set fps and calibration"), key="tracking_mode_calibration"):
        set_annotation_mode("calibration")
    if toolbar_cols[2].button(tr("Select ROI"), key="tracking_mode_roi"):
        set_annotation_mode("roi")
    if toolbar_cols[3].button(tr("Select positive"), key="tracking_mode_positive"):
        set_annotation_mode("positive")
    if toolbar_cols[4].button(tr("Select negative"), key="tracking_mode_negative"):
        set_annotation_mode("negative")

    annotation_mode = st.session_state["annotation_mode"]
    drawing_mode, stroke_color, mode_message = mode_config(annotation_mode)
    st.caption(tr("Current mode: `{}`", tr(str(annotation_mode))))
    st.caption(tr(mode_message))

    background_frame = overlay_saved_annotations(frame, frame_index, exclude_mode=annotation_mode if annotation_mode != "inspect" else None)
    canvas_image, canvas_scale_x, canvas_scale_y = scale_frame_for_canvas(background_frame)
    active_canvas_state_key = canvas_state_key(annotation_mode, frame_index)
    component_canvas_key = f"main_canvas_{frame_index}_{annotation_mode}_{st.session_state['canvas_revision']}"
    should_seed_canvas = st.session_state.get("last_canvas_seed_key") != component_canvas_key
    initial_drawing = None
    if should_seed_canvas:
        initial_drawing = st.session_state["canvas_drawings"].get(active_canvas_state_key)
        if initial_drawing is None:
            initial_drawing = build_mode_initial_drawing(annotation_mode, frame_index, canvas_scale_x, canvas_scale_y)
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=3 if annotation_mode == "calibration" else 2,
        stroke_color=stroke_color,
        background_image=canvas_image,
        update_streamlit=True,
        height=canvas_image.height,
        width=canvas_image.width,
        drawing_mode=drawing_mode,
        initial_drawing=initial_drawing,
        key=component_canvas_key,
    )
    st.session_state["last_canvas_seed_key"] = component_canvas_key
    if annotation_mode != "inspect" and canvas_result.json_data is not None:
        st.session_state["canvas_drawings"][active_canvas_state_key] = canvas_result.json_data

    current_canvas_json = canvas_result.json_data or st.session_state["canvas_drawings"].get(active_canvas_state_key)

    if annotation_mode == "positive":
        parsed_positive = parse_mode_rectangles_from_json(current_canvas_json, frame.shape, canvas_scale_x, canvas_scale_y)
        if parsed_positive is not None:
            st.session_state["positive_boxes_by_frame"][frame_index] = parsed_positive
    elif annotation_mode == "negative":
        parsed_negative = parse_mode_rectangles_from_json(current_canvas_json, frame.shape, canvas_scale_x, canvas_scale_y)
        if parsed_negative is not None:
            st.session_state["negative_boxes_by_frame"][frame_index] = parsed_negative

    current_positive = st.session_state["positive_boxes_by_frame"].get(frame_index, [])
    current_negative = st.session_state["negative_boxes_by_frame"].get(frame_index, [])
    total_positive = sum(len(boxes) for boxes in st.session_state["positive_boxes_by_frame"].values())
    total_negative = sum(len(boxes) for boxes in st.session_state["negative_boxes_by_frame"].values())
    detections = st.session_state["detections"]
    track_rows = st.session_state["track_rows"]
    track_stats = st.session_state["track_stats"]
    population_summary = st.session_state["population_summary"]

    panel = st.container(border=True)
    with panel:
        if annotation_mode == "calibration":
            st.subheader(tr("Set fps and calibration"))
            calibration_cols = st.columns([1, 1, 2])
            with calibration_cols[0]:
                real_length_um = st.number_input(tr("Real-world line length (um)"), min_value=0.01, value=10.0, step=0.1, key="tracking_real_length_um")
            with calibration_cols[1]:
                if st.button(tr("Save calibration from frame"), key="tracking_save_calibration"):
                    parsed_lines = parse_mode_lines_from_json(current_canvas_json, canvas_scale_x, canvas_scale_y)
                    if not parsed_lines:
                        st.error(tr("Draw a calibration line on the current frame first."))
                    else:
                        line = parsed_lines[-1]
                        st.session_state["calibration"] = compute_calibration(line[0], line[1], real_length_um)
                        st.session_state["calibration_frame_index"] = frame_index
                        clear_canvas_drawings("calibration", frame_index)
                        bump_canvas_revision()
                        st.success(tr("Calibration saved for the full video."))
            with calibration_cols[2]:
                calibration = st.session_state["calibration"]
                if calibration is not None:
                    st.caption(
                        tr("Saved calibration: {:.6f} um/px, real length {:.2f} um, frame {}", calibration.micron_per_pixel, calibration.real_length_um, st.session_state['calibration_frame_index'])
                    )
                else:
                    st.caption(tr("No calibration saved yet."))

        elif annotation_mode == "roi":
            st.subheader(tr("Select ROI"))
            roi_cols = st.columns([1, 1, 2])
            with roi_cols[0]:
                if st.button(tr("Save ROI from frame"), key="tracking_save_roi"):
                    parsed_boxes = parse_mode_rectangles_from_json(current_canvas_json, frame.shape, canvas_scale_x, canvas_scale_y)
                    if not parsed_boxes:
                        st.error(tr("Draw an ROI rectangle on the current frame first."))
                    else:
                        st.session_state["roi_box"] = parsed_boxes[-1]
                        st.session_state["roi_frame_index"] = frame_index
                        clear_canvas_drawings("roi", frame_index)
                        bump_canvas_revision()
                        reset_analysis_state()
                        st.success(tr("ROI saved for the full video."))
            with roi_cols[1]:
                if st.button(tr("Clear ROI"), key="tracking_clear_roi"):
                    st.session_state["roi_box"] = None
                    st.session_state["roi_frame_index"] = None
                    clear_canvas_drawings("roi")
                    bump_canvas_revision()
                    reset_analysis_state()
                    st.success(tr("ROI cleared."))
            with roi_cols[2]:
                if st.session_state["roi_box"] is not None:
                    x, y, w, h = st.session_state["roi_box"]
                    st.caption(tr("Saved ROI: x={}, y={}, width={}, height={}, frame {}", x, y, w, h, st.session_state['roi_frame_index']))
                else:
                    st.caption(tr("No ROI saved yet."))

        elif annotation_mode == "positive":
            st.subheader(tr("Select Positive Examples"))
            sample_cols = st.columns(4)
            with sample_cols[0]:
                st.caption(tr("Current frame positive boxes: {}", len(current_positive)))
                if st.button(tr("Clear current positive"), key="tracking_clear_positive_current"):
                    st.session_state["positive_boxes_by_frame"][frame_index] = []
                    st.session_state["classifier"] = None
                    st.session_state["classifier_summary"] = None
                    clear_canvas_drawings("positive", frame_index)
                    bump_canvas_revision()
                    reset_analysis_state()
            with sample_cols[1]:
                st.caption(tr("All positive boxes: {}", total_positive))
                if st.button(tr("Clear all positive"), key="tracking_clear_positive_all"):
                    st.session_state["positive_boxes_by_frame"] = {}
                    st.session_state["classifier"] = None
                    st.session_state["classifier_summary"] = None
                    clear_canvas_drawings("positive")
                    bump_canvas_revision()
                    reset_analysis_state()
            with sample_cols[2]:
                st.caption(tr("Current positive annotations are preserved as raw canvas state."))
            with sample_cols[3]:
                if st.button(tr("Estimate object model"), key="tracking_fit_classifier_positive"):
                    try:
                        classifier = InteractiveClassifier()
                        labeled_samples = collect_labeled_samples(
                            video_source,
                            st.session_state["positive_boxes_by_frame"],
                            st.session_state["negative_boxes_by_frame"],
                        )
                        summary = classifier.fit_from_labeled_frames(labeled_samples)
                        st.session_state["classifier"] = classifier
                        st.session_state["classifier_summary"] = summary
                        reset_analysis_state()
                        st.success(tr("Interactive classifier updated from the annotated boxes across frames."))
                    except Exception as exc:
                        st.error(tr(str(exc)))

        elif annotation_mode == "negative":
            st.subheader(tr("Select Negative Examples"))
            sample_cols = st.columns(4)
            with sample_cols[0]:
                st.caption(tr("Current frame negative boxes: {}", len(current_negative)))
                if st.button(tr("Clear current negative"), key="tracking_clear_negative_current"):
                    st.session_state["negative_boxes_by_frame"][frame_index] = []
                    st.session_state["classifier"] = None
                    st.session_state["classifier_summary"] = None
                    clear_canvas_drawings("negative", frame_index)
                    bump_canvas_revision()
                    reset_analysis_state()
            with sample_cols[1]:
                st.caption(tr("All negative boxes: {}", total_negative))
                if st.button(tr("Clear all negative"), key="tracking_clear_negative_all"):
                    st.session_state["negative_boxes_by_frame"] = {}
                    st.session_state["classifier"] = None
                    st.session_state["classifier_summary"] = None
                    clear_canvas_drawings("negative")
                    bump_canvas_revision()
                    reset_analysis_state()
            with sample_cols[2]:
                st.caption(tr("Negative annotations share the same preserved raw canvas behavior."))
            with sample_cols[3]:
                if st.button(tr("Estimate object model"), key="tracking_fit_classifier_negative"):
                    try:
                        classifier = InteractiveClassifier()
                        labeled_samples = collect_labeled_samples(
                            video_source,
                            st.session_state["positive_boxes_by_frame"],
                            st.session_state["negative_boxes_by_frame"],
                        )
                        summary = classifier.fit_from_labeled_frames(labeled_samples)
                        st.session_state["classifier"] = classifier
                        st.session_state["classifier_summary"] = summary
                        reset_analysis_state()
                        st.success(tr("Interactive classifier updated from the annotated boxes across frames."))
                    except Exception as exc:
                        st.error(tr(str(exc)))

        else:
            st.subheader(tr("Inspect"))
            status_cols = st.columns(4)
            status_cols[0].metric(tr("Calibration"), tr("Saved") if st.session_state["calibration"] is not None else tr("Missing"))
            status_cols[1].metric(tr("ROI"), tr("Saved") if st.session_state["roi_box"] is not None else tr("Off"))
            status_cols[2].metric(tr("Positive Boxes"), total_positive)
            status_cols[3].metric(tr("Negative Boxes"), total_negative)

            if st.session_state["classifier_summary"] is not None:
                with st.expander(tr("Classifier summary"), expanded=False):
                    st.json(st.session_state["classifier_summary"])

            st.subheader(tr("Analysis frame range"))
            range_cols = st.columns(3)
            analysis_frame_start = int(
                range_cols[0].number_input(tr("Start frame"), min_value=0, max_value=max(metadata.frame_count - 1, 0), value=0, step=1, key="tracking_analysis_frame_start")
            )
            analysis_frame_end = int(
                range_cols[1].number_input(
                    tr("End frame"),
                    min_value=analysis_frame_start,
                    max_value=max(metadata.frame_count - 1, analysis_frame_start),
                    value=max(metadata.frame_count - 1, analysis_frame_start),
                    step=1,
                    key="tracking_analysis_frame_end",
                )
            )
            range_cols[2].caption(
                tr("Only frames {} to {} will be used for detection, tracking, speed analysis, and export.", analysis_frame_start, analysis_frame_end)
            )

            st.subheader(tr("Configure detection parameters"))
            det_cols = st.columns(4)
            threshold_method = det_cols[0].selectbox(tr("Threshold method"), ["otsu", "adaptive", "manual"], format_func=tr, key="tracking_threshold_method")
            manual_threshold = det_cols[1].slider(tr("Manual threshold"), 0, 255, 128, key="tracking_manual_threshold")
            min_area = det_cols[2].number_input(tr("Min area"), min_value=1.0, value=20.0, step=1.0, key="tracking_min_area")
            max_area = det_cols[3].number_input(tr("Max area"), min_value=2.0, value=5000.0, step=10.0, key="tracking_max_area")

            det_cols2 = st.columns(4)
            blur_kernel = det_cols2[0].slider(tr("Blur kernel"), 1, 31, 5, step=2, key="tracking_blur_kernel")
            bg_sub = det_cols2[1].checkbox(tr("Background subtraction"), value=True, key="tracking_bg_sub")
            min_circularity = det_cols2[2].slider(tr("Min circularity"), 0.0, 1.5, 0.05, 0.01, key="tracking_min_circularity")
            max_circularity = det_cols2[3].slider(tr("Max circularity"), 0.1, 2.0, 1.5, 0.01, key="tracking_max_circularity")

            det_cols3 = st.columns(4)
            min_aspect_ratio = det_cols3[0].number_input(tr("Min aspect ratio"), min_value=0.05, value=0.2, step=0.05, key="tracking_min_aspect_ratio")
            max_aspect_ratio = det_cols3[1].number_input(tr("Max aspect ratio"), min_value=0.1, value=5.0, step=0.1, key="tracking_max_aspect_ratio")
            min_confidence = det_cols3[2].slider(tr("Min confidence"), 0.0, 1.0, 0.2, 0.01, key="tracking_min_confidence")
            adaptive_block_size = det_cols3[3].slider(tr("Adaptive block size"), 3, 101, 31, step=2, key="tracking_adaptive_block_size")

            detection_config = DetectionConfig(
                threshold_method=threshold_method,
                manual_threshold=manual_threshold,
                adaptive_block_size=adaptive_block_size,
                adaptive_c=5,
                blur_kernel=blur_kernel,
                use_background_subtraction=bg_sub,
                background_blur_kernel=31,
                min_area=min_area,
                max_area=max_area,
                min_circularity=min_circularity,
                max_circularity=max_circularity,
                min_aspect_ratio=min_aspect_ratio,
                max_aspect_ratio=max_aspect_ratio,
                min_confidence=min_confidence,
            )

            if st.button(tr("Run detection"), type="primary", key="tracking_run_detection"):
                progress_bar = st.progress(0.0, text=tr("Running detection..."))

                def update_progress(current: int, total: int) -> None:
                    progress_bar.progress(min(current / max(total, 1), 1.0), text=tr("Running detection... {}/{} frames", current, total))

                try:
                    detections = run_detection(
                        video_source,
                        detection_config,
                        classifier=st.session_state["classifier"],
                        roi_box=st.session_state["roi_box"],
                        progress_callback=update_progress,
                        frame_start=analysis_frame_start,
                        frame_end=analysis_frame_end,
                    )
                    st.session_state["detections"] = detections
                    st.session_state["track_rows"] = pd.DataFrame()
                    st.session_state["track_meta"] = pd.DataFrame()
                    st.session_state["track_stats"] = pd.DataFrame()
                    st.session_state["speed_table"] = pd.DataFrame()
                    st.session_state["population_summary"] = pd.DataFrame()
                    progress_bar.empty()
                    st.success(tr("Detection complete: {} detections.", len(detections)))
                except Exception as exc:
                    progress_bar.empty()
                    st.error(tr("Detection failed: {}", tr(str(exc))))

            detections = st.session_state["detections"]
            if not detections.empty:
                frame_detections = detections[detections["frame"] == frame_index]
                with st.expander(tr("Detection review"), expanded=False):
                    st.image(
                        cv2.cvtColor(draw_detection_overlay(frame, frame_detections, roi_box=st.session_state["roi_box"]), cv2.COLOR_BGR2RGB),
                        caption=tr("Detection overlay"),
                        use_container_width=True,
                    )
                    st.dataframe(frame_detections.head(50), use_container_width=True)

            st.subheader(tr("Run tracking"))
            track_cols = st.columns(4)
            max_link_distance = track_cols[0].number_input(tr("Max linking distance (px)"), min_value=1.0, value=40.0, step=1.0, key="tracking_max_link_distance")
            max_frame_gap = track_cols[1].number_input(tr("Max frame gap"), min_value=0, value=3, step=1, key="tracking_max_frame_gap")
            min_track_length = track_cols[2].number_input(tr("Min track length"), min_value=2, value=5, step=1, key="tracking_min_track_length")
            low_conf_threshold = track_cols[3].slider(tr("Low-confidence track threshold"), 0.0, 1.0, 0.45, 0.01, key="tracking_low_conf_threshold")

            tracking_config = TrackingConfig(
                max_link_distance=max_link_distance,
                max_frame_gap=int(max_frame_gap),
                min_track_length=int(min_track_length),
                min_object_area=min_area,
                max_object_area=max_area,
                low_confidence_threshold=low_conf_threshold,
            )

            analysis_cols = st.columns(4)
            speed_window_frames = int(analysis_cols[0].number_input(tr("Speed window (frames)"), min_value=2, value=20, step=1, key="tracking_speed_window_frames"))
            motility_speed_threshold = analysis_cols[1].number_input(tr("Motility threshold (um/s)"), min_value=0.0, value=10.0, step=0.1, key="tracking_motility_speed_threshold")
            speed_bin_min = float(analysis_cols[2].number_input(tr("Speed bin lower (um/s)"), value=0.0, step=1.0, key="tracking_speed_bin_min"))
            speed_bin_width = float(analysis_cols[3].number_input(tr("Speed bin width (um/s)"), min_value=0.1, value=10.0, step=1.0, key="tracking_speed_bin_width"))
            analysis_cols2 = st.columns(2)
            speed_bin_max = float(
                analysis_cols2[0].number_input(
                    tr("Speed bin upper (um/s)"),
                    min_value=speed_bin_min + speed_bin_width,
                    value=50.0,
                    step=1.0,
                    key="tracking_speed_bin_max",
                )
            )
            analysis_cols2[1].caption(
                tr("Speed is measured in separate windows of 20 frames by default. Incomplete windows at the end are skipped.")
            )

            analysis_config = AnalysisConfig(
                active_speed_threshold_um_s=motility_speed_threshold,
                min_active_duration_s=0.0,
                active_mode="mean_speed",
                active_net_displacement_threshold_um_s=motility_speed_threshold,
                speed_window_frames=speed_window_frames,
                speed_bin_min_um_s=speed_bin_min,
                speed_bin_max_um_s=speed_bin_max,
                speed_bin_width_um_s=speed_bin_width,
                motility_speed_threshold_um_s=motility_speed_threshold,
            )

            if st.button(tr("Run tracking and motility analysis"), key="tracking_run_tracking"):
                if detections.empty:
                    st.error(tr("Run detection first."))
                else:
                    try:
                        track_rows, track_meta = run_tracking(detections, tracking_config)
                        calibration_obj = st.session_state["calibration"]
                        micron_per_pixel = calibration_obj.micron_per_pixel if calibration_obj else None
                        track_stats, speed_table, population_summary = compute_track_statistics(
                            track_rows,
                            fps=fps_value,
                            micron_per_pixel=micron_per_pixel,
                            analysis_config=analysis_config,
                            track_meta=track_meta,
                        )
                        st.session_state["track_rows"] = track_rows
                        st.session_state["track_meta"] = track_meta
                        st.session_state["track_stats"] = track_stats
                        st.session_state["speed_table"] = speed_table
                        st.session_state["population_summary"] = population_summary
                        st.success(
                            tr("Tracking complete: {} valid tracks, {} valid speed measurements.", track_stats['track_id'].nunique() if not track_stats.empty else 0, len(speed_table))
                        )
                    except Exception as exc:
                        st.error(tr("Tracking failed: {}", tr(str(exc))))

            track_rows = st.session_state["track_rows"]
            track_stats = st.session_state["track_stats"]
            population_summary = st.session_state["population_summary"]

            st.subheader(tr("Results"))
            if not track_rows.empty:
                speed_distribution = build_speed_distribution_table(
                    st.session_state["speed_table"],
                    speed_min=analysis_config.speed_bin_min_um_s,
                    speed_max=analysis_config.speed_bin_max_um_s,
                    bin_width=analysis_config.speed_bin_width_um_s,
                )
                motile_measurements = int(population_summary.loc[0, "motile_measurements"]) if not population_summary.empty else 0
                total_measurements = int(population_summary.loc[0, "total_speed_measurements"]) if not population_summary.empty else 0
                mean_speed = float(population_summary.loc[0, "mean_speed_um_s"]) if not population_summary.empty else float("nan")
                speed_variance = float(population_summary.loc[0, "speed_variance_um_s"]) if not population_summary.empty else float("nan")

                summary_cols = st.columns(3)
                summary_cols[0].metric(tr("Speed measurements"), total_measurements)
                summary_cols[1].metric(
                    tr("Motility ratio (%)"),
                    f"{population_summary.loc[0, 'motility_ratio_pct']:.2f}"
                    if not population_summary.empty and pd.notna(population_summary.loc[0, "motility_ratio_pct"])
                    else "N/A",
                )
                summary_cols[2].metric(
                    tr("Mean speed +/- variance (um/s)"),
                    f"{mean_speed:.2f} +/- {speed_variance:.2f}" if pd.notna(mean_speed) and pd.notna(speed_variance) else "N/A",
                )

                chart_cols = st.columns(2)
                with chart_cols[0]:
                    st.pyplot(create_speed_distribution_figure(speed_distribution), use_container_width=True)
                with chart_cols[1]:
                    st.pyplot(create_motility_ratio_figure(motile_measurements, total_measurements), use_container_width=True)

                st.subheader(tr("Filter By Mean Velocity"))
                if "mean_speed_um_s" not in track_stats or track_stats["mean_speed_um_s"].dropna().empty:
                    st.info(tr("Mean velocity filtering is available after calibration provides speeds in um/s."))
                else:
                    mean_speed_series = track_stats["mean_speed_um_s"].dropna()
                    default_filter_min = float(mean_speed_series.min())
                    default_filter_max = float(mean_speed_series.max())
                    filter_cols = st.columns(3)
                    mean_velocity_filter_min = float(
                        filter_cols[0].number_input(
                            tr("Mean velocity min (um/s)"),
                            min_value=default_filter_min,
                            max_value=default_filter_max,
                            value=default_filter_min,
                            step=0.1,
                            key="tracking_mean_velocity_filter_min",
                        )
                    )
                    mean_velocity_filter_max = float(
                        filter_cols[1].number_input(
                            tr("Mean velocity max (um/s)"),
                            min_value=mean_velocity_filter_min,
                            max_value=default_filter_max,
                            value=default_filter_max,
                            step=0.1,
                            key="tracking_mean_velocity_filter_max",
                        )
                    )
                    filter_cols[2].caption(
                        tr("Showing tracks whose mean velocity falls between {:.2f} and {:.2f} um/s.", mean_velocity_filter_min, mean_velocity_filter_max)
                    )

                    filtered_track_stats, filtered_track_rows, filtered_speed_table = filter_results_by_mean_speed(
                        track_stats,
                        track_rows,
                        st.session_state["speed_table"],
                        min_mean_speed_um_s=mean_velocity_filter_min,
                        max_mean_speed_um_s=mean_velocity_filter_max,
                    )
                    filtered_population_summary = compute_population_summary(
                        filtered_track_stats,
                        filtered_track_rows,
                        filtered_speed_table,
                        analysis_config,
                    )

                    if filtered_track_stats.empty:
                        st.warning(tr("No tracks fall within the selected mean velocity range."))
                    else:
                        filtered_summary_cols = st.columns(3)
                        filtered_summary_cols[0].metric(tr("Filtered tracks"), int(filtered_track_stats["track_id"].nunique()))
                        filtered_summary_cols[1].metric(tr("Filtered speed measurements"), int(len(filtered_speed_table)))
                        filtered_summary_cols[2].metric(
                            tr("Filtered mean speed (um/s)"),
                            f"{filtered_population_summary.loc[0, 'mean_speed_um_s']:.2f}"
                            if not filtered_population_summary.empty and pd.notna(filtered_population_summary.loc[0, "mean_speed_um_s"])
                            else "N/A",
                        )

                        with st.expander(tr("Filtered mean velocity results"), expanded=False):
                            st.image(
                                cv2.cvtColor(draw_track_overlay(frame, filtered_track_rows, frame_index, roi_box=st.session_state["roi_box"]), cv2.COLOR_BGR2RGB),
                                caption=tr("Filtered track overlay"),
                                use_container_width=True,
                            )
                            st.dataframe(filtered_track_stats, use_container_width=True)
                            st.dataframe(filtered_speed_table, use_container_width=True)
                            st.dataframe(filtered_population_summary, use_container_width=True)

                with st.expander(tr("Track overlay and detailed tables"), expanded=False):
                    st.image(
                        cv2.cvtColor(draw_track_overlay(frame, track_rows, frame_index, roi_box=st.session_state["roi_box"]), cv2.COLOR_BGR2RGB),
                        caption=tr("Track overlay"),
                        use_container_width=True,
                    )
                    st.dataframe(track_stats, use_container_width=True)
                    st.dataframe(st.session_state["speed_table"], use_container_width=True)
                    st.dataframe(population_summary, use_container_width=True)
            else:
                st.info(tr("No tracks available yet."))

            st.subheader(tr("Export results"))
            default_output_dir = str((Path(__file__).resolve().parents[1] / "outputs").resolve())
            output_dir = st.text_input(tr("Output base folder"), value=default_output_dir, key="tracking_output_dir")
            if st.button(tr("Export annotated video, CSV, and plots"), key="tracking_export"):
                if track_rows.empty or track_stats.empty:
                    st.error(tr("Run tracking first so there is something to export."))
                else:
                    calibration_obj = st.session_state["calibration"]
                    calibration_config = (
                        CalibrationConfig(
                            line_length_pixels=calibration_obj.line_length_pixels,
                            real_length_um=calibration_obj.real_length_um,
                            micron_per_pixel=calibration_obj.micron_per_pixel,
                        )
                        if calibration_obj
                        else CalibrationConfig()
                    )
                    parameters = serialize_parameters(
                        detection=detection_config,
                        tracking=tracking_config,
                        analysis=analysis_config,
                        calibration=calibration_config,
                        extra={
                            "fps_used": fps_value,
                            "roi_box": st.session_state["roi_box"],
                            "roi_frame_index": st.session_state["roi_frame_index"],
                            "calibration_frame_index": st.session_state["calibration_frame_index"],
                            "positive_boxes_by_frame": st.session_state["positive_boxes_by_frame"],
                            "negative_boxes_by_frame": st.session_state["negative_boxes_by_frame"],
                            "classifier_summary": st.session_state["classifier_summary"],
                        },
                    )
                    try:
                        export_paths = export_results(
                            video_source=video_source,
                            fps=fps_value,
                            micron_per_pixel=calibration_obj.micron_per_pixel if calibration_obj else None,
                            calibration_metadata=calibration_obj.to_dict() if calibration_obj else {},
                            analysis_parameters=parameters,
                            detections=detections,
                            track_rows=track_rows,
                            track_stats=track_stats,
                            population_summary=population_summary,
                            speed_table=st.session_state["speed_table"],
                            roi_box=st.session_state["roi_box"],
                            output_dir=output_dir,
                            frame_start=analysis_frame_start,
                            frame_end=analysis_frame_end,
                            speed_bin_min_um_s=analysis_config.speed_bin_min_um_s,
                            speed_bin_max_um_s=analysis_config.speed_bin_max_um_s,
                            speed_bin_width_um_s=analysis_config.speed_bin_width_um_s,
                        )
                        st.session_state["export_paths"] = export_paths
                        st.success(tr("Results exported to {}", export_paths['output_dir']))
                    except Exception as exc:
                        st.error(tr("Export failed: {}", tr(str(exc))))

    if st.session_state["export_paths"] is not None:
        with st.expander(tr("Exported file paths"), expanded=False):
            st.json(st.session_state["export_paths"])


def render_msd_annotation_panel(
    *,
    condition: str,
    frame_index: int,
    frame,
    current_canvas_json,
    canvas_scale_x: float,
    canvas_scale_y: float,
    video_source,
) -> None:
    prefix = msd_prefix(condition)
    annotation_mode = st.session_state[f"{prefix}annotation_mode"]
    current_positive = st.session_state[f"{prefix}positive_boxes_by_frame"].get(frame_index, [])
    current_negative = st.session_state[f"{prefix}negative_boxes_by_frame"].get(frame_index, [])
    total_positive = sum(len(boxes) for boxes in st.session_state[f"{prefix}positive_boxes_by_frame"].values())
    total_negative = sum(len(boxes) for boxes in st.session_state[f"{prefix}negative_boxes_by_frame"].values())
    label = tr(MSD_CONDITIONS[condition])

    if annotation_mode == "calibration":
        st.subheader(tr("{}: calibration", label))
        calibration_cols = st.columns([1, 1, 2])
        with calibration_cols[0]:
            real_length_um = st.number_input(
                tr("Real-world line length (um)"),
                min_value=0.01,
                value=10.0,
                step=0.1,
                key=f"{prefix}real_length_um",
            )
        with calibration_cols[1]:
            if st.button(tr("Save calibration from frame"), key=f"{prefix}save_calibration"):
                parsed_lines = parse_mode_lines_from_json(current_canvas_json, canvas_scale_x, canvas_scale_y)
                if not parsed_lines:
                    st.error(tr("Draw a calibration line on the current frame first."))
                else:
                    line = parsed_lines[-1]
                    st.session_state[f"{prefix}calibration"] = compute_calibration(line[0], line[1], real_length_um)
                    st.session_state[f"{prefix}calibration_frame_index"] = frame_index
                    clear_msd_canvas_drawings(prefix, "calibration", frame_index)
                    bump_msd_canvas_revision(prefix)
                    reset_msd_results_state()
                    st.success(tr("Calibration saved for this condition."))
        with calibration_cols[2]:
            calibration = st.session_state[f"{prefix}calibration"]
            if calibration is not None:
                st.caption(
                    tr("Saved calibration: {:.6f} um/px, real length {:.2f} um, frame {}", calibration.micron_per_pixel, calibration.real_length_um, st.session_state[f'{prefix}calibration_frame_index'])
                )
            else:
                st.caption(tr("No calibration saved yet."))

    elif annotation_mode == "roi":
        st.subheader(tr("{}: ROI", label))
        roi_cols = st.columns([1, 1, 2])
        with roi_cols[0]:
            if st.button(tr("Save ROI from frame"), key=f"{prefix}save_roi"):
                parsed_boxes = parse_mode_rectangles_from_json(current_canvas_json, frame.shape, canvas_scale_x, canvas_scale_y)
                if not parsed_boxes:
                    st.error(tr("Draw an ROI rectangle on the current frame first."))
                else:
                    st.session_state[f"{prefix}roi_box"] = parsed_boxes[-1]
                    st.session_state[f"{prefix}roi_frame_index"] = frame_index
                    clear_msd_canvas_drawings(prefix, "roi", frame_index)
                    bump_msd_canvas_revision(prefix)
                    reset_msd_results_state()
                    st.success(tr("ROI saved for this condition."))
        with roi_cols[1]:
            if st.button(tr("Clear ROI"), key=f"{prefix}clear_roi"):
                st.session_state[f"{prefix}roi_box"] = None
                st.session_state[f"{prefix}roi_frame_index"] = None
                clear_msd_canvas_drawings(prefix, "roi")
                bump_msd_canvas_revision(prefix)
                reset_msd_results_state()
                st.success(tr("ROI cleared."))
        with roi_cols[2]:
            if st.session_state[f"{prefix}roi_box"] is not None:
                x, y, w, h = st.session_state[f"{prefix}roi_box"]
                st.caption(tr("Saved ROI: x={}, y={}, width={}, height={}, frame {}", x, y, w, h, st.session_state[f'{prefix}roi_frame_index']))
            else:
                st.caption(tr("No ROI saved yet."))

    elif annotation_mode == "positive":
        st.subheader(tr("{}: positive tracer examples", label))
        sample_cols = st.columns(4)
        with sample_cols[0]:
            st.caption(tr("Current frame positive boxes: {}", len(current_positive)))
            if st.button(tr("Clear current positive"), key=f"{prefix}clear_positive_current"):
                st.session_state[f"{prefix}positive_boxes_by_frame"][frame_index] = []
                st.session_state[f"{prefix}classifier"] = None
                st.session_state[f"{prefix}classifier_summary"] = None
                clear_msd_canvas_drawings(prefix, "positive", frame_index)
                bump_msd_canvas_revision(prefix)
                reset_msd_results_state()
        with sample_cols[1]:
            st.caption(tr("All positive boxes: {}", total_positive))
            if st.button(tr("Clear all positive"), key=f"{prefix}clear_positive_all"):
                st.session_state[f"{prefix}positive_boxes_by_frame"] = {}
                st.session_state[f"{prefix}classifier"] = None
                st.session_state[f"{prefix}classifier_summary"] = None
                clear_msd_canvas_drawings(prefix, "positive")
                bump_msd_canvas_revision(prefix)
                reset_msd_results_state()
        with sample_cols[2]:
            st.caption(tr("Draw orange boxes around diffraction-limited tracer particles."))
        with sample_cols[3]:
            if st.button(tr("Estimate tracer model"), key=f"{prefix}fit_classifier_positive"):
                try:
                    classifier = InteractiveClassifier()
                    labeled_samples = collect_labeled_samples(
                        video_source,
                        st.session_state[f"{prefix}positive_boxes_by_frame"],
                        st.session_state[f"{prefix}negative_boxes_by_frame"],
                    )
                    summary = classifier.fit_from_labeled_frames(labeled_samples)
                    st.session_state[f"{prefix}classifier"] = classifier
                    st.session_state[f"{prefix}classifier_summary"] = summary
                    reset_msd_results_state()
                    st.success(tr("Tracer classifier updated from current annotations."))
                except Exception as exc:
                    st.error(tr(str(exc)))

    elif annotation_mode == "negative":
        st.subheader(tr("{}: negative examples", label))
        sample_cols = st.columns(4)
        with sample_cols[0]:
            st.caption(tr("Current frame negative boxes: {}", len(current_negative)))
            if st.button(tr("Clear current negative"), key=f"{prefix}clear_negative_current"):
                st.session_state[f"{prefix}negative_boxes_by_frame"][frame_index] = []
                st.session_state[f"{prefix}classifier"] = None
                st.session_state[f"{prefix}classifier_summary"] = None
                clear_msd_canvas_drawings(prefix, "negative", frame_index)
                bump_msd_canvas_revision(prefix)
                reset_msd_results_state()
        with sample_cols[1]:
            st.caption(tr("All negative boxes: {}", total_negative))
            if st.button(tr("Clear all negative"), key=f"{prefix}clear_negative_all"):
                st.session_state[f"{prefix}negative_boxes_by_frame"] = {}
                st.session_state[f"{prefix}classifier"] = None
                st.session_state[f"{prefix}classifier_summary"] = None
                clear_msd_canvas_drawings(prefix, "negative")
                bump_msd_canvas_revision(prefix)
                reset_msd_results_state()
        with sample_cols[2]:
            st.caption(tr("Use red boxes for algae, aggregates, debris, and artifacts."))
        with sample_cols[3]:
            if st.button(tr("Estimate tracer model"), key=f"{prefix}fit_classifier_negative"):
                try:
                    classifier = InteractiveClassifier()
                    labeled_samples = collect_labeled_samples(
                        video_source,
                        st.session_state[f"{prefix}positive_boxes_by_frame"],
                        st.session_state[f"{prefix}negative_boxes_by_frame"],
                    )
                    summary = classifier.fit_from_labeled_frames(labeled_samples)
                    st.session_state[f"{prefix}classifier"] = classifier
                    st.session_state[f"{prefix}classifier_summary"] = summary
                    reset_msd_results_state()
                    st.success(tr("Tracer classifier updated from current annotations."))
                except Exception as exc:
                    st.error(tr(str(exc)))

    else:
        st.subheader(tr("{}: inspect", label))
        status_cols = st.columns(4)
        status_cols[0].metric(tr("Calibration"), tr("Saved") if st.session_state[f"{prefix}calibration"] is not None else tr("Missing"))
        status_cols[1].metric(tr("ROI"), tr("Saved") if st.session_state[f"{prefix}roi_box"] is not None else tr("Off"))
        status_cols[2].metric(tr("Positive Boxes"), total_positive)
        status_cols[3].metric(tr("Negative Boxes"), total_negative)
        if st.session_state[f"{prefix}classifier_summary"] is not None:
            with st.expander(tr("Classifier summary"), expanded=False):
                st.json(st.session_state[f"{prefix}classifier_summary"])


def run_msd_condition_analysis(
    *,
    condition: str,
    detection_config: DetectionConfig,
    tracking_config: TrackingConfig,
    msd_config: MSDConfig,
    representative_frame_index: int,
    fps_value: float,
    micron_per_pixel: Optional[float],
) -> Dict[str, object]:
    prefix = msd_prefix(condition)
    video_source = st.session_state[f"{prefix}video_source"]
    classifier = st.session_state[f"{prefix}classifier"]
    roi_box = st.session_state[f"{prefix}roi_box"]
    detections = run_detection(
        video_source,
        detection_config,
        classifier=classifier,
        roi_box=roi_box,
    )
    track_rows, track_meta = run_tracking(detections, tracking_config)
    per_track_msd = compute_per_track_msd(
        track_rows=track_rows,
        fps=fps_value,
        micron_per_pixel=micron_per_pixel,
        max_lag_s=msd_config.max_lag_s,
        min_track_length=msd_config.min_track_length,
        min_displacement_pairs=1,
        include_interpolated=msd_config.include_interpolated,
        drift_correction=msd_config.drift_correction,
        override_duration_limit=msd_config.override_duration_limit,
    )
    msd_summary = summarize_msd(
        per_track_msd=per_track_msd,
        min_displacement_pairs=msd_config.min_displacement_pairs,
    )
    speed_observations = compute_speed_observations(
        track_rows=track_rows,
        fps=fps_value,
        micron_per_pixel=micron_per_pixel,
        min_track_length=msd_config.min_track_length,
        include_interpolated=msd_config.include_interpolated,
        drift_correction=msd_config.drift_correction,
    )

    representative_frame = video_source.get_frame(representative_frame_index)
    representative_detections = detections[detections["frame"] == representative_frame_index]
    representative_image = draw_detection_overlay(representative_frame, representative_detections, roi_box=roi_box)
    return {
        "detections": detections,
        "track_rows": track_rows,
        "track_meta": track_meta,
        "per_track_msd": per_track_msd,
        "msd_summary": msd_summary,
        "speed_observations": speed_observations,
        "representative_image": representative_image,
        "frame_shape": representative_frame.shape[:2],
    }


def render_single_video_msd_workspace() -> None:
    st.subheader(tr("Single-video MSD"))
    st.write(tr("Load one microscopy video, run particle detection and tracking, then read out MSD curves and data tables directly."))

    uploaded_file = st.file_uploader(
        tr("MSD video"),
        type=["mp4", "avi", "mov", "tif", "tiff"],
        key="msd_single_uploader",
    )
    load_msd_video(uploaded_file, "single")

    prefix = msd_prefix("single")
    video_source = st.session_state[f"{prefix}video_source"]
    if video_source is None:
        st.info(tr("Load one microscopy video or TIFF stack to begin single-video MSD analysis."))
        return

    metadata = video_source.metadata
    default_fps = float(metadata.fps if metadata.fps_reliable and metadata.fps > 0 else st.session_state["msd_single_fps_value"])

    setup_cols = st.columns(4)
    fps_value = setup_cols[0].number_input(tr("FPS"), min_value=0.1, value=default_fps, step=0.1, key="msd_single_fps_input")
    st.session_state["msd_single_fps_value"] = fps_value
    micron_per_pixel_input = setup_cols[1].number_input(
        tr("Micron per pixel"),
        min_value=0.0,
        value=0.0,
        step=0.01,
        key="msd_single_micron_per_pixel",
        help=tr("Leave as 0 to report MSD in pixel units."),
    )
    representative_frame_index = setup_cols[2].slider(
        tr("Representative frame"),
        0,
        max(metadata.frame_count - 1, 0),
        int(st.session_state["msd_single_representative_frame"]),
        1,
        key="msd_single_representative_slider",
    )
    st.session_state["msd_single_representative_frame"] = representative_frame_index
    setup_cols[3].metric(tr("Duration"), f"{metadata.frame_count / fps_value:.2f} s")

    if not metadata.fps_reliable:
        st.warning(tr("Video FPS metadata was unreliable. Please confirm the manual FPS value before running MSD."))

    metric_cols = st.columns(4)
    metric_cols[0].metric(tr("Frames"), metadata.frame_count)
    metric_cols[1].metric(tr("Width"), metadata.width)
    metric_cols[2].metric(tr("Height"), metadata.height)
    metric_cols[3].metric(tr("Unit"), "um^2" if micron_per_pixel_input > 0 else "px^2")

    frame = video_source.get_frame(representative_frame_index)
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=tr("Representative frame"), use_container_width=True)

    with st.expander(tr("Optional ROI and analysis parameters"), expanded=True):
        roi_enabled = st.checkbox(tr("Restrict analysis to ROI"), value=False, key="msd_single_roi_enabled")
        roi_box = None
        if roi_enabled:
            roi_cols = st.columns(4)
            roi_x = roi_cols[0].number_input(tr("ROI x"), min_value=0, max_value=max(metadata.width - 1, 0), value=0, step=1, key="msd_single_roi_x")
            roi_y = roi_cols[1].number_input(tr("ROI y"), min_value=0, max_value=max(metadata.height - 1, 0), value=0, step=1, key="msd_single_roi_y")
            roi_w = roi_cols[2].number_input(tr("ROI width"), min_value=1, max_value=max(metadata.width, 1), value=max(metadata.width, 1), step=1, key="msd_single_roi_w")
            roi_h = roi_cols[3].number_input(tr("ROI height"), min_value=1, max_value=max(metadata.height, 1), value=max(metadata.height, 1), step=1, key="msd_single_roi_h")
            roi_box = (
                int(roi_x),
                int(roi_y),
                int(min(roi_w, metadata.width - roi_x)),
                int(min(roi_h, metadata.height - roi_y)),
            )

        det_cols = st.columns(4)
        threshold_method = det_cols[0].selectbox(tr("Threshold method"), ["otsu", "adaptive", "manual"], format_func=tr, key="msd_single_threshold_method")
        manual_threshold = det_cols[1].slider(tr("Manual threshold"), 0, 255, 128, key="msd_single_manual_threshold")
        min_area = det_cols[2].number_input(tr("Min particle area"), min_value=1.0, value=5.0, step=1.0, key="msd_single_min_area")
        max_area = det_cols[3].number_input(tr("Max particle area"), min_value=2.0, value=400.0, step=1.0, key="msd_single_max_area")

        det_cols2 = st.columns(4)
        blur_kernel = det_cols2[0].slider(tr("Blur kernel"), 1, 31, 3, step=2, key="msd_single_blur_kernel")
        bg_sub = det_cols2[1].checkbox(tr("Background subtraction"), value=True, key="msd_single_bg_sub")
        min_circularity = det_cols2[2].slider(tr("Min circularity"), 0.0, 1.5, 0.0, 0.01, key="msd_single_min_circularity")
        max_circularity = det_cols2[3].slider(tr("Max circularity"), 0.1, 2.0, 1.6, 0.01, key="msd_single_max_circularity")

        det_cols3 = st.columns(4)
        min_aspect_ratio = det_cols3[0].number_input(tr("Min aspect ratio"), min_value=0.05, value=0.3, step=0.05, key="msd_single_min_aspect_ratio")
        max_aspect_ratio = det_cols3[1].number_input(tr("Max aspect ratio"), min_value=0.1, value=3.0, step=0.1, key="msd_single_max_aspect_ratio")
        min_confidence = det_cols3[2].slider(tr("Min confidence"), 0.0, 1.0, 0.15, 0.01, key="msd_single_min_confidence")
        adaptive_block_size = det_cols3[3].slider(tr("Adaptive block size"), 3, 101, 21, step=2, key="msd_single_adaptive_block_size")

        tracking_cols = st.columns(4)
        max_link_distance = tracking_cols[0].number_input(tr("Max linking distance (px)"), min_value=1.0, value=25.0, step=1.0, key="msd_single_max_link_distance")
        max_frame_gap = tracking_cols[1].number_input(tr("Max frame gap"), min_value=0, value=2, step=1, key="msd_single_max_frame_gap")
        min_track_length = tracking_cols[2].number_input(tr("Min accepted track length"), min_value=2, value=5, step=1, key="msd_single_min_track_length")
        low_conf_threshold = tracking_cols[3].slider(tr("Low-confidence threshold"), 0.0, 1.0, 0.4, 0.01, key="msd_single_low_conf_threshold")

        msd_cols = st.columns(4)
        max_lag_s = msd_cols[0].number_input(tr("Maximum lag time (s)"), min_value=0.01, value=1.0, step=0.1, key="msd_single_max_lag_s")
        min_displacement_pairs = msd_cols[1].number_input(tr("Minimum displacement pairs per lag"), min_value=1, value=3, step=1, key="msd_single_min_displacement_pairs")
        error_display = msd_cols[2].selectbox(tr("Error display"), ["SEM", "SD"], format_func=tr, key="msd_single_error_display")
        max_trajectories_display = msd_cols[3].number_input(tr("Maximum trajectories displayed"), min_value=1, value=100, step=1, key="msd_single_max_trajectories_display")

        msd_cols2 = st.columns(3)
        include_interpolated = msd_cols2[0].checkbox(tr("Include interpolated rows"), value=False, key="msd_single_include_interpolated")
        drift_correction = msd_cols2[1].checkbox(tr("Drift correction"), value=False, key="msd_single_drift_correction")
        override_duration_limit = msd_cols2[2].checkbox(tr("Override one-quarter duration lag cap"), value=False, key="msd_single_override_duration_limit")

    detection_config = DetectionConfig(
        threshold_method=threshold_method,
        manual_threshold=manual_threshold,
        adaptive_block_size=adaptive_block_size,
        adaptive_c=5,
        blur_kernel=blur_kernel,
        use_background_subtraction=bg_sub,
        background_blur_kernel=31,
        min_area=min_area,
        max_area=max_area,
        min_circularity=min_circularity,
        max_circularity=max_circularity,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_confidence=min_confidence,
    )
    tracking_config = TrackingConfig(
        max_link_distance=max_link_distance,
        max_frame_gap=int(max_frame_gap),
        min_track_length=int(min_track_length),
        min_object_area=min_area,
        max_object_area=max_area,
        low_confidence_threshold=low_conf_threshold,
    )
    msd_config = MSDConfig(
        max_lag_s=max_lag_s,
        min_track_length=int(min_track_length),
        min_displacement_pairs=int(min_displacement_pairs),
        include_interpolated=include_interpolated,
        drift_correction=drift_correction,
        override_duration_limit=override_duration_limit,
        error_display=error_display,
        max_trajectories_display=int(max_trajectories_display),
    )

    if st.button(tr("Run MSD from this video"), type="primary", key="msd_single_run_analysis"):
        try:
            progress = st.progress(0.0, text=tr("Detecting particles"))

            def update_progress(done: int, total: int) -> None:
                progress.progress(done / max(total, 1), text=tr("Detecting particles {}/{}", done, total))

            detections = run_detection(video_source, detection_config, roi_box=roi_box, progress_callback=update_progress)
            progress.progress(1.0, text=tr("Tracking particles"))
            track_rows, _ = run_tracking(detections, tracking_config)
            micron_per_pixel = float(micron_per_pixel_input) if micron_per_pixel_input > 0 else None
            per_track_msd = compute_per_track_msd(
                track_rows=track_rows,
                fps=fps_value,
                micron_per_pixel=micron_per_pixel,
                max_lag_s=msd_config.max_lag_s,
                min_track_length=msd_config.min_track_length,
                min_displacement_pairs=1,
                include_interpolated=msd_config.include_interpolated,
                drift_correction=msd_config.drift_correction,
                override_duration_limit=msd_config.override_duration_limit,
            )
            msd_summary = summarize_msd(per_track_msd, min_displacement_pairs=msd_config.min_displacement_pairs)
            speed_observations = compute_speed_observations(
                track_rows=track_rows,
                fps=fps_value,
                micron_per_pixel=micron_per_pixel,
                min_track_length=msd_config.min_track_length,
                include_interpolated=msd_config.include_interpolated,
                drift_correction=msd_config.drift_correction,
            )
            representative_frame = video_source.get_frame(representative_frame_index)
            representative_detections = detections[detections["frame"] == representative_frame_index]
            representative_image = draw_detection_overlay(representative_frame, representative_detections, roi_box=roi_box)

            st.session_state["single_msd_detections"] = detections
            st.session_state["single_msd_track_rows"] = track_rows
            st.session_state["single_msd_per_track_msd"] = per_track_msd
            st.session_state["single_msd_summary"] = msd_summary
            st.session_state["single_msd_speed_observations"] = speed_observations
            st.session_state["single_msd_representative_image"] = representative_image
            st.session_state["single_msd_frame_shape"] = representative_frame.shape[:2]
            st.session_state["single_msd_parameters"] = {
                "fps": fps_value,
                "micron_per_pixel": micron_per_pixel,
                "roi_box": roi_box,
                "representative_frame": int(representative_frame_index),
                "detection": detection_config.to_dict(),
                "tracking": tracking_config.to_dict(),
                "msd": msd_config.to_dict(),
            }
            st.session_state["single_msd_results_ready"] = True
            progress.empty()
            st.success(tr("Single-video MSD analysis complete."))
        except Exception as exc:
            reset_single_msd_results_state()
            st.error(tr("Single-video MSD analysis failed: {}", tr(str(exc))))

    if not st.session_state["single_msd_results_ready"]:
        return

    st.subheader(tr("MSD readout"))
    result_cols = st.columns(4)
    track_rows = st.session_state["single_msd_track_rows"]
    result_cols[0].metric(tr("Detections"), len(st.session_state["single_msd_detections"]))
    result_cols[1].metric(tr("Tracks"), int(track_rows["track_id"].nunique()) if not track_rows.empty else 0)
    result_cols[2].metric(tr("MSD lag rows"), len(st.session_state["single_msd_summary"]))
    result_cols[3].metric(tr("Per-track MSD rows"), len(st.session_state["single_msd_per_track_msd"]))

    image_cols = st.columns(2)
    image_cols[0].image(
        cv2.cvtColor(st.session_state["single_msd_representative_image"], cv2.COLOR_BGR2RGB),
        caption=tr("Detected particles"),
        use_container_width=True,
    )
    trajectory_image = render_trajectory_overlay(
        st.session_state["single_msd_representative_image"],
        st.session_state["single_msd_track_rows"],
        int(min_track_length),
        int(max_trajectories_display),
    )
    image_cols[1].image(cv2.cvtColor(trajectory_image, cv2.COLOR_BGR2RGB), caption=tr("Trajectories"), use_container_width=True)

    st.pyplot(create_msd_summary_figure(st.session_state["single_msd_summary"], error_display), use_container_width=True)

    table_tabs = st.tabs([tr("MSD summary"), tr("Per-track MSD"), tr("Tracks"), tr("Detections"), tr("Speed observations")])
    table_tabs[0].dataframe(st.session_state["single_msd_summary"], use_container_width=True)
    table_tabs[1].dataframe(st.session_state["single_msd_per_track_msd"], use_container_width=True)
    table_tabs[2].dataframe(st.session_state["single_msd_track_rows"], use_container_width=True)
    table_tabs[3].dataframe(st.session_state["single_msd_detections"], use_container_width=True)
    table_tabs[4].dataframe(st.session_state["single_msd_speed_observations"], use_container_width=True)

    download_cols = st.columns(3)
    download_cols[0].download_button(
        tr("Download MSD summary CSV"),
        st.session_state["single_msd_summary"].to_csv(index=False).encode("utf-8"),
        file_name="msd_summary.csv",
        mime="text/csv",
        key="msd_single_download_summary",
    )
    download_cols[1].download_button(
        tr("Download per-track MSD CSV"),
        st.session_state["single_msd_per_track_msd"].to_csv(index=False).encode("utf-8"),
        file_name="per_track_msd.csv",
        mime="text/csv",
        key="msd_single_download_per_track",
    )
    download_cols[2].download_button(
        tr("Download tracks CSV"),
        st.session_state["single_msd_track_rows"].to_csv(index=False).encode("utf-8"),
        file_name="tracks.csv",
        mime="text/csv",
        key="msd_single_download_tracks",
    )

    st.subheader(tr("Export single-video MSD files"))
    default_output_dir = str((Path(__file__).resolve().parents[1] / "outputs").resolve())
    output_dir = st.text_input(tr("Output base folder"), value=default_output_dir, key="msd_single_output_dir")
    if st.button(tr("Export single-video MSD files"), key="msd_single_export"):
        try:
            export_paths = export_single_msd_results(
                output_dir=output_dir,
                source_name=video_source.metadata.source_name,
                detections=st.session_state["single_msd_detections"],
                track_rows=st.session_state["single_msd_track_rows"],
                per_track_msd=st.session_state["single_msd_per_track_msd"],
                msd_summary=st.session_state["single_msd_summary"],
                speed_observations=st.session_state["single_msd_speed_observations"],
                msd_parameters=st.session_state["single_msd_parameters"],
                representative_image=st.session_state["single_msd_representative_image"],
                min_track_length=int(min_track_length),
                max_tracks=int(max_trajectories_display),
                error_display=error_display,
            )
            st.session_state["single_msd_export_paths"] = export_paths
            st.success(tr("Single-video MSD results exported to {}", export_paths['output_dir']))
        except Exception as exc:
            st.error(tr("Single-video MSD export failed: {}", tr(str(exc))))

    if st.session_state["single_msd_export_paths"] is not None:
        with st.expander(tr("Exported single-video MSD file paths"), expanded=False):
            st.json(st.session_state["single_msd_export_paths"])


def render_msd_workspace() -> None:
    st.subheader(tr("Tracer-particle MSD"))
    st.write(
        tr("Measure tracer motion in one video or compare an active algae sample with a static control.")
    )
    st.caption(tr("Detection, tracking, and MSD calculations run when you start an analysis. You can export the results separately."))

    msd_mode = st.radio(
        tr("MSD mode"),
        ["Single video readout", "Active/static comparison"],
        format_func=tr,
        horizontal=True,
        key="msd_mode",
        label_visibility="collapsed",
    )
    if msd_mode == "Single video readout":
        render_single_video_msd_workspace()
        return

    shared = st.checkbox(
        tr("Share FPS and calibration between both videos"),
        value=st.session_state["msd_shared_fps_calibration"],
        key="msd_shared_fps_calibration",
    )

    upload_cols = st.columns(2)
    with upload_cols[0]:
        active_file = st.file_uploader(tr("Active algae condition video"), type=["mp4", "avi", "mov", "tif", "tiff"], key="msd_active_uploader")
        load_msd_video(active_file, "active")
    with upload_cols[1]:
        static_file = st.file_uploader(tr("Static/no-algae control video"), type=["mp4", "avi", "mov", "tif", "tiff"], key="msd_static_uploader")
        load_msd_video(static_file, "static")

    active_source = st.session_state["msd_active_video_source"]
    static_source = st.session_state["msd_static_video_source"]
    if active_source is None or static_source is None:
        st.info(tr("Load both condition videos to configure tracer-particle MSD analysis."))
        return

    fps_cols = st.columns(2)
    active_default_fps = float(active_source.metadata.fps if active_source.metadata.fps_reliable and active_source.metadata.fps > 0 else st.session_state["msd_active_fps_value"])
    active_fps = fps_cols[0].number_input(tr("Active FPS"), min_value=0.1, value=active_default_fps, step=0.1, key="msd_active_fps_input")
    st.session_state["msd_active_fps_value"] = active_fps
    if shared:
        static_fps = active_fps
        fps_cols[1].caption(tr("Static FPS shared from active: {:.2f}", static_fps))
    else:
        static_default_fps = float(static_source.metadata.fps if static_source.metadata.fps_reliable and static_source.metadata.fps > 0 else st.session_state["msd_static_fps_value"])
        static_fps = fps_cols[1].number_input(tr("Static FPS"), min_value=0.1, value=static_default_fps, step=0.1, key="msd_static_fps_input")
        st.session_state["msd_static_fps_value"] = static_fps

    st.markdown(tr("**Condition editor**"))
    edit_condition = st.radio(
        tr("Choose which condition to inspect and annotate"),
        options=list(MSD_CONDITIONS.keys()),
        format_func=lambda value: tr(MSD_CONDITIONS[value]),
        horizontal=True,
        key="msd_edit_condition",
        label_visibility="collapsed",
    )

    prefix = msd_prefix(edit_condition)
    video_source = st.session_state[f"{prefix}video_source"]
    metadata = video_source.metadata
    representative_key = f"msd_{edit_condition}_representative_frame"

    frame_cols = st.columns(2)
    frame_index = frame_cols[0].slider(
        tr("Frame navigation"),
        0,
        max(metadata.frame_count - 1, 0),
        0,
        1,
        key=f"{prefix}frame_index",
    )
    representative_frame_index = frame_cols[1].slider(
        tr("Representative frame"),
        0,
        max(metadata.frame_count - 1, 0),
        int(st.session_state[representative_key]),
        1,
        key=f"{prefix}representative_slider",
    )
    st.session_state[representative_key] = representative_frame_index
    frame = video_source.get_frame(frame_index)

    if edit_condition == "active" and not active_source.metadata.fps_reliable:
        st.warning(tr("Active video FPS metadata was unreliable. Please confirm the manual FPS value."))
    if edit_condition == "static" and not static_source.metadata.fps_reliable and not shared:
        st.warning(tr("Static video FPS metadata was unreliable. Please confirm the manual FPS value."))

    info_cols = st.columns(5)
    info_cols[0].metric(tr("Frames"), metadata.frame_count)
    info_cols[1].metric(tr("FPS"), f"{(active_fps if edit_condition == 'active' else static_fps):.2f}")
    info_cols[2].metric(tr("Duration"), f"{metadata.frame_count / (active_fps if edit_condition == 'active' else static_fps):.2f} s")
    info_cols[3].metric(tr("Width"), metadata.width)
    info_cols[4].metric(tr("Height"), metadata.height)

    toolbar_cols = st.columns(5)
    if toolbar_cols[0].button(tr("Inspect"), key=f"{prefix}mode_inspect"):
        set_msd_annotation_mode(prefix, "inspect")
    if toolbar_cols[1].button(tr("Set fps and calibration"), key=f"{prefix}mode_calibration"):
        set_msd_annotation_mode(prefix, "calibration")
    if toolbar_cols[2].button(tr("Select ROI"), key=f"{prefix}mode_roi"):
        set_msd_annotation_mode(prefix, "roi")
    if toolbar_cols[3].button(tr("Select positive"), key=f"{prefix}mode_positive"):
        set_msd_annotation_mode(prefix, "positive")
    if toolbar_cols[4].button(tr("Select negative"), key=f"{prefix}mode_negative"):
        set_msd_annotation_mode(prefix, "negative")

    annotation_mode = st.session_state[f"{prefix}annotation_mode"]
    drawing_mode, stroke_color, mode_message = mode_config(annotation_mode)
    st.caption(tr("Editing `{}` in mode `{}`", tr(MSD_CONDITIONS[edit_condition]), tr(str(annotation_mode))))
    st.caption(tr(mode_message))

    background_frame = overlay_msd_annotations(prefix, frame, frame_index, exclude_mode=annotation_mode if annotation_mode != "inspect" else None)
    canvas_image, canvas_scale_x, canvas_scale_y = scale_frame_for_canvas(background_frame)
    active_canvas_state_key = canvas_state_key(annotation_mode, frame_index)
    component_canvas_key = f"{prefix}canvas_{frame_index}_{annotation_mode}_{st.session_state[f'{prefix}canvas_revision']}"
    should_seed_canvas = st.session_state.get(f"{prefix}last_canvas_seed_key") != component_canvas_key
    initial_drawing = None
    if should_seed_canvas:
        initial_drawing = st.session_state[f"{prefix}canvas_drawings"].get(active_canvas_state_key)
        if initial_drawing is None:
            initial_drawing = build_msd_mode_initial_drawing(prefix, annotation_mode, frame_index, canvas_scale_x, canvas_scale_y)
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=3 if annotation_mode == "calibration" else 2,
        stroke_color=stroke_color,
        background_image=canvas_image,
        update_streamlit=True,
        height=canvas_image.height,
        width=canvas_image.width,
        drawing_mode=drawing_mode,
        initial_drawing=initial_drawing,
        key=component_canvas_key,
    )
    st.session_state[f"{prefix}last_canvas_seed_key"] = component_canvas_key
    if annotation_mode != "inspect" and canvas_result.json_data is not None:
        st.session_state[f"{prefix}canvas_drawings"][active_canvas_state_key] = canvas_result.json_data

    current_canvas_json = canvas_result.json_data or st.session_state[f"{prefix}canvas_drawings"].get(active_canvas_state_key)
    if annotation_mode == "positive":
        parsed_positive = parse_mode_rectangles_from_json(current_canvas_json, frame.shape, canvas_scale_x, canvas_scale_y)
        if parsed_positive is not None:
            st.session_state[f"{prefix}positive_boxes_by_frame"][frame_index] = parsed_positive
    elif annotation_mode == "negative":
        parsed_negative = parse_mode_rectangles_from_json(current_canvas_json, frame.shape, canvas_scale_x, canvas_scale_y)
        if parsed_negative is not None:
            st.session_state[f"{prefix}negative_boxes_by_frame"][frame_index] = parsed_negative

    panel = st.container(border=True)
    with panel:
        render_msd_annotation_panel(
            condition=edit_condition,
            frame_index=frame_index,
            frame=frame,
            current_canvas_json=current_canvas_json,
            canvas_scale_x=canvas_scale_x,
            canvas_scale_y=canvas_scale_y,
            video_source=video_source,
        )

    st.subheader(tr("Tracer detection, tracking, and MSD parameters"))
    det_cols = st.columns(4)
    threshold_method = det_cols[0].selectbox(tr("Threshold method"), ["otsu", "adaptive", "manual"], format_func=tr, key="msd_threshold_method")
    manual_threshold = det_cols[1].slider(tr("Manual threshold"), 0, 255, 128, key="msd_manual_threshold")
    min_area = det_cols[2].number_input(tr("Min tracer area"), min_value=1.0, value=5.0, step=1.0, key="msd_min_area")
    max_area = det_cols[3].number_input(tr("Max tracer area"), min_value=2.0, value=400.0, step=1.0, key="msd_max_area")

    det_cols2 = st.columns(4)
    blur_kernel = det_cols2[0].slider(tr("Blur kernel"), 1, 31, 3, step=2, key="msd_blur_kernel")
    bg_sub = det_cols2[1].checkbox(tr("Background subtraction"), value=True, key="msd_bg_sub")
    min_circularity = det_cols2[2].slider(tr("Min circularity"), 0.0, 1.5, 0.0, 0.01, key="msd_min_circularity")
    max_circularity = det_cols2[3].slider(tr("Max circularity"), 0.1, 2.0, 1.6, 0.01, key="msd_max_circularity")

    det_cols3 = st.columns(4)
    min_aspect_ratio = det_cols3[0].number_input(tr("Min aspect ratio"), min_value=0.05, value=0.3, step=0.05, key="msd_min_aspect_ratio")
    max_aspect_ratio = det_cols3[1].number_input(tr("Max aspect ratio"), min_value=0.1, value=3.0, step=0.1, key="msd_max_aspect_ratio")
    min_confidence = det_cols3[2].slider(tr("Min confidence"), 0.0, 1.0, 0.15, 0.01, key="msd_min_confidence")
    adaptive_block_size = det_cols3[3].slider(tr("Adaptive block size"), 3, 101, 21, step=2, key="msd_adaptive_block_size")

    tracking_cols = st.columns(4)
    max_link_distance = tracking_cols[0].number_input(tr("Max linking distance (px)"), min_value=1.0, value=25.0, step=1.0, key="msd_max_link_distance")
    max_frame_gap = tracking_cols[1].number_input(tr("Max frame gap"), min_value=0, value=2, step=1, key="msd_max_frame_gap")
    min_track_length = tracking_cols[2].number_input(tr("Min accepted track length"), min_value=2, value=5, step=1, key="msd_min_track_length")
    low_conf_threshold = tracking_cols[3].slider(tr("Low-confidence threshold"), 0.0, 1.0, 0.4, 0.01, key="msd_low_conf_threshold")

    msd_cols = st.columns(4)
    max_lag_s = msd_cols[0].number_input(tr("Maximum lag time (s)"), min_value=0.01, value=1.0, step=0.1, key="msd_max_lag_s")
    min_displacement_pairs = msd_cols[1].number_input(tr("Minimum displacement pairs per lag"), min_value=1, value=3, step=1, key="msd_min_displacement_pairs")
    error_display = msd_cols[2].selectbox(tr("Error display"), ["SEM", "SD"], format_func=tr, key="msd_error_display")
    max_trajectories_display = msd_cols[3].number_input(tr("Maximum trajectories displayed"), min_value=1, value=100, step=1, key="msd_max_trajectories_display")

    msd_cols2 = st.columns(4)
    include_interpolated = msd_cols2[0].checkbox(tr("Include interpolated rows"), value=False, key="msd_include_interpolated")
    drift_correction = msd_cols2[1].checkbox(tr("Drift correction"), value=True, key="msd_drift_correction")
    override_duration_limit = msd_cols2[2].checkbox(tr("Override one-quarter duration lag cap"), value=False, key="msd_override_duration_limit")
    heatmap_min_count = msd_cols2[3].number_input(tr("Heatmap minimum count"), min_value=1, value=3, step=1, key="msd_heatmap_min_count")

    msd_cols3 = st.columns(3)
    heatmap_bin_size_px = msd_cols3[0].number_input(tr("Heatmap bin size (px)"), min_value=1.0, value=40.0, step=1.0, key="msd_heatmap_bin_size_px")
    heatmap_smoothing_sigma = msd_cols3[1].number_input(tr("Heatmap smoothing sigma"), min_value=0.0, value=0.0, step=0.5, key="msd_heatmap_smoothing_sigma")
    msd_cols3[2].caption(tr("MSD uses the difference between frame numbers to account for missing frames."))

    detection_config = DetectionConfig(
        threshold_method=threshold_method,
        manual_threshold=manual_threshold,
        adaptive_block_size=adaptive_block_size,
        adaptive_c=5,
        blur_kernel=blur_kernel,
        use_background_subtraction=bg_sub,
        background_blur_kernel=31,
        min_area=min_area,
        max_area=max_area,
        min_circularity=min_circularity,
        max_circularity=max_circularity,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_confidence=min_confidence,
    )
    tracking_config = TrackingConfig(
        max_link_distance=max_link_distance,
        max_frame_gap=int(max_frame_gap),
        min_track_length=int(min_track_length),
        min_object_area=min_area,
        max_object_area=max_area,
        low_confidence_threshold=low_conf_threshold,
    )
    msd_config = MSDConfig(
        max_lag_s=max_lag_s,
        min_track_length=int(min_track_length),
        min_displacement_pairs=int(min_displacement_pairs),
        include_interpolated=include_interpolated,
        drift_correction=drift_correction,
        override_duration_limit=override_duration_limit,
        error_display=error_display,
        heatmap_bin_size=heatmap_bin_size_px,
        heatmap_min_count=int(heatmap_min_count),
        heatmap_smoothing_sigma=heatmap_smoothing_sigma,
        max_trajectories_display=int(max_trajectories_display),
    )

    if st.button(tr("Run tracer-particle MSD analysis"), type="primary", key="msd_run_analysis"):
        st.session_state["msd_run_requested"] = True
        if should_run_msd_pipeline(st.session_state["workspace"], True):
            try:
                active_calibration = st.session_state["msd_active_calibration"]
                static_calibration = active_calibration if shared else st.session_state["msd_static_calibration"]
                active_result = run_msd_condition_analysis(
                    condition="active",
                    detection_config=detection_config,
                    tracking_config=tracking_config,
                    msd_config=msd_config,
                    representative_frame_index=int(st.session_state["msd_active_representative_frame"]),
                    fps_value=active_fps,
                    micron_per_pixel=active_calibration.micron_per_pixel if active_calibration else None,
                )
                static_result = run_msd_condition_analysis(
                    condition="static",
                    detection_config=detection_config,
                    tracking_config=tracking_config,
                    msd_config=msd_config,
                    representative_frame_index=int(st.session_state["msd_static_representative_frame"]),
                    fps_value=static_fps,
                    micron_per_pixel=static_calibration.micron_per_pixel if static_calibration else None,
                )

                active_summary = active_result["msd_summary"].copy()
                static_summary = static_result["msd_summary"].copy()
                active_summary["condition"] = "active"
                static_summary["condition"] = "static"
                active_per_track = active_result["per_track_msd"].copy()
                static_per_track = static_result["per_track_msd"].copy()
                active_per_track["condition"] = "active"
                static_per_track["condition"] = "static"

                st.session_state["msd_active_detections"] = active_result["detections"]
                st.session_state["msd_static_detections"] = static_result["detections"]
                st.session_state["msd_active_track_rows"] = active_result["track_rows"]
                st.session_state["msd_static_track_rows"] = static_result["track_rows"]
                st.session_state["msd_per_track_msd"] = pd.concat([active_per_track, static_per_track], ignore_index=True)
                st.session_state["msd_summary"] = pd.concat([active_summary, static_summary], ignore_index=True)
                st.session_state["msd_active_speed_observations"] = active_result["speed_observations"]
                st.session_state["msd_static_speed_observations"] = static_result["speed_observations"]
                st.session_state["msd_active_representative_image"] = active_result["representative_image"]
                st.session_state["msd_static_representative_image"] = static_result["representative_image"]
                st.session_state["msd_active_frame_shape"] = active_result["frame_shape"]
                st.session_state["msd_static_frame_shape"] = static_result["frame_shape"]
                st.session_state["msd_parameters"] = {
                    "shared_fps_calibration": shared,
                    "active_fps": active_fps,
                    "static_fps": static_fps,
                    "active_calibration": active_calibration.to_dict() if active_calibration else {},
                    "static_calibration": static_calibration.to_dict() if static_calibration else {},
                    "detection": detection_config.to_dict(),
                    "tracking": tracking_config.to_dict(),
                    "msd": msd_config.to_dict(),
                    "representative_frames": {
                        "active": int(st.session_state["msd_active_representative_frame"]),
                        "static": int(st.session_state["msd_static_representative_frame"]),
                    },
                    "roi_boxes": {
                        "active": st.session_state["msd_active_roi_box"],
                        "static": st.session_state["msd_static_roi_box"],
                    },
                }
                st.session_state["msd_results_ready"] = True
                st.success(tr("Tracer-particle MSD analysis complete."))
            except Exception as exc:
                reset_msd_results_state()
                st.error(tr("MSD analysis failed: {}", tr(str(exc))))

    if not st.session_state["msd_results_ready"]:
        return

    st.subheader(tr("MSD outputs"))
    active_source_info = st.session_state.get("msd_active_source_info", {})
    static_source_info = st.session_state.get("msd_static_source_info", {})
    source_cols = st.columns(2)
    source_cols[0].caption(
        tr("Active source: {} [{}]", active_source_info.get('name', 'unknown'), active_source_info.get('short_hash', 'no-hash'))
    )
    source_cols[1].caption(
        tr("Static source: {} [{}]", static_source_info.get('name', 'unknown'), static_source_info.get('short_hash', 'no-hash'))
    )
    if active_source_info and static_source_info and active_source_info.get("sha256") == static_source_info.get("sha256"):
        st.error(tr("Active and static uploads have identical file content. Please upload two different files before comparing MSD."))

    result_cols = st.columns(4)
    active_track_count = int(st.session_state["msd_active_track_rows"]["track_id"].nunique()) if not st.session_state["msd_active_track_rows"].empty else 0
    static_track_count = int(st.session_state["msd_static_track_rows"]["track_id"].nunique()) if not st.session_state["msd_static_track_rows"].empty else 0
    result_cols[0].metric(tr("Active detections"), len(st.session_state["msd_active_detections"]))
    result_cols[1].metric(tr("Static detections"), len(st.session_state["msd_static_detections"]))
    result_cols[2].metric(tr("Active tracks"), active_track_count)
    result_cols[3].metric(tr("Static tracks"), static_track_count)

    st.markdown(tr("**A. Representative frames**"))
    rep_cols = st.columns(2)
    rep_cols[0].image(cv2.cvtColor(st.session_state["msd_active_representative_image"], cv2.COLOR_BGR2RGB), caption=tr("Active algae detections"), use_container_width=True)
    rep_cols[1].image(cv2.cvtColor(st.session_state["msd_static_representative_image"], cv2.COLOR_BGR2RGB), caption=tr("Static control detections"), use_container_width=True)

    st.markdown(tr("**B. Particle trajectories**"))
    traj_cols = st.columns(2)
    active_traj = render_trajectory_overlay(
        st.session_state["msd_active_representative_image"],
        st.session_state["msd_active_track_rows"],
        int(min_track_length),
        int(max_trajectories_display),
    )
    static_traj = render_trajectory_overlay(
        st.session_state["msd_static_representative_image"],
        st.session_state["msd_static_track_rows"],
        int(min_track_length),
        int(max_trajectories_display),
    )
    traj_cols[0].image(cv2.cvtColor(active_traj, cv2.COLOR_BGR2RGB), caption=tr("Active trajectories"), use_container_width=True)
    traj_cols[1].image(cv2.cvtColor(static_traj, cv2.COLOR_BGR2RGB), caption=tr("Static trajectories"), use_container_width=True)

    st.markdown(tr("**C. Spatial speed heatmaps**"))
    st.pyplot(
        create_speed_heatmap_comparison_figure(
            active_speeds=st.session_state["msd_active_speed_observations"],
            static_speeds=st.session_state["msd_static_speed_observations"],
            active_frame_shape=st.session_state["msd_active_frame_shape"],
            static_frame_shape=st.session_state["msd_static_frame_shape"],
            bin_size_px=heatmap_bin_size_px,
            min_count=int(heatmap_min_count),
            smoothing_sigma=heatmap_smoothing_sigma,
        ),
        use_container_width=True,
    )

    st.markdown(tr("**D. Active-versus-static MSD**"))
    active_summary = st.session_state["msd_summary"][st.session_state["msd_summary"]["condition"] == "active"].reset_index(drop=True)
    static_summary = st.session_state["msd_summary"][st.session_state["msd_summary"]["condition"] == "static"].reset_index(drop=True)
    if active_summary.empty:
        st.warning(tr("Active video produced no MSD rows. Try lowering minimum track length, minimum displacement pairs, or particle detection thresholds."))
    if static_summary.empty:
        st.warning(tr("Static video produced no MSD rows, so its curve cannot be drawn. Try lowering minimum track length, minimum displacement pairs, or static detection thresholds."))
    st.pyplot(create_msd_comparison_figure(active_summary, static_summary, error_display), use_container_width=True)

    with st.expander(tr("Detailed MSD tables"), expanded=False):
        st.dataframe(st.session_state["msd_per_track_msd"], use_container_width=True)
        st.dataframe(st.session_state["msd_summary"], use_container_width=True)
        st.dataframe(st.session_state["msd_active_speed_observations"], use_container_width=True)
        st.dataframe(st.session_state["msd_static_speed_observations"], use_container_width=True)

    st.subheader(tr("Export MSD results"))
    default_output_dir = str((Path(__file__).resolve().parents[1] / "outputs").resolve())
    output_dir = st.text_input(tr("Output base folder"), value=default_output_dir, key="msd_output_dir")
    if st.button(tr("Export MSD comparison files"), key="msd_export"):
        try:
            export_paths = export_msd_results(
                output_dir=output_dir,
                source_name=active_source.metadata.source_name,
                active_tracks=st.session_state["msd_active_track_rows"],
                static_tracks=st.session_state["msd_static_track_rows"],
                per_track_msd=st.session_state["msd_per_track_msd"],
                msd_summary=st.session_state["msd_summary"],
                msd_parameters=st.session_state["msd_parameters"],
                representative_active_image=st.session_state["msd_active_representative_image"],
                representative_static_image=st.session_state["msd_static_representative_image"],
                active_frame_shape=st.session_state["msd_active_frame_shape"],
                static_frame_shape=st.session_state["msd_static_frame_shape"],
                active_track_rows=st.session_state["msd_active_track_rows"],
                static_track_rows=st.session_state["msd_static_track_rows"],
                active_speed_observations=st.session_state["msd_active_speed_observations"],
                static_speed_observations=st.session_state["msd_static_speed_observations"],
                min_track_length=int(min_track_length),
                max_tracks=int(max_trajectories_display),
                heatmap_bin_size_px=heatmap_bin_size_px,
                heatmap_min_count=int(heatmap_min_count),
                heatmap_smoothing_sigma=heatmap_smoothing_sigma,
                error_display=error_display,
            )
            st.session_state["msd_export_paths"] = export_paths
            st.success(tr("MSD results exported to {}", export_paths['output_dir']))
        except Exception as exc:
            st.error(tr("MSD export failed: {}", tr(str(exc))))

    if st.session_state["msd_export_paths"] is not None:
        with st.expander(tr("Exported MSD file paths"), expanded=False):
            st.json(st.session_state["msd_export_paths"])


def main() -> None:
    init_state()
    init_msd_state()

    heading, language = st.columns([3, 1])
    language.radio("Language / 界面语言", ["English", "中文"], horizontal=True, key="ui_language")
    heading.title(tr("Microrobot Tracking System"))
    st.write(
        tr("Track microrobots, measure motility, or analyze tracer-particle mean squared displacement (MSD) in local microscopy videos.")
    )

    st.markdown(
        """
        <style>
        div[role="radiogroup"] > label {
            padding: 0.45rem 0.9rem;
            border: 1px solid rgba(49, 51, 63, 0.18);
            border-radius: 0.7rem;
            margin-right: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    workspace_picker, feedback = st.columns([3, 1])
    workspace = workspace_picker.radio(
        tr("Workspace"),
        options=WORKSPACES,
        format_func=tr,
        horizontal=True,
        key="workspace",
        label_visibility="collapsed",
    )
    feedback.link_button(
        tr("Send private feedback"),
        FEEDBACK_URL,
        help=tr("Opens Google Forms in a new tab. Your videos and analysis results stay local."),
    )

    if workspace == "Microrobot Tracking":
        render_tracking_workspace()
    else:
        render_msd_workspace()


if __name__ == "__main__":
    main()
