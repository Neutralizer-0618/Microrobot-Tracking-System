from __future__ import annotations

import json
import math
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from micromotor_tracker.core.analysis import compute_msd


def create_output_dir(base_dir: str, source_name: str) -> Path:
    safe_name = Path(source_name).stem.replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"{safe_name}_analysis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _reshape_randomized_values(values: pd.Series, rows_per_column: int = 100, random_seed: int = 42) -> pd.DataFrame:
    cleaned = values.dropna().reset_index(drop=True)
    if cleaned.empty:
        return pd.DataFrame({"group_1": pd.Series(dtype=float)})
    shuffled = cleaned.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    column_count = max(1, math.ceil(len(shuffled) / rows_per_column))
    data = {}
    for idx in range(column_count):
        start = idx * rows_per_column
        end = start + rows_per_column
        data[f"group_{idx + 1}"] = shuffled.iloc[start:end].reset_index(drop=True)
    return pd.DataFrame(data)


def create_mean_speed_grouped_excel(track_stats: pd.DataFrame, output_path: Path) -> Path:
    if "mean_speed_px_s" not in track_stats.columns:
        raise ValueError("track_stats must include the mean_speed_px_s column.")

    mean_speed = track_stats["mean_speed_px_s"].dropna()
    grouped_frames = {
        "gt_75": _reshape_randomized_values(mean_speed[mean_speed > 75]),
        "between_35_75": _reshape_randomized_values(mean_speed[(mean_speed >= 35) & (mean_speed <= 75)]),
        "lt_35": _reshape_randomized_values(mean_speed[mean_speed < 35]),
    }

    excel_engine = "openpyxl" if importlib.util.find_spec("openpyxl") else "xlsxwriter" if importlib.util.find_spec("xlsxwriter") else None
    if excel_engine is None:
        raise ImportError("Excel export requires either openpyxl or xlsxwriter to be installed.")

    with pd.ExcelWriter(output_path, engine=excel_engine) as writer:
        for sheet_name, frame in grouped_frames.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
    return output_path


def export_results(
    *,
    video_source,
    fps: float,
    micron_per_pixel: Optional[float],
    calibration_metadata: Dict,
    analysis_parameters: Dict,
    detections: pd.DataFrame,
    track_rows: pd.DataFrame,
    track_stats: pd.DataFrame,
    population_summary: pd.DataFrame,
    speed_table: pd.DataFrame,
    roi_box: Optional[tuple[int, int, int, int]],
    output_dir: str,
    frame_start: int = 0,
    frame_end: Optional[int] = None,
    speed_bin_min_um_s: float = 0.0,
    speed_bin_max_um_s: float = 50.0,
    speed_bin_width_um_s: float = 10.0,
) -> Dict[str, Optional[str]]:
    from micromotor_tracker.core.visualization import (
        build_speed_distribution_table,
        save_motility_ratio_plot,
        save_msd_plot,
        save_speed_distribution_plot,
        save_trajectory_overlay,
        write_annotated_video,
    )

    target_dir = create_output_dir(output_dir, video_source.metadata.source_name)
    detections_path = target_dir / "per_frame_detections.csv"
    track_stats_path = target_dir / "per_track_statistics.csv"
    grouped_excel_path = target_dir / "mean_speed_px_s_grouped.xlsx"
    population_path = target_dir / "population_summary.csv"
    calibration_path = target_dir / "calibration_metadata.json"
    parameters_path = target_dir / "analysis_parameters.json"
    annotated_video_path = target_dir / "annotated_tracking_video.mp4"
    overlay_path = target_dir / "trajectory_overlay.png"
    histogram_path = target_dir / "speed_histogram.png"
    motility_ratio_path = target_dir / "motility_ratio.png"
    msd_plot_path = target_dir / "msd_plot.png"

    detections.to_csv(detections_path, index=False)
    track_stats.to_csv(track_stats_path, index=False)
    create_mean_speed_grouped_excel(track_stats, grouped_excel_path)
    population_summary.to_csv(population_path, index=False)
    speed_table.to_csv(target_dir / "per_window_speed_statistics.csv", index=False)
    with calibration_path.open("w", encoding="utf-8") as handle:
        json.dump(calibration_metadata, handle, indent=2)
    with parameters_path.open("w", encoding="utf-8") as handle:
        json.dump(analysis_parameters, handle, indent=2)

    base_frame = video_source.get_frame(frame_start)
    write_annotated_video(
        video_source,
        track_rows,
        str(annotated_video_path),
        fps=fps,
        roi_box=roi_box,
        frame_start=frame_start,
        frame_end=frame_end,
    )
    save_trajectory_overlay(base_frame, track_rows, str(overlay_path))
    speed_distribution = build_speed_distribution_table(
        speed_table,
        speed_min=speed_bin_min_um_s,
        speed_max=speed_bin_max_um_s,
        bin_width=speed_bin_width_um_s,
    )
    speed_distribution.to_csv(target_dir / "speed_distribution_table.csv", index=False)
    save_speed_distribution_plot(speed_distribution, str(histogram_path))
    motile_measurements = int(population_summary.loc[0, "motile_measurements"]) if not population_summary.empty else 0
    total_measurements = int(population_summary.loc[0, "total_speed_measurements"]) if not population_summary.empty else 0
    save_motility_ratio_plot(motile_measurements, total_measurements, str(motility_ratio_path))

    msd_path = None
    msd_table = compute_msd(track_rows, fps=fps, micron_per_pixel=micron_per_pixel)
    if not msd_table.empty:
        msd_table.to_csv(target_dir / "msd_values.csv", index=False)
        msd_path = save_msd_plot(msd_table, str(msd_plot_path))

    return {
        "output_dir": str(target_dir),
        "per_frame_detections_csv": str(detections_path),
        "per_track_statistics_csv": str(track_stats_path),
        "mean_speed_px_s_grouped_xlsx": str(grouped_excel_path),
        "population_summary_csv": str(population_path),
        "calibration_metadata_json": str(calibration_path),
        "analysis_parameters_json": str(parameters_path),
        "annotated_tracking_video_mp4": str(annotated_video_path),
        "trajectory_overlay_png": str(overlay_path),
        "speed_histogram_png": str(histogram_path),
        "motility_ratio_png": str(motility_ratio_path),
        "msd_plot_png": msd_path,
    }


def export_msd_results(
    *,
    output_dir: str,
    source_name: str,
    active_tracks: pd.DataFrame,
    static_tracks: pd.DataFrame,
    per_track_msd: pd.DataFrame,
    msd_summary: pd.DataFrame,
    msd_parameters: Dict,
    representative_active_image,
    representative_static_image,
    active_frame_shape: tuple[int, int],
    static_frame_shape: tuple[int, int],
    active_track_rows: pd.DataFrame,
    static_track_rows: pd.DataFrame,
    active_speed_observations: pd.DataFrame,
    static_speed_observations: pd.DataFrame,
    min_track_length: int,
    max_tracks: int,
    heatmap_bin_size_px: float,
    heatmap_min_count: int,
    heatmap_smoothing_sigma: float,
    error_display: str,
) -> Dict[str, Optional[str]]:
    from micromotor_tracker.core.visualization import (
        save_msd_comparison_plot,
        save_msd_four_panel_figure,
        save_representative_frames_comparison,
        save_speed_heatmap_comparison,
        save_trajectory_comparison,
    )

    target_dir = create_output_dir(output_dir, f"{Path(source_name).stem}_msd")
    active_tracks_path = target_dir / "active_tracks.csv"
    static_tracks_path = target_dir / "static_tracks.csv"
    per_track_msd_path = target_dir / "per_track_msd.csv"
    msd_summary_path = target_dir / "msd_summary.csv"
    msd_parameters_path = target_dir / "msd_parameters.json"
    representative_frames_path = target_dir / "representative_frames.png"
    trajectory_comparison_path = target_dir / "trajectory_comparison.png"
    speed_heatmap_comparison_path = target_dir / "speed_heatmap_comparison.png"
    msd_comparison_path = target_dir / "msd_comparison.png"
    four_panel_path = target_dir / "msd_four_panel_figure.png"

    active_tracks.to_csv(active_tracks_path, index=False)
    static_tracks.to_csv(static_tracks_path, index=False)
    per_track_msd.to_csv(per_track_msd_path, index=False)
    msd_summary.to_csv(msd_summary_path, index=False)
    with msd_parameters_path.open("w", encoding="utf-8") as handle:
        json.dump(msd_parameters, handle, indent=2)

    save_representative_frames_comparison(
        active_image=representative_active_image,
        static_image=representative_static_image,
        output_path=str(representative_frames_path),
    )
    save_trajectory_comparison(
        active_frame=representative_active_image,
        active_tracks=active_track_rows,
        static_frame=representative_static_image,
        static_tracks=static_track_rows,
        min_track_length=min_track_length,
        max_tracks=max_tracks,
        output_path=str(trajectory_comparison_path),
    )
    active_summary = msd_summary[msd_summary["condition"] == "active"].reset_index(drop=True)
    static_summary = msd_summary[msd_summary["condition"] == "static"].reset_index(drop=True)
    save_speed_heatmap_comparison(
        active_speeds=active_speed_observations,
        static_speeds=static_speed_observations,
        active_frame_shape=active_frame_shape,
        static_frame_shape=static_frame_shape,
        bin_size_px=heatmap_bin_size_px,
        min_count=heatmap_min_count,
        smoothing_sigma=heatmap_smoothing_sigma,
        output_path=str(speed_heatmap_comparison_path),
    )
    save_msd_comparison_plot(
        active_summary=active_summary,
        static_summary=static_summary,
        error_display=error_display,
        output_path=str(msd_comparison_path),
    )
    save_msd_four_panel_figure(
        representative_frames_path=str(representative_frames_path),
        trajectory_comparison_path=str(trajectory_comparison_path),
        speed_heatmap_comparison_path=str(speed_heatmap_comparison_path),
        msd_comparison_path=str(msd_comparison_path),
        output_path=str(four_panel_path),
    )

    return {
        "output_dir": str(target_dir),
        "active_tracks_csv": str(active_tracks_path),
        "static_tracks_csv": str(static_tracks_path),
        "per_track_msd_csv": str(per_track_msd_path),
        "msd_summary_csv": str(msd_summary_path),
        "msd_parameters_json": str(msd_parameters_path),
        "representative_frames_png": str(representative_frames_path),
        "trajectory_comparison_png": str(trajectory_comparison_path),
        "speed_heatmap_comparison_png": str(speed_heatmap_comparison_path),
        "msd_comparison_png": str(msd_comparison_path),
        "msd_four_panel_figure_png": str(four_panel_path),
    }


def export_single_msd_results(
    *,
    output_dir: str,
    source_name: str,
    detections: pd.DataFrame,
    track_rows: pd.DataFrame,
    per_track_msd: pd.DataFrame,
    msd_summary: pd.DataFrame,
    speed_observations: pd.DataFrame,
    msd_parameters: Dict,
    representative_image,
    min_track_length: int,
    max_tracks: int,
    error_display: str,
) -> Dict[str, Optional[str]]:
    from micromotor_tracker.core.visualization import (
        render_trajectory_overlay,
        save_msd_summary_plot,
    )

    import cv2

    target_dir = create_output_dir(output_dir, f"{Path(source_name).stem}_single_msd")
    detections_path = target_dir / "per_frame_detections.csv"
    tracks_path = target_dir / "tracks.csv"
    per_track_msd_path = target_dir / "per_track_msd.csv"
    msd_summary_path = target_dir / "msd_summary.csv"
    speed_observations_path = target_dir / "speed_observations.csv"
    parameters_path = target_dir / "msd_parameters.json"
    representative_path = target_dir / "representative_detections.png"
    trajectory_path = target_dir / "trajectory_overlay.png"
    msd_plot_path = target_dir / "msd_plot.png"

    detections.to_csv(detections_path, index=False)
    track_rows.to_csv(tracks_path, index=False)
    per_track_msd.to_csv(per_track_msd_path, index=False)
    msd_summary.to_csv(msd_summary_path, index=False)
    speed_observations.to_csv(speed_observations_path, index=False)
    with parameters_path.open("w", encoding="utf-8") as handle:
        json.dump(msd_parameters, handle, indent=2)

    cv2.imwrite(str(representative_path), representative_image)
    trajectory_overlay = render_trajectory_overlay(
        representative_image,
        track_rows,
        min_track_length=min_track_length,
        max_tracks=max_tracks,
    )
    cv2.imwrite(str(trajectory_path), trajectory_overlay)
    save_msd_summary_plot(msd_summary, error_display, str(msd_plot_path))

    return {
        "output_dir": str(target_dir),
        "per_frame_detections_csv": str(detections_path),
        "tracks_csv": str(tracks_path),
        "per_track_msd_csv": str(per_track_msd_path),
        "msd_summary_csv": str(msd_summary_path),
        "speed_observations_csv": str(speed_observations_path),
        "msd_parameters_json": str(parameters_path),
        "representative_detections_png": str(representative_path),
        "trajectory_overlay_png": str(trajectory_path),
        "msd_plot_png": str(msd_plot_path),
    }
