from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def _track_color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(value) for value in rng.integers(50, 255, size=3))


def draw_detection_overlay(
    frame: np.ndarray,
    detections: pd.DataFrame,
    roi_box: Optional[tuple[int, int, int, int]] = None,
) -> np.ndarray:
    canvas = frame.copy()
    for _, row in detections.iterrows():
        x, y, w, h = int(row["bbox_x"]), int(row["bbox_y"]), int(row["bbox_w"]), int(row["bbox_h"])
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"{row.get('confidence', 0.0):.2f}"
        cv2.putText(canvas, label, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
    if roi_box is not None:
        x, y, w, h = roi_box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 200, 0), 2)
    return canvas


def draw_track_overlay(
    frame: np.ndarray,
    track_rows: pd.DataFrame,
    frame_index: int,
    roi_box: Optional[tuple[int, int, int, int]] = None,
) -> np.ndarray:
    canvas = frame.copy()
    history = track_rows[track_rows["frame"] <= frame_index]
    current = track_rows[track_rows["frame"] == frame_index]
    for track_id, group in history.groupby("track_id"):
        color = _track_color(int(track_id))
        points = group[["x", "y"]].to_numpy(dtype=int)
        if len(points) >= 2:
            cv2.polylines(canvas, [points.reshape(-1, 1, 2)], False, color, 2)
    for _, row in current.iterrows():
        color = _track_color(int(row["track_id"]))
        center = (int(row["x"]), int(row["y"]))
        cv2.circle(canvas, center, 5, color, -1)
        cv2.putText(
            canvas,
            f"ID {int(row['track_id'])}",
            (center[0] + 6, center[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    if roi_box is not None:
        x, y, w, h = roi_box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 200, 0), 2)
    return canvas


def save_trajectory_overlay(base_frame: np.ndarray, track_rows: pd.DataFrame, output_path: str) -> str:
    canvas = base_frame.copy()
    for track_id, group in track_rows.groupby("track_id"):
        color = _track_color(int(track_id))
        points = group[["x", "y"]].to_numpy(dtype=int)
        if len(points) >= 2:
            cv2.polylines(canvas, [points.reshape(-1, 1, 2)], False, color, 2)
        if len(points) >= 1:
            cv2.putText(
                canvas,
                f"ID {int(track_id)}",
                tuple(points[-1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    cv2.imwrite(output_path, canvas)
    return output_path


def save_speed_histogram(track_stats: pd.DataFrame, output_path: str) -> str:
    plt.figure(figsize=(7, 4))
    series = track_stats["speed_um_s"].dropna() if "speed_um_s" in track_stats.columns else track_stats["mean_speed_um_s"].dropna()
    if not series.empty:
        plt.hist(series, bins=min(20, max(5, len(series))), color="#15616d", edgecolor="white")
        plt.xlabel("Speed (um/s)")
    else:
        plt.text(0.5, 0.5, "Calibration unavailable", ha="center", va="center")
    plt.ylabel("Measurement count")
    plt.title("Speed distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def build_speed_distribution_table(
    window_stats: pd.DataFrame,
    speed_min: float,
    speed_max: float,
    bin_width: float,
) -> pd.DataFrame:
    if window_stats.empty or bin_width <= 0 or speed_max <= speed_min:
        return pd.DataFrame(columns=["bin_label", "count"])
    speeds = window_stats["speed_um_s"].dropna()
    if speeds.empty:
        return pd.DataFrame(columns=["bin_label", "count"])
    edges = np.arange(speed_min, speed_max + bin_width, bin_width)
    if len(edges) < 2:
        edges = np.array([speed_min, speed_max], dtype=float)
    categories = pd.cut(speeds, bins=edges, right=False, include_lowest=True)
    counts = categories.value_counts(sort=False)
    rows = []
    for interval, count in counts.items():
        rows.append({"bin_label": f"{interval.left:.0f}-{interval.right:.0f}", "count": int(count)})
    above_max = int((speeds >= speed_max).sum())
    if above_max > 0:
        rows.append({"bin_label": f">={speed_max:.0f}", "count": above_max})
    return pd.DataFrame(rows)


def create_speed_distribution_figure(speed_distribution: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    if speed_distribution.empty:
        ax.text(0.5, 0.5, "No valid speed measurements", ha="center", va="center")
        ax.set_axis_off()
        return fig
    ax.bar(speed_distribution["bin_label"], speed_distribution["count"], color="#15616d", edgecolor="white")
    ax.set_xlabel("Speed bins (um/s)")
    ax.set_ylabel("Measurement count")
    ax.set_title("Speed distribution")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    return fig


def save_speed_distribution_plot(speed_distribution: pd.DataFrame, output_path: str) -> str:
    fig = create_speed_distribution_figure(speed_distribution)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def create_motility_ratio_figure(motile_measurements: int, total_measurements: int):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    if total_measurements <= 0:
        ax.text(0.5, 0.5, "No valid speed measurements", ha="center", va="center")
        ax.set_axis_off()
        return fig
    inactive = max(total_measurements - motile_measurements, 0)
    ratios = np.array([motile_measurements, inactive], dtype=float) / total_measurements * 100.0
    ax.bar(["Motile", "Non-motile"], ratios, color=["#ef476f", "#adb5bd"], edgecolor="white")
    ax.set_ylabel("Ratio (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Motility ratio (%)")
    for idx, value in enumerate(ratios):
        ax.text(idx, value + 1, f"{value:.1f}%", ha="center", va="bottom")
    plt.tight_layout()
    return fig


def save_motility_ratio_plot(motile_measurements: int, total_measurements: int, output_path: str) -> str:
    fig = create_motility_ratio_figure(motile_measurements, total_measurements)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def save_msd_plot(msd_table: pd.DataFrame, output_path: str) -> Optional[str]:
    if msd_table.empty:
        return None
    plt.figure(figsize=(6.5, 4))
    plt.plot(msd_table["lag_time_s"], msd_table["msd"], color="#78290f", linewidth=2)
    plt.xlabel("Lag time (s)")
    plt.ylabel("MSD")
    plt.title("Mean squared displacement")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def write_annotated_video(
    video_source,
    track_rows: pd.DataFrame,
    output_path: str,
    fps: float,
    roi_box: Optional[tuple[int, int, int, int]] = None,
    frame_start: int = 0,
    frame_end: Optional[int] = None,
) -> str:
    width = video_source.metadata.width
    height = video_source.metadata.height
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    try:
        for frame_index, frame in enumerate(video_source.iter_frames()):
            if frame_index < frame_start:
                continue
            if frame_end is not None and frame_index > frame_end:
                break
            overlay = draw_track_overlay(frame, track_rows, frame_index, roi_box=roi_box)
            writer.write(overlay)
    finally:
        writer.release()
    return output_path


def _rgb_image(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def render_trajectory_overlay(
    base_frame: np.ndarray,
    track_rows: pd.DataFrame,
    min_track_length: int,
    max_tracks: int,
) -> np.ndarray:
    canvas = base_frame.copy()
    if track_rows.empty or "track_id" not in track_rows.columns:
        return canvas
    eligible = []
    for track_id, group in track_rows.groupby("track_id"):
        group = group.sort_values("frame")
        if len(group) < max(2, int(min_track_length)):
            continue
        eligible.append((int(track_id), group))
    eligible.sort(key=lambda item: len(item[1]), reverse=True)
    for track_id, group in eligible[: max(1, int(max_tracks))]:
        color = _track_color(track_id)
        points = group[["x", "y"]].to_numpy(dtype=int)
        if len(points) >= 2:
            cv2.polylines(canvas, [points.reshape(-1, 1, 2)], False, color, 2)
        cv2.putText(
            canvas,
            f"ID {track_id}",
            tuple(points[-1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def save_representative_frames_comparison(
    active_image: np.ndarray,
    static_image: np.ndarray,
    output_path: str,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, image, title in zip(axes, [active_image, static_image], ["Active algae", "Static control"]):
        axis.imshow(_rgb_image(image))
        axis.set_title(title)
        axis.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def save_trajectory_comparison(
    active_frame: np.ndarray,
    active_tracks: pd.DataFrame,
    static_frame: np.ndarray,
    static_tracks: pd.DataFrame,
    min_track_length: int,
    max_tracks: int,
    output_path: str,
) -> str:
    active_overlay = render_trajectory_overlay(active_frame, active_tracks, min_track_length, max_tracks)
    static_overlay = render_trajectory_overlay(static_frame, static_tracks, min_track_length, max_tracks)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, image, title in zip(axes, [active_overlay, static_overlay], ["Active trajectories", "Static trajectories"]):
        axis.imshow(_rgb_image(image))
        axis.set_title(title)
        axis.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def _heatmap_from_speed_observations(
    speed_observations: pd.DataFrame,
    frame_width: int,
    frame_height: int,
    bin_size_px: float,
    min_count: int,
    smoothing_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    if speed_observations.empty:
        x_bins = max(1, int(np.ceil(frame_width / max(bin_size_px, 1.0))))
        y_bins = max(1, int(np.ceil(frame_height / max(bin_size_px, 1.0))))
        return np.full((y_bins, x_bins), np.nan), np.zeros((y_bins, x_bins), dtype=int)

    bin_size = max(float(bin_size_px), 1.0)
    x_edges = np.arange(0, frame_width + bin_size, bin_size)
    y_edges = np.arange(0, frame_height + bin_size, bin_size)
    if len(x_edges) < 2:
        x_edges = np.array([0.0, float(frame_width)], dtype=float)
    if len(y_edges) < 2:
        y_edges = np.array([0.0, float(frame_height)], dtype=float)

    sums, _, _ = np.histogram2d(
        speed_observations["midpoint_y_px"],
        speed_observations["midpoint_x_px"],
        bins=[y_edges, x_edges],
        weights=speed_observations["speed"],
    )
    counts, _, _ = np.histogram2d(
        speed_observations["midpoint_y_px"],
        speed_observations["midpoint_x_px"],
        bins=[y_edges, x_edges],
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_speeds = sums / counts
    mean_speeds[counts < max(int(min_count), 1)] = np.nan
    if smoothing_sigma > 0:
        filled = np.nan_to_num(mean_speeds, nan=0.0)
        smoothed = gaussian_filter(filled, sigma=smoothing_sigma)
        smoothed_counts = gaussian_filter(counts.astype(float), sigma=smoothing_sigma)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_speeds = smoothed / np.maximum(smoothed_counts, 1e-6)
        mean_speeds[counts < max(int(min_count), 1)] = np.nan
    return mean_speeds, counts.astype(int)


def create_speed_heatmap_comparison_figure(
    active_speeds: pd.DataFrame,
    static_speeds: pd.DataFrame,
    active_frame_shape: tuple[int, int],
    static_frame_shape: tuple[int, int],
    bin_size_px: float,
    min_count: int,
    smoothing_sigma: float,
):
    active_heatmap, active_counts = _heatmap_from_speed_observations(
        active_speeds, active_frame_shape[1], active_frame_shape[0], bin_size_px, min_count, smoothing_sigma
    )
    static_heatmap, static_counts = _heatmap_from_speed_observations(
        static_speeds, static_frame_shape[1], static_frame_shape[0], bin_size_px, min_count, smoothing_sigma
    )
    valid_values = np.concatenate(
        [
            active_heatmap[np.isfinite(active_heatmap)],
            static_heatmap[np.isfinite(static_heatmap)],
        ]
    )
    vmin = float(np.nanmin(valid_values)) if valid_values.size else 0.0
    vmax = float(np.nanmax(valid_values)) if valid_values.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, heatmap, counts, title in zip(
        axes,
        [active_heatmap, static_heatmap],
        [active_counts, static_counts],
        ["Active speed heatmap", "Static speed heatmap"],
    ):
        image = axis.imshow(heatmap, cmap="inferno", vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.set_xlabel("Spatial bin (x)")
        axis.set_ylabel("Spatial bin (y)")
        axis.text(
            0.02,
            0.02,
            f"min count {min_count}, bins with data {int(np.isfinite(heatmap).sum())}",
            transform=axis.transAxes,
            color="white",
            fontsize=8,
            ha="left",
            va="bottom",
            bbox={"facecolor": "black", "alpha": 0.35, "pad": 3},
        )
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="Mean speed")
    plt.tight_layout()
    return fig


def save_speed_heatmap_comparison(
    active_speeds: pd.DataFrame,
    static_speeds: pd.DataFrame,
    active_frame_shape: tuple[int, int],
    static_frame_shape: tuple[int, int],
    bin_size_px: float,
    min_count: int,
    smoothing_sigma: float,
    output_path: str,
) -> str:
    fig = create_speed_heatmap_comparison_figure(
        active_speeds=active_speeds,
        static_speeds=static_speeds,
        active_frame_shape=active_frame_shape,
        static_frame_shape=static_frame_shape,
        bin_size_px=bin_size_px,
        min_count=min_count,
        smoothing_sigma=smoothing_sigma,
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def create_msd_comparison_figure(
    active_summary: pd.DataFrame,
    static_summary: pd.DataFrame,
    error_display: str,
):
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    error_column = "sem_msd" if str(error_display).upper() == "SEM" else "sd_msd"
    unit_candidates = [
        summary["coord_unit"].iloc[0]
        for summary in [active_summary, static_summary]
        if not summary.empty and "coord_unit" in summary
    ]
    msd_unit = f" ({unit_candidates[0]}^2)" if unit_candidates else ""

    plotted_y = []
    plotted_any = False
    for summary, color, label, zorder in [
        (active_summary, "#3366ff", "Active", 3),
        (static_summary, "#e5252a", "Static", 5),
    ]:
        if summary.empty:
            continue
        plotted_any = True
        x = summary["lag_time_s"].to_numpy(dtype=float)
        y = summary["mean_msd"].to_numpy(dtype=float)
        e = summary[error_column].to_numpy(dtype=float)
        plotted_y.extend((y + e).tolist())
        ax.errorbar(
            x,
            y,
            yerr=e,
            color=color,
            marker="o",
            markersize=4.0,
            linewidth=1.8,
            elinewidth=1.0,
            capsize=2.5,
            label=label,
            alpha=0.95,
            zorder=zorder,
        )

    if active_summary.empty:
        ax.text(0.02, 0.92, "No active MSD rows", transform=ax.transAxes, color="#3366ff", fontsize=9)
    if static_summary.empty:
        ax.text(0.02, 0.86, "No static MSD rows", transform=ax.transAxes, color="#e5252a", fontsize=9)

    ax.set_ylabel(f"MSD{msd_unit}")
    ax.set_xlabel("Lag time Δt (s)")
    ax.set_title(f"Active vs Static MSD ({error_display.upper()})")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, alpha=0.75)
    ax.axhline(0, color="#777777", linewidth=0.8)
    if plotted_any:
        ax.legend(loc="upper left", frameon=False)
    if plotted_y:
        upper = max(plotted_y) * 1.08
        ax.set_ylim(-max(upper * 0.025, 0.05), upper)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    return fig


def create_msd_summary_figure(msd_summary: pd.DataFrame, error_display: str):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if msd_summary.empty:
        ax.text(0.5, 0.5, "No valid MSD rows", ha="center", va="center")
        ax.set_axis_off()
        return fig

    error_column = "sem_msd" if str(error_display).upper() == "SEM" else "sd_msd"
    x = msd_summary["lag_time_s"].to_numpy(dtype=float)
    y = msd_summary["mean_msd"].to_numpy(dtype=float)
    e = msd_summary[error_column].to_numpy(dtype=float)
    ax.plot(x, y, color="#15616d", linewidth=2)
    ax.fill_between(x, y - e, y + e, color="#15616d", alpha=0.18)
    ax.set_xlabel("Lag time (s)")
    ax.set_ylabel("MSD")
    ax.set_title(f"Single-video MSD ({error_display.upper()})")
    plt.tight_layout()
    return fig


def save_msd_summary_plot(msd_summary: pd.DataFrame, error_display: str, output_path: str) -> str:
    fig = create_msd_summary_figure(msd_summary, error_display)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def save_msd_comparison_plot(
    active_summary: pd.DataFrame,
    static_summary: pd.DataFrame,
    error_display: str,
    output_path: str,
) -> str:
    fig = create_msd_comparison_figure(active_summary, static_summary, error_display)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def save_msd_four_panel_figure(
    representative_frames_path: str,
    trajectory_comparison_path: str,
    speed_heatmap_comparison_path: str,
    msd_comparison_path: str,
    output_path: str,
) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    items = [
        ("Representative frames", representative_frames_path),
        ("Trajectories", trajectory_comparison_path),
        ("Speed heatmaps", speed_heatmap_comparison_path),
        ("MSD comparison", msd_comparison_path),
    ]
    for axis, (title, path) in zip(axes.ravel(), items):
        axis.imshow(plt.imread(path))
        axis.set_title(title)
        axis.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
