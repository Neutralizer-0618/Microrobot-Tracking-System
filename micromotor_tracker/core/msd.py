from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def should_run_msd_pipeline(selected_workspace: str, run_requested: bool) -> bool:
    return selected_workspace == "Tracer-particle MSD" and run_requested


def _base_track_rows(
    track_rows: pd.DataFrame,
    micron_per_pixel: Optional[float],
    include_interpolated: bool,
) -> pd.DataFrame:
    if track_rows.empty:
        return pd.DataFrame()
    prepared = track_rows.copy()
    if "interpolated" not in prepared.columns:
        prepared["interpolated"] = False
    if not include_interpolated:
        prepared = prepared[prepared["interpolated"] == False].copy()  # noqa: E712
    if prepared.empty:
        return prepared
    scale = float(micron_per_pixel) if micron_per_pixel else 1.0
    unit = "um" if micron_per_pixel else "px"
    prepared["coord_x"] = prepared["x"].astype(float) * scale
    prepared["coord_y"] = prepared["y"].astype(float) * scale
    prepared["coord_unit"] = unit
    return prepared.sort_values(["track_id", "frame"]).reset_index(drop=True)


def prepare_msd_track_rows(
    track_rows: pd.DataFrame,
    fps: float,
    micron_per_pixel: Optional[float],
    include_interpolated: bool = False,
    drift_correction: bool = False,
) -> pd.DataFrame:
    if fps <= 0:
        raise ValueError("FPS must be greater than zero for MSD analysis.")
    prepared = _base_track_rows(track_rows, micron_per_pixel, include_interpolated)
    if prepared.empty:
        return prepared
    prepared["time_s"] = prepared["frame"].astype(float) / float(fps)
    prepared["coord_x_raw"] = prepared["coord_x"]
    prepared["coord_y_raw"] = prepared["coord_y"]
    prepared["drift_x_per_frame"] = 0.0
    prepared["drift_y_per_frame"] = 0.0
    if not drift_correction:
        return prepared

    dx_total = 0.0
    dy_total = 0.0
    dt_total = 0.0
    for _, group in prepared.groupby("track_id"):
        frames = group["frame"].to_numpy(dtype=float)
        coords = group[["coord_x", "coord_y"]].to_numpy(dtype=float)
        if len(coords) < 2:
            continue
        frame_diffs = np.diff(frames)
        valid = frame_diffs > 0
        if not np.any(valid):
            continue
        deltas = np.diff(coords, axis=0)[valid]
        dx_total += float(deltas[:, 0].sum())
        dy_total += float(deltas[:, 1].sum())
        dt_total += float(frame_diffs[valid].sum())

    if dt_total <= 0:
        return prepared

    drift_x = dx_total / dt_total
    drift_y = dy_total / dt_total
    prepared["coord_x"] = prepared["coord_x_raw"] - drift_x * prepared["frame"].astype(float)
    prepared["coord_y"] = prepared["coord_y_raw"] - drift_y * prepared["frame"].astype(float)
    prepared["drift_x_per_frame"] = drift_x
    prepared["drift_y_per_frame"] = drift_y
    return prepared


def compute_per_track_msd(
    track_rows: pd.DataFrame,
    fps: float,
    micron_per_pixel: Optional[float],
    max_lag_s: float = 1.0,
    min_track_length: int = 5,
    min_displacement_pairs: int = 1,
    include_interpolated: bool = False,
    drift_correction: bool = False,
    override_duration_limit: bool = False,
) -> pd.DataFrame:
    prepared = prepare_msd_track_rows(
        track_rows=track_rows,
        fps=fps,
        micron_per_pixel=micron_per_pixel,
        include_interpolated=include_interpolated,
        drift_correction=drift_correction,
    )
    if prepared.empty:
        return pd.DataFrame()

    rows = []
    for track_id, group in prepared.groupby("track_id"):
        group = group.sort_values("frame").reset_index(drop=True)
        if len(group) < max(2, int(min_track_length)):
            continue
        frames = group["frame"].to_numpy(dtype=int)
        coords = group[["coord_x", "coord_y"]].to_numpy(dtype=float)
        track_duration_s = float((frames[-1] - frames[0]) / fps) if len(frames) >= 2 else 0.0
        if track_duration_s <= 0:
            continue
        allowed_lag_s = float(max_lag_s)
        if not override_duration_limit:
            allowed_lag_s = min(allowed_lag_s, track_duration_s / 4.0)
        max_lag_frames = int(np.floor(allowed_lag_s * fps))
        if max_lag_frames < 1:
            continue

        lag_to_values: dict[int, list[float]] = {}
        for start_index in range(len(group) - 1):
            frame_diffs = frames[start_index + 1 :] - frames[start_index]
            valid_mask = (frame_diffs >= 1) & (frame_diffs <= max_lag_frames)
            if not np.any(valid_mask):
                continue
            displacement_vectors = coords[start_index + 1 :][valid_mask] - coords[start_index]
            squared_displacements = np.sum(displacement_vectors**2, axis=1)
            for lag_frames, squared_displacement in zip(frame_diffs[valid_mask].tolist(), squared_displacements.tolist()):
                lag_to_values.setdefault(int(lag_frames), []).append(float(squared_displacement))

        for lag_frames, values in sorted(lag_to_values.items()):
            if len(values) < int(min_displacement_pairs):
                continue
            rows.append(
                {
                    "track_id": int(track_id),
                    "lag_frames": int(lag_frames),
                    "lag_time_s": float(lag_frames / fps),
                    "msd": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=0)),
                    "sem": float(np.std(values, ddof=0) / np.sqrt(len(values))),
                    "displacement_pair_count": int(len(values)),
                    "track_length": int(len(group)),
                    "track_duration_s": track_duration_s,
                    "usable_max_lag_s": allowed_lag_s,
                    "coord_unit": group["coord_unit"].iloc[0],
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["track_id", "lag_frames"]).reset_index(drop=True)


def summarize_msd(per_track_msd: pd.DataFrame, min_displacement_pairs: int = 1) -> pd.DataFrame:
    if per_track_msd.empty:
        return pd.DataFrame()

    grouped_rows = []
    for (lag_frames, lag_time_s), group in per_track_msd.groupby(["lag_frames", "lag_time_s"]):
        displacement_pairs = int(group["displacement_pair_count"].sum())
        if displacement_pairs < int(min_displacement_pairs):
            continue
        track_count = int(group["track_id"].nunique())
        msd_values = group["msd"].to_numpy(dtype=float)
        sd = float(np.std(msd_values, ddof=0))
        grouped_rows.append(
            {
                "lag_frames": int(lag_frames),
                "lag_time_s": float(lag_time_s),
                "mean_msd": float(np.mean(msd_values)),
                "sd_msd": sd,
                "sem_msd": float(sd / np.sqrt(track_count)) if track_count > 0 else np.nan,
                "track_count": track_count,
                "displacement_pair_count": displacement_pairs,
                "coord_unit": group["coord_unit"].iloc[0],
            }
        )
    if not grouped_rows:
        return pd.DataFrame()
    return pd.DataFrame(grouped_rows).sort_values("lag_frames").reset_index(drop=True)


def compute_speed_observations(
    track_rows: pd.DataFrame,
    fps: float,
    micron_per_pixel: Optional[float],
    min_track_length: int = 5,
    include_interpolated: bool = False,
    drift_correction: bool = False,
) -> pd.DataFrame:
    prepared = prepare_msd_track_rows(
        track_rows=track_rows,
        fps=fps,
        micron_per_pixel=micron_per_pixel,
        include_interpolated=include_interpolated,
        drift_correction=drift_correction,
    )
    if prepared.empty:
        return pd.DataFrame()

    rows = []
    for track_id, group in prepared.groupby("track_id"):
        group = group.sort_values("frame").reset_index(drop=True)
        if len(group) < max(2, int(min_track_length)):
            continue
        frames = group["frame"].to_numpy(dtype=float)
        coords = group[["coord_x", "coord_y"]].to_numpy(dtype=float)
        raw_coords = group[["x", "y"]].to_numpy(dtype=float)
        for index in range(len(group) - 1):
            lag_frames = int(frames[index + 1] - frames[index])
            if lag_frames <= 0:
                continue
            dt_s = lag_frames / float(fps)
            dx = coords[index + 1, 0] - coords[index, 0]
            dy = coords[index + 1, 1] - coords[index, 1]
            distance = float(np.sqrt(dx**2 + dy**2))
            midpoint = (raw_coords[index + 1] + raw_coords[index]) / 2.0
            rows.append(
                {
                    "track_id": int(track_id),
                    "frame_start": int(frames[index]),
                    "frame_end": int(frames[index + 1]),
                    "lag_frames": lag_frames,
                    "lag_time_s": dt_s,
                    "speed": distance / dt_s,
                    "midpoint_x_px": float(midpoint[0]),
                    "midpoint_y_px": float(midpoint[1]),
                    "coord_unit": group["coord_unit"].iloc[0],
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["track_id", "frame_start"]).reset_index(drop=True)
