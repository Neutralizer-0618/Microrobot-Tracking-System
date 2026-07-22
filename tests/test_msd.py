import unittest

import numpy as np
import pandas as pd

from micromotor_tracker.core.msd import (
    compute_per_track_msd,
    should_run_msd_pipeline,
    summarize_msd,
)


def _brownian_tracks(
    *,
    seed: int,
    track_count: int,
    frame_count: int,
    fps: float,
    diffusion_coefficient: float,
    drift_velocity: tuple[float, float] = (0.0, 0.0),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    step_sigma = np.sqrt(2.0 * diffusion_coefficient * dt)
    rows = []
    for track_id in range(1, track_count + 1):
        x = 0.0
        y = 0.0
        rows.append({"track_id": track_id, "frame": 0, "x": x, "y": y, "interpolated": False})
        for frame in range(1, frame_count):
            x += rng.normal(loc=drift_velocity[0] * dt, scale=step_sigma)
            y += rng.normal(loc=drift_velocity[1] * dt, scale=step_sigma)
            rows.append({"track_id": track_id, "frame": frame, "x": x, "y": y, "interpolated": False})
    return pd.DataFrame(rows)


class MSDTests(unittest.TestCase):
    def test_stationary_particles_have_zero_msd(self):
        track_rows = pd.DataFrame(
            [
                {"track_id": 1, "frame": 0, "x": 5.0, "y": 3.0, "interpolated": False},
                {"track_id": 1, "frame": 1, "x": 5.0, "y": 3.0, "interpolated": False},
                {"track_id": 1, "frame": 2, "x": 5.0, "y": 3.0, "interpolated": False},
                {"track_id": 1, "frame": 3, "x": 5.0, "y": 3.0, "interpolated": False},
                {"track_id": 2, "frame": 0, "x": 1.0, "y": 1.0, "interpolated": False},
                {"track_id": 2, "frame": 1, "x": 1.0, "y": 1.0, "interpolated": False},
                {"track_id": 2, "frame": 2, "x": 1.0, "y": 1.0, "interpolated": False},
                {"track_id": 2, "frame": 3, "x": 1.0, "y": 1.0, "interpolated": False},
            ]
        )
        per_track = compute_per_track_msd(
            track_rows,
            fps=10.0,
            micron_per_pixel=1.0,
            max_lag_s=0.2,
            min_track_length=4,
            override_duration_limit=True,
        )
        summary = summarize_msd(per_track, min_displacement_pairs=1)
        self.assertTrue((summary["mean_msd"] == 0.0).all())

    def test_brownian_motion_matches_four_d_t(self):
        fps = 20.0
        diffusion_coefficient = 0.5
        track_rows = _brownian_tracks(
            seed=42,
            track_count=120,
            frame_count=160,
            fps=fps,
            diffusion_coefficient=diffusion_coefficient,
        )
        per_track = compute_per_track_msd(track_rows, fps=fps, micron_per_pixel=1.0, max_lag_s=0.4, min_track_length=20)
        summary = summarize_msd(per_track, min_displacement_pairs=1)
        lag_row = summary[summary["lag_frames"] == 4].iloc[0]
        expected = 4.0 * diffusion_coefficient * lag_row["lag_time_s"]
        self.assertAlmostEqual(lag_row["mean_msd"], expected, delta=expected * 0.35)

    def test_brownian_plus_drift_matches_four_d_t_plus_v2_t2(self):
        fps = 20.0
        diffusion_coefficient = 0.3
        drift_velocity = (1.5, 0.0)
        track_rows = _brownian_tracks(
            seed=7,
            track_count=120,
            frame_count=180,
            fps=fps,
            diffusion_coefficient=diffusion_coefficient,
            drift_velocity=drift_velocity,
        )
        per_track = compute_per_track_msd(track_rows, fps=fps, micron_per_pixel=1.0, max_lag_s=0.5, min_track_length=20)
        summary = summarize_msd(per_track, min_displacement_pairs=1)
        lag_row = summary[summary["lag_frames"] == 5].iloc[0]
        lag_time = lag_row["lag_time_s"]
        expected = 4.0 * diffusion_coefficient * lag_time + (drift_velocity[0] ** 2 + drift_velocity[1] ** 2) * (lag_time**2)
        self.assertAlmostEqual(lag_row["mean_msd"], expected, delta=expected * 0.35)

    def test_missing_frames_and_interpolated_rows_use_actual_frame_differences(self):
        track_rows = pd.DataFrame(
            [
                {"track_id": 1, "frame": 0, "x": 0.0, "y": 0.0, "interpolated": False},
                {"track_id": 1, "frame": 1, "x": 1.0, "y": 0.0, "interpolated": False},
                {"track_id": 1, "frame": 2, "x": 2.0, "y": 0.0, "interpolated": True},
                {"track_id": 1, "frame": 3, "x": 3.0, "y": 0.0, "interpolated": False},
                {"track_id": 1, "frame": 4, "x": 4.0, "y": 0.0, "interpolated": False},
                {"track_id": 2, "frame": 0, "x": 0.0, "y": 0.0, "interpolated": False},
                {"track_id": 2, "frame": 2, "x": 2.0, "y": 0.0, "interpolated": False},
                {"track_id": 2, "frame": 4, "x": 4.0, "y": 0.0, "interpolated": False},
                {"track_id": 2, "frame": 6, "x": 6.0, "y": 0.0, "interpolated": False},
            ]
        )

        per_track_no_interp = compute_per_track_msd(
            track_rows,
            fps=10.0,
            micron_per_pixel=1.0,
            max_lag_s=0.6,
            min_track_length=3,
            include_interpolated=False,
            override_duration_limit=True,
        )
        self.assertIn(2, per_track_no_interp["lag_frames"].unique().tolist())
        self.assertNotIn(1, per_track_no_interp[per_track_no_interp["track_id"] == 2]["lag_frames"].unique().tolist())

        per_track_with_interp = compute_per_track_msd(
            track_rows,
            fps=10.0,
            micron_per_pixel=1.0,
            max_lag_s=0.6,
            min_track_length=3,
            include_interpolated=True,
            override_duration_limit=True,
        )
        self.assertIn(1, per_track_with_interp[per_track_with_interp["track_id"] == 1]["lag_frames"].unique().tolist())

    def test_tracking_workspace_does_not_trigger_msd_pipeline(self):
        self.assertFalse(should_run_msd_pipeline("Microrobot Tracking", True))
        self.assertFalse(should_run_msd_pipeline("Tracer-particle MSD", False))
        self.assertTrue(should_run_msd_pipeline("Tracer-particle MSD", True))


if __name__ == "__main__":
    unittest.main()
