# Microrobot Tracking System

**English** · [简体中文](README.zh-CN.md) · [Install and run](#installation) · [Send private feedback](https://docs.google.com/forms/d/e/1FAIpQLSdrw2TUuxfJl4pZ7hjx17J7G0UuLERHxyn4YRcWcM23tD3BMw/viewform?usp=pp_url&entry.116500054=Microrobot%20Tracking%20System&hl=en)

Track individual microrobots in microscopy videos and measure how fast and how far they move. Draw a reference line to convert pixels to micrometers, mark examples, and review the resulting tracks before exporting annotated video and tables.

For tracer particles, use the **Tracer-particle MSD** workspace to plot mean squared displacement for one video or compare an active sample with a static control. Both workflows run locally in Streamlit.

The interface opens in English. Select **中文** under **Language** to switch to Simplified Chinese. Export field names and scientific plot labels stay in English for consistency across runs.

**Send private feedback** opens Google Forms in a new tab and requires an internet connection. Other visitors cannot see your response. The app does not attach videos, file names, or analysis results.

![Detections, trajectories and a mean squared displacement curve from a synthetic video](docs/preview.png)

*Example with synthetic data. The app follows 16 moving spots across 45 frames. The left panel shows detections in one frame and the right panel shows the trajectories. The curve below shows mean squared displacement at different time lags.*

## What it does

- Loads microscopy videos in `mp4`, `avi`, `mov`, `tif`, and `tiff`
- Reads frame count, FPS, duration, width, and height
- Allows manual FPS entry when metadata is unreliable
- Supports pixel-to-micron calibration from a user-drawn line
- Supports an ROI that applies to the full video
- Lets the user annotate positive and negative examples on selected frames
- Detects candidate micromotors using classical CV
- Tracks multiple objects over time
- Computes per-track and population-level motility statistics
- Exports CSV, JSON, annotated video, and plot outputs
- Optionally runs a separate tracer-particle MSD workspace for active-vs-static comparison

## Workspaces

Choose a workspace at the top of the page.

- `Microrobot Tracking`
- `Tracer-particle MSD`

Each workspace runs its analysis on demand. You can inspect the results before you export them.

## Microrobot Tracking workflow

The micromotor workflow uses a single main frame canvas plus a compact top toolbar:

- `Inspect`
- `Set fps and calibration`
- `Select ROI`
- `Select positive`
- `Select negative`

The selected mode controls what you draw on the current frame:

- Calibration mode: draw a reference line
- ROI mode: draw a whole-video analysis box
- Positive mode: draw orange sample boxes around valid micromotors
- Negative mode: draw red sample boxes around debris, bubbles, dust, or other distractors

The same main frame area is reused throughout the workflow so the user stays anchored to the video frame they are currently reviewing.

## Tracer-particle MSD workflow

**Single video readout** accepts a video or TIFF stack. Set the frame rate and enter the scale in micrometers per pixel, or leave the scale at zero for pixel units. Select **Run MSD from this video** to see the curves, inspect individual tracks, and download the tables.

**Active/static comparison** accepts two videos.

- `Active algae condition`
- `Static/no-algae control`

For each condition you can:

- load a local video or TIFF stack
- set or share FPS
- calibrate pixel-to-micron scale
- draw an ROI
- annotate positive tracer-particle examples
- annotate negative examples such as algae, aggregates, debris, and artifacts
- estimate a lightweight tracer classifier

The intended tracer objects are `0.53 um polystyrene tracer particles`, treated as diffraction-limited spots in the first MVP.

The MSD workspace then produces:

- representative frames with detections
- trajectory overlays
- spatial speed heatmaps
- active-vs-static MSD curves with SD or SEM bands

## Analysis pipeline

1. Load a microscopy video or TIFF stack
2. Confirm or enter FPS
3. Draw a calibration line and enter the real-world length
4. Optionally draw an ROI
5. Annotate positive examples on informative frames
6. Optionally annotate negative examples on one or more frames
7. Estimate an object model from the labeled boxes
8. Tune detection parameters
9. Run detection
10. Run tracking and motility analysis
11. Review overlays and summary tables
12. Export results

## Technical approach

### Detection

- Thresholding
- Background subtraction
- Contour-based filtering
- Morphology and size constraints

### Sample-guided learning

- Handcrafted features from labeled boxes
- Intensity, variance, circularity, aspect ratio, solidity, texture, and edge features
- Lightweight classifier: `RandomForestClassifier`

### Tracking

- Centroid-based association
- Hungarian matching
- Short-gap interpolation
- Simple confidence and track-quality flags

### Tracer-particle MSD

- Reuses the same local video-loading, calibration, ROI, detection, and tracking infrastructure
- Computes lag using actual frame numbers, including gaps
- Excludes interpolated tracking rows from MSD by default
- Supports optional drift correction
- Aggregates MSD by first computing per-track curves and then summary statistics across tracks

## Metrics

For each valid track, the app computes:

- instantaneous speed
- mean speed
- median speed
- maximum speed
- total path length
- net displacement
- track duration
- straightness
- directionality ratio
- tracked frame count

Population-level summaries include:

- total detections
- valid tracks
- mean speed
- median speed
- speed standard deviation
- moving fraction
- inactive fraction

## Export outputs

Each run creates a timestamped export folder containing files such as:

- `per_frame_detections.csv`
- `per_track_statistics.csv`
- `population_summary.csv`
- `calibration_metadata.json`
- `analysis_parameters.json`
- `annotated_tracking_video.mp4`
- `trajectory_overlay.png`
- `speed_histogram.png`
- `per_window_speed_statistics.csv`
- `speed_distribution_table.csv`
- `motility_ratio.png`
- `msd_plot.png` when enough trajectories are available

For a single video, the MSD export includes `tracks.csv`, `speed_observations.csv`, per-track and summary MSD tables, the analysis parameters, and plots. The two-video comparison exports the following files.

- `active_tracks.csv`
- `static_tracks.csv`
- `per_track_msd.csv`
- `msd_summary.csv`
- `msd_parameters.json`
- `representative_frames.png`
- `trajectory_comparison.png`
- `speed_heatmap_comparison.png`
- `msd_comparison.png`
- `msd_four_panel_figure.png`

## Project structure

```text
micromotor_tracker/
  app.py
  core/
    analysis.py
    calibration.py
    detection.py
    export.py
    msd.py
    tracking.py
    video_io.py
    visualization.py
  models/
    interactive_classifier.py
  utils/
    canvas_compat.py
    config.py
    geometry.py
    i18n.py
tests/
example_data/
requirements.txt
run_app.bat
README.md
```

## Installation

[Download the project ZIP](https://github.com/Neutralizer-0618/Microrobot-Tracking-System/archive/refs/heads/main.zip), extract it and open PowerShell in the folder containing `requirements.txt`. The commands below assume Python is installed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run micromotor_tracker/app.py
```

Or on Windows:

```powershell
.\run_app.bat
```

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Limitations

- The ROI is limited to a rectangle
- The classifier relies on a small set of labeled examples and handcrafted features
- Dense overlaps and frequent occlusions can still reduce tracking quality
- The review workflow does not yet include advanced annotation management or manual track editing
- TIFF stacks generally still require manual FPS confirmation
- The tracer-particle heatmap currently bins in image-space pixels while reporting speed in calibrated units when calibration is available
- The first MSD implementation assumes approximately stationary imaging scale and does not yet include batch multi-video comparison

## Future improvements

- Polygon ROI support
- Better annotation management and editing tools
- Stronger background modeling
- Batch processing for multiple videos
- More review and QA tools for trajectories
- Optional deep-learning detector support once labeled data is available
