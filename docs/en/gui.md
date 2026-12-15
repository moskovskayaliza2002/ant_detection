# Using the desktop application

[**English**](gui.md) | [Русский](../ru/gui.md)

The desktop application (**Ant behavior analyzer**) is the easiest way to process
videos: it takes care of detection, tracking and the chosen analysis, and saves
the results next to the video.

![Main window](../../assets/images/main_window.png)

## Table of contents

* [1. Launch](#1-launch)
* [2. Choosing the model and the background](#2-choosing-the-model-and-the-background)
* [3. General rules](#3-general-rules)
* [4. Queues, progress and finish time](#4-queues-progress-and-finish-time)
* [5. Dynamic density](#5-dynamic-density)
* [6. Traffic intensity](#6-traffic-intensity)
* [7. Mean speed](#7-mean-speed)
* [8. What is saved and where](#8-what-is-saved-and-where)

## 1. Launch

* Windows: double-click `installers\run_gui.bat` (see [Installation on Windows](install-windows.md)).
* Ubuntu: `./installers/run_gui.sh` (see [Installation on Ubuntu](install-ubuntu.md)).

The window can also be started manually from the project root:

```bash
.venv/bin/python gui/desktop.py        # Linux
.venv\Scripts\python.exe gui\desktop.py  # Windows
```

The first start takes 10–30 seconds: PyTorch and the model are loaded into memory.

## 2. Choosing the model and the background

Two detectors are available (menu **Model**):

| Model | Speed | Accuracy | When to use |
| --- | --- | --- | --- |
| **YOLOv8-pose** | fast | good | experiments, long videos, weak computers |
| **Keypoint R-CNN (ResNet-50)** | slow | higher | final processing, difficult frames |

The menu **Type of background** tells the tracker which motion model to use:

* **Polygon** — ants on a flat artificial arena (polygon), the usual case;
* **Natural** — ants on a contrasting natural substrate. **Only the YOLO model is
  available for this background.**

The detection thresholds are model-specific and are taken from the original
scripts: **YOLO** uses confidence `0.3` and NMS IoU `0.7`, **ResNet** uses
confidence `0.7` and NMS IoU `0.1` (with `0.15` when merging the overlapping
crops). The stricter ResNet values prevent duplicate boxes and false positives.

When a model and a background are selected, the program fills the path to the
corresponding weights from `best_model/` automatically. The path can be changed
manually in the form or chosen with the **open...** button.

## 3. General rules

### 3.1. File names

The full path to the video must be in Latin letters, without the characters
`/ ' " _` and **without spaces**. For example:

```
D:\ant_data\2024_06_12\arena_01.mp4
```

### 3.2. Supported videos

`*.mp4` and `*.MOV`. The frame rate is read from the file and used for all time
calculations.

### 3.3. One folder per video

For every processed video a folder with the same name is created next to it:

```
arena_01.mp4
arena_01/
├── results/     # final results: video with tracks, graph or Excel table
└── tmp/         # intermediate files: detections, tracks, transformation matrix
```

Do not delete `tmp/`: if the same video is processed again (with another task),
detections and tracks are reused and the processing is much faster.

## 4. Queues, progress and finish time

Each tab is a queue of tasks of one type. Three buttons are the same everywhere:

* **Add to queue** — opens the parameter form. After filling it in, the task is
  added to the queue.
* **Change the queue** — changes the processing order. Click the number in the
  right column of the opened window and type a new one. There should be no zeros
  or duplicate numbers left.

  ![Reorder queue](../../assets/images/reorder.png)

* **Start/terminate** — starts the queue. Pressing it again asks for confirmation:
  the current video is finished, the next ones are not started (safe interruption).
  To stop immediately, close the window or press `Ctrl+C` in the terminal.

The queue table has these columns:

| Column | Meaning |
| --- | --- |
| № | Position in the queue |
| Video | File being processed |
| Tasks | `D + DD` — detection + dynamic density, `DD` — analysis only (detections already exist) |
| Progress | Percentage of frames processed by the detector, then the current stage (`Tracking...`, `Analysis...`) |
| Start time | When the task started |
| Advance finish time | Predicted finish time |
| Status | `Waiting`, `In progress`, `Finished`, `Interrupted` |

**How the finish time is calculated.** The program measures the real processing
speed and updates the prediction while the task is running:

* the detection speed is measured from the frames already processed;
* the tracking speed is measured in the same way and reported by the tracker for
  every frame;
* predicted finish time = current time + remaining detection time + remaining
  tracking time.

The prediction becomes accurate after the first few frames and is refreshed at
most once per second. The very first value is a rough estimate based on the
selected model, so do not worry if it changes a lot during the first minute.

## 5. Dynamic density

Dynamic density is the number of ants in a selected area per unit of time.

![Dynamic density form](../../assets/images/dynamic_density.png)

1. Open the tab **Dynamic density** and press **Add to queue**.
2. Choose the video in the top line (or type the path).
3. The video starts playing. Put **exactly four points** that limit the counting
   area: double left click — add a point, double click with the middle button —
   remove the last point. The four points are connected into a polygon.
   Use **Clean current area** to draw it again.
4. Check the model path (it is filled automatically).
5. Optionally specify a path to existing detections — this speeds up the processing.
   If the video was already processed on this computer, the detections are found
   automatically.
6. Uncheck **save video with tracks** if you are short of memory or want a faster run.
7. Press **Add to queue**.

Result: `results/<video>_dynamic_density.png` — a graph of density over time.

## 6. Traffic intensity

Traffic intensity is the average number of ants crossing a line per minute, in
both directions.

![Traffic intensity form](../../assets/images/traffic_intensity.png)

1. Open the tab **Traffic intensity** and press **Add to queue**.
2. Choose the video.
3. Put **exactly two points** that define the counting line (the same double-click
   controls as above). **Clean current line** removes the line.
4. Check the model path.
5. Optionally set the path to existing detections.
6. Add the task to the queue.

Result: `results/<video>_traffic_intensity.png` — a graph and the calculated value.

## 7. Mean speed

Mean speed requires real-world coordinates: at least four points with known
distances, which are used to build the perspective transformation (homography).

![Mean speed form](../../assets/images/mean_speed.png)

1. Open the tab **Mean speed** and press **Add to queue**.
2. Choose the video.
3. Put **at least four points** on the frame. When four points are placed, the
   button **Assign points** becomes active — press it and enter the real
   coordinates of every point.

   ![Assign points](../../assets/images/assign_points.png)

4. Check the model path.
5. Optionally set the path to existing detections.
6. Add the task to the queue.

Result: `results/<video>_speed.xlsx` — a table with the speed of every ant:

| Ant | Color (hex) | Tracking start time (s) | Path length (m) | Stop time (s) | Travel time (s) | Mean speed with stops (m/s) | Mean speed without stops (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |

The cells of the second column are coloured with the same colour as the track of
the corresponding ant in the result video.

> Without the coordinate assignment the speed is calculated in pixels — always
> use **Assign points** if you need metres and metres per second.

## 8. What is saved and where

For the video `arena_01.mp4`:

```
arena_01/
├── results/
│   ├── arena_01_real_tracks.mp4          # video with tracks (if enabled)
│   ├── arena_01_dynamic_density.png      # dynamic density
│   ├── arena_01_traffic_intensity.png    # traffic intensity
│   └── arena_01_speed.xlsx               # mean speed
└── tmp/
    ├── arena_01.txt                      # raw detections
    ├── arena_01.yml                      # detections with metadata
    ├── arena_01_matrix.yml               # perspective transformation matrix
    ├── arena_01_real_coords.yml          # detections in real coordinates
    ├── arena_01_tracks.txt               # trajectories
    └── arena_01_plos.yml                 # selected area
```

The content of `tmp/` can be reused by the command-line scripts, see
[Running scripts](scripts.md).
