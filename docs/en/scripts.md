# Running the scripts from the command line

[**English**](scripts.md) | [Русский](../ru/scripts.md)

The GUI is the recommended way to process videos, but every step can also be
executed from the command line. This is useful for batch processing, for running
on a server and for debugging.

## Table of contents

* [1. Before you start](#1-before-you-start)
* [2. Pipeline overview](#2-pipeline-overview)
* [3. Step 1: detection](#3-step-1-detection)
* [4. Step 2: real coordinates (only for speed and traffic)](#4-step-2-real-coordinates-only-for-speed-and-traffic)
* [5. Step 3: tracking](#5-step-3-tracking)
* [6. Step 4: analysis](#6-step-4-analysis)
* [7. Where the results appear](#7-where-the-results-appear)
* [8. Notes and limitations](#8-notes-and-limitations)

## 1. Before you start

Activate the virtual environment:

```bash
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate.bat         # Windows
```

All commands below are written for the project root (the folder with `README.md`).

> **Windows:** use forward slashes in paths (`D:/ant_data/video.mp4`) or put the
> path in quotes. The scripts split paths by `/`, forward slashes work in every
> Windows API and avoid the escaping problems of `\`.

Every script can be started directly (`python detection/yolo/detect.py ...`) —
it adds the project root to `sys.path` itself, so the internal imports work.

## 2. Pipeline overview

```
video.mp4
   │
   ├─ 1. detect.py                → video.txt (+ video_pred.mp4)
   │     universal_RCNN_test.py   → video.yml (+ video_pred.mp4)
   │
   ├─ 2. from_pixels_to_real_coords.py --action GM   (points → matrix)
   │     from_pixels_to_real_coords.py --action T    (optional: real coordinates)
   │
   ├─ 3. ekf_tracker_test.py      → <video>/tmp/video_tracks.txt
   │                                <video>/results/video_real_tracks.mp4
   │
   └─ 4. dynamic_density.py  |  mean_speed.py  |  traffic_intensity.py
```

Step 2 is only needed when the result must be in metres (`mean speed`,
`traffic intensity`). Dynamic density works in pixels.

The detector always processes the frame in **12 crops** (3 × 4 with overlapping
borders). This is not an optimisation switch: the models were trained on crops of
this size. If you change `--splits_vertical` / `--splits_horizontal`, the accuracy
drops.

## 3. Step 1: detection

### YOLOv8 (fast)

```bash
python detection/yolo/detect.py \
    --test_data_path /home/user/ant_data/arena_01.mp4 \
    --model_path best_model/polygon_yolo/weights/best.pt \
    --conf_threshold 0.3 \
    --iou_threshold 0.7 \
    --nms_threshold 0.3 \
    --splits_vertical 3 \
    --splits_horizontal 4 \
    --save_vis True
```

Outputs next to the video:

* `arena_01.txt` — one line per detected ant per frame (frame number, box, two
  keypoints, score);
* `arena_01_pred.mp4` — the video with the drawn detections (`--save_vis True`).

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--conf_threshold` | `0.3` | minimum confidence of a box |
| `--iou_threshold` | `0.7` | IoU threshold of the detector NMS |
| `--nms_threshold` | `0.3` | merging of boxes in the overlapping crop borders |
| `--overlay_w`, `--overlay_h` | `60`, `30` | width/height of the overlapping border in pixels |
| `--splits_vertical`, `--splits_horizontal` | `2`, `2` | number of crops; **use 3 and 4** for the released models |
| `--save_vis` | `True` | `False` — do not write the video, only the `.txt` |

The script also accepts a single image (`.jpg`, `.png`) and a folder of images.

### Keypoint R-CNN / ResNet (slower, more accurate)

```bash
python detection/resnet/universal_RCNN_test.py \
    --test_data_path /home/user/ant_data/arena_01.mp4 \
    --model_path best_model/resnet_best.pth \
    --conf_threshold 0.7 \
    --nms_threshold 0.15 \
    --iou_threshold 0.1 \
    --splits_vertical 3 \
    --splits_horizontal 4 \
    --draw_targets False
```

Outputs: `arena_01.yml` and (with `--draw_targets False` and `--save_vis` logic
inside) the annotated video. `--draw_targets True` draws the ground truth and is
only meaningful for labelled images.

## 4. Step 2: real coordinates (only for speed and traffic)

### 4.1. Build the transformation matrix

```bash
python analysis/from_pixels_to_real_coords.py \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --num_points 10 \
    --action GM
```

A window with the first frame opens:

1. double left click — add a point;
2. double click with the middle button — remove the last point;
3. for every point type its real coordinates (in metres) when asked;
4. **Enter** — save, **Esc** — cancel.

Result:

* `arena_01_real_coords.yml` — the pixel ↔ real coordinates pairs;
* `arena_01_matrix.yml` — the perspective transformation matrix.

At least 4 points are required, 8–12 give a better result. Points should cover
the whole area and must not lie on one line.

### 4.2. Convert the detections

```bash
python analysis/from_pixels_to_real_coords.py \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --action T
```

Creates `arena_01_real_coords.yml` with the detections converted to metres
(the file with the point pairs is no longer needed at this stage).

## 5. Step 3: tracking

```bash
python tracking/ekf_tracker_test.py \
    --yaml_path /home/user/ant_data/arena_01_real_coords.yml \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --min_score 0.8 \
    --visualisation True \
    --model_name yolo \
    --type_of_background polygon
```

For dynamic density without real coordinates, pass the detection file directly:

```bash
python tracking/ekf_tracker_test.py \
    --yaml_path /home/user/ant_data/arena_01.txt \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --min_score 0.8
```

Outputs:

* `arena_01/tmp/arena_01_tracks.txt` — trajectories;
* `arena_01/results/arena_01_real_tracks.mp4` — video with the tracks.

| Option | Default | Meaning |
| --- | --- | --- |
| `--min_score` | `0.8` | minimum confidence for a detection to be tracked |
| `--visualisation` | `True` | `False` — only the text file, faster |
| `--check_status` | `False` | colour tracks by status (confirmed / not confirmed) |
| `--model_name` | `yolo` | `yolo` or `resnet` (different motion parameters) |
| `--type_of_background` | `polygon` | `polygon` or `natural` |

## 6. Step 4: analysis

### 6.1. Dynamic density

Select the counting area (4 points, Enter to confirm):

```bash
python analysis/density_area.py --video_path /home/user/ant_data/arena_01.mp4
```

Creates `plos.yml` next to the video. Then:

```bash
python analysis/dynamic_density.py \
    --tracks_path /home/user/ant_data/arena_01/tmp/arena_01_tracks.txt \
    --coord_yaml /home/user/ant_data/plos.yml \
    --input_video_path /home/user/ant_data/arena_01.mp4
```

Output: `dynamic_density.png` next to the video. The optional `--csv_path`
adds a manual-count curve for comparison.

### 6.2. Mean speed

After steps 1–3 with real coordinates:

```bash
python analysis/mean_speed.py \
    --tracks_path /home/user/ant_data/arena_01/tmp/arena_01_tracks.txt
```

Output: `arena_01/results/arena_01_speed.xlsx` — one row per ant with the path
length, stop time, travel time and mean speeds.

### 6.3. Traffic intensity

Requires the matrix (step 2) and the tracks (step 3):

```bash
python analysis/traffic_intensity.py \
    --video_path /home/user/ant_data/arena_01.mp4
```

Select **two points** that define the counting line. The script prints the
intensity for every minute and saves `arena_01/results/arena_01_dynamic_intensity.png`.

## 7. Where the results appear

| File | Created by | Content |
| --- | --- | --- |
| `<video>.txt` | `detect.py` | raw detections (YOLO) |
| `<video>.yml` | `universal_RCNN_test.py` | raw detections (ResNet) |
| `<video>_pred.mp4` | both detectors | video with boxes and keypoints |
| `<video>_real_coords.yml` | `from_pixels_to_real_coords.py` | points (GM) or detections in metres (T) |
| `<video>_matrix.yml` | `from_pixels_to_real_coords.py --action GM` | perspective matrix |
| `<video>/tmp/<video>_tracks.txt` | `ekf_tracker_test.py` | trajectories |
| `<video>/results/<video>_real_tracks.mp4` | `ekf_tracker_test.py` | video with tracks |
| `<video>/results/<video>_speed.xlsx` | `mean_speed.py` | speed table |
| `dynamic_density.png` | `dynamic_density.py` | density graph |
| `<video>/results/<video>_dynamic_intensity.png` | `traffic_intensity.py` | traffic graph |

## 8. Notes and limitations

* **Reuse the intermediate files.** If `<video>.txt` already exists, skip step 1
  and pass it to the tracker. The GUI does this automatically.
* **Long videos.** Detection is the slowest step; on a CPU a 10-minute video can
  take several hours. Use YOLO or a GPU.
* **Accuracy threshold.** `--min_score` of the tracker is intentionally higher
  than the detector threshold (`0.8` vs `0.3`). Lower it only if ants are lost.
* **File names** must not contain spaces, `/`, `'`, `"` or `_`, and should use
  Latin letters only.
* **Output overwriting.** Running step 4 again with another area overwrites the
  previous graph. Copy the results you want to keep.
