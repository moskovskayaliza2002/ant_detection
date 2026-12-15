# Developer guide

[**English**](developers.md) | [Русский](../ru/developers.md)

This page is for people who will extend the project: it describes the repository
layout, the conventions, the internal structure of the GUI and the parameters of
every script.

## Table of contents

* [1. Repository structure](#1-repository-structure)
* [2. How the code is organised](#2-how-the-code-is-organised)
* [3. GUI internals](#3-gui-internals)
* [4. Script reference](#4-script-reference)
* [5. Where to change the behaviour](#5-where-to-change-the-behaviour)
* [6. Building the Windows executable](#6-building-the-windows-executable)
* [7. Checks before committing](#7-checks-before-committing)

## 1. Repository structure

```
ant_detection/
├── README.md                     # landing page (English)
├── README.ru.md                  # landing page (Russian)
├── .gitignore
├── docs/
│   ├── en/                       # gui, install-windows, install-ubuntu, install-cuda,
│   │                             # scripts, training, labeling, models, developers
│   └── ru/                       # the same pages in Russian
├── gui/
│   ├── desktop.py                # the PyQt5 application (entry point)
│   ├── antBehaviorAnalyzer.ui    # Qt Designer form: main window
│   ├── DynamicDensityParam.ui    # Qt Designer form: dynamic density task
│   ├── MeanSpeed.ui              # Qt Designer form: mean speed task
│   ├── TrafficIntensity.ui       # Qt Designer form: traffic intensity task
│   └── ant.ico                   # application icon
├── detection/
│   ├── yolo/
│   │   ├── detect.py             # inference: video / image / folder
│   │   ├── train.py              # training from a hyp.yaml
│   │   ├── validate.py           # mAP + keypoint error
│   │   ├── intersection_yolo.py  # crop dataset into 12 parts
│   │   ├── augmentation_yolo.py  # dataset augmentation
│   │   ├── data_gen.py           # synthetic frames from a video
│   │   └── detect_single_image.py # demo: one image → predictions dict
│   └── resnet/
│       ├── RCNN_model.py         # model + training loop (entry point)
│       ├── universal_RCNN_test.py# inference (entry point)
│       ├── universal_intersection.py # crop dataset into parts
│       ├── train.py              # generic torchvision training script
│       ├── engine.py             # train/evaluate one epoch
│       ├── coco_eval.py          # COCOeval with 2 keypoints
│       ├── coco_utils.py         # COCO helpers
│       ├── transforms.py         # torchvision transforms
│       ├── presets.py            # torchvision presets
│       ├── group_by_aspect_ratio.py
│       └── utils.py
├── tracking/
│   ├── ekf.py                    # extended Kalman filter, multiEKF class
│   ├── ekf_linear_sum_assignment.py # alternative data association
│   └── ekf_tracker_test.py       # tracking entry point
├── analysis/
│   ├── dynamic_density.py        # dynamic density + graph
│   ├── mean_speed.py             # speed table (xlsx)
│   ├── traffic_intensity.py      # traffic intensity
│   ├── from_pixels_to_real_coords.py # homography: points → matrix → transform
│   ├── density_area.py           # select the counting area (4 points)
│   ├── speed_in_area.py          # select an area for corrected speed
│   └── stats2.py                 # confidence interval helpers
├── tools/
│   ├── parser.py                 # Label Studio JSON → boxes/keypoints
│   ├── mean_error.py             # keypoint error on a dataset
│   ├── matching_images.py        # match frames of two videos with an Excel table
│   ├── mAP_like_resnet.py        # mAP computed in the ResNet annotation format
│   ├── parse_speed.py            # batch re-calculation of speed results
│   ├── bridge_draw.py            # small PyQt tool for drawing bridges
│   └── cli.py                    # str2bool and other CLI helpers
├── installers/
│   ├── requirements-win.txt      # runtime + PyInstaller (Windows)
│   ├── requirements-linux.txt    # runtime (Linux)
│   ├── install_windows.bat/.ps1  # Windows installer
│   ├── install_ubuntu.sh         # Linux installer
│   ├── run_gui.bat/.sh           # start the GUI from .venv
│   ├── build_exe_windows.bat     # PyInstaller build
│   └── reference/                # old pip freeze dumps (for reference only)
├── assets/images/                # screenshots and diagrams for the documentation
├── best_model/                   # downloaded weights (git-ignored)
└── .venv/                        # virtual environment (git-ignored)
```

## 2. How the code is organised

The top-level folders are Python **packages**. Every script imports the others by
absolute name:

```python
from detection.yolo.detect import frame_cropped
from tracking.ekf import multiEKF
from analysis.from_pixels_to_real_coords import read_matrix
```

Each entry point starts with a small header that makes the project root importable
when the file is started directly (`python detection/yolo/detect.py ...`):

```python
import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
```

Rules to keep:

* new folder with `.py` files → add an empty `__init__.py`;
* use absolute imports (`from detection... import ...`), never flat sibling
  imports (`from detect import ...`) — two files with the same name exist
  (`train.py` in `yolo` and in `resnet`);
* entry points that are meant to be executed directly need the header above
  (the number of `os.path.dirname` calls equals the nesting depth);
* modules that are only imported (for example `analysis/mean_speed.py` imported
  by the GUI) still keep the header: it is harmless and lets you test them alone.

The GUI adds the project root in the same way, so `python gui/desktop.py` works
from any working directory.

## 3. GUI internals

`gui/desktop.py` is a single file of ~1900 lines. The important parts:

| Class | Responsibility |
| --- | --- |
| `MainForm` | main window, three queues (`tableWidget`, `tableWidget_2`, `tableWidget_3`), starts the tasks |
| `DensityForm`, `TrafficForm`, `SpeedForm` | parameter dialogs with a video player and point selection |
| `VideoProcessingThread` (QThread) | runs the detector frame by frame, emits `progress_signal(int)` |
| `TrackingAnalysisThread` (QThread) | converts coordinates, runs the tracker and the analysis, emits `progress_signal(str)` and `tracking_progress_signal(int, int)` |
| `ReorderClass` | changes the queue order |
| `TaskEstimate` | estimates the "Advance finish time" column |

### Task flow

```
next_task_dd() / next_task_ms() / next_task_ti()
        │
        ├─ "D + XX": VideoProcessingThread → (finished_signal) → TrackingAnalysisThread
        └─ "XX"    : TrackingAnalysisThread
                          │
                          ├─ change_detections_to_real()
                          ├─ proseed_tracking(..., progress_callback)
                          └─ analysis (density / speed / traffic) → signal to MainForm
```

### Progress and finish time

* `VideoProcessingThread.progress_var` counts processed **video frames** and is
  emitted after every frame.
* `MainForm.update_progress()` converts it to a percentage (clamped to 100) and
  feeds `TaskEstimate.update_detection()`.
* `TrackingAnalysisThread` passes `self._report_tracking_progress` to
  `proseed_tracking()`; the tracker calls it for every frame and the GUI updates
  `TaskEstimate.update_tracking()`.
* `TaskEstimate.finish_time()` = now + remaining detection time + remaining
  tracking time, where the rates are **measured** from the processed frames.
  The previous version used the hard-coded `TimeSteps` constants (all zeros
  except the detection one) and multiplied the tracking time by the number of
  crops, so the predicted finish was wrong; the class was replaced.
* The cell is refreshed at most once per second (`update_finish_time()`).

### Paths

`APP_DIR` — the folder with `desktop.py` (the `.ui` files are loaded from there),
`PROJECT_ROOT` — its parent, `MODEL_DIR` — `PROJECT_ROOT/best_model`.
In a PyInstaller build `APP_DIR` becomes `sys._MEIPASS` and `PROJECT_ROOT` — the
folder of the executable, so the same code works in both cases.

### Tracker parameters per model and background

The menus **Model** (Yolo / ResNet) and **Type of background** (Polygon / Natural)
select the Kalman filter parameters. The chain is:
`MainForm.set_model / set_background` → `Models_parameters` →
`TrackingAnalysisThread` → `proseed_tracking(..., model_name, type_of_background)` →
`change_global_var()` in `tracking/ekf_tracker_test.py` (R, Q, mh) and in
`tracking/ekf.py` (V0, W0, track confirmation steps).

| Parameter | YOLO + polygon | YOLO + natural | ResNet + polygon | ResNet + natural |
| --- | --- | --- | --- | --- |
| `R_diag` (measurement noise) | 0.0917, 0.0592, 0.83 | same | 0.0028, 0.0014, 0.62 | same |
| `Q` diagonal (process noise) | 0.09, 0.09, 0.01, 0.006, 0.002 | same | 0.002, 0.002, 0.1, 0.0001, 0.0001 | same |
| `mh` (association gate) | 1.7 | 1.5 | 1.7 | 1.5 |
| `V0` (reference speed) | 0.0065 m/s | same | 0.003 m/s | same |
| `W0` (reference angular speed) | 2.2 rad/s | same | 2.0 rad/s | same |
| Conf / Unconf / Del steps | 25 / 15 / 40 | same | 30 / 10 / 30 | same |

When the video has no perspective calibration (identity matrix), `V0` is replaced by
the speed measured on the video itself (see `estimate_velocity_reference`), because
the metric value would be thousands of times smaller than one pixel.

## 4. Script reference

Legend: *CLI* — can be started as `python <path> --help`, *lib* — imported by
other modules only.

### detection/yolo/detect.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--test_data_path` | `''` | video, image or folder of images |
| `--model_path` | `/home/ubuntu/yolo8/Run/Training/weights/best.pt` | `.pt` weights |
| `--conf_threshold` | `0.3` | box confidence |
| `--iou_threshold` | `0.7` | IoU for the detector NMS |
| `--nms_threshold` | `0.3` | IoU for merging boxes in the crop overlaps |
| `--save_vis` | `True` | write the annotated video/image |
| `--overlay_w` | `60` | width of the crop overlap, px |
| `--overlay_h` | `30` | height of the crop overlap, px |
| `--splits_vertical` | `2` | number of crops horizontally (use 3 for the released models) |
| `--splits_horizontal` | `2` | number of crops vertically (use 4) |

Outputs: `<name>.txt` with detections, `<name>_pred.mp4` / `_pred.png` with
visualisation, `predictions/` for a folder of images.
Key functions: `frame_analysis`, `frame_cropped`, `video_cropped`,
`batch_of_cropped_images`, `get_out_kp_bb`, `iou_filter`.

### detection/yolo/train.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--hyp_yaml` | `hyp.yaml` | YAML with the ultralytics training arguments (see [Training](training.md)) |

Outputs: `runs/<name>/weights/best.pt`, `last.pt`, metrics.

### detection/yolo/validate.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--data_yaml` | `''` | dataset YAML |
| `--model_path` | `''` | weights |
| `--conf` | `0.5` | confidence threshold |
| `--iou` | `0.6` | NMS IoU |
| `--split` | `val` | `train`, `val` or `test` |

Outputs: `mAP50-95`, `mAP50`, `mAP75`, mean keypoint and angle error.

### detection/yolo/intersection_yolo.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--old_root` | `/home/ubuntu/yolo8/data/dataset` | parsed dataset (`images`, `bboxes`, `keypoints`) |
| `--new_root` | `/home/ubuntu/yolo8/data/cropped` | output folder |
| `--overlay_w` / `--overlay_h` | `60` / `30` | overlap, px |
| `--splits_vertical` / `--splits_horizontal` | `2` / `2` | number of crops |

Outputs: cropped images with matched annotations.

### detection/yolo/augmentation_yolo.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--original_data` | `''` | source dataset |
| `--final_train_data` | `''` | output dataset |
| `--epoch` | `40` | how many times to repeat the crop loop |

### detection/yolo/data_gen.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--video_path` | `''` | source video |
| `--data_path` | `''` | dataset to extend |
| `--pref` | `''` | prefix of the generated file names |

Generates synthetic frames (three consecutive frames merged per channel) to
increase the dataset.

### detection/yolo/detect_single_image.py — lib / demo

`detect(image, model_path, conf_thresh, iou_thresh, device=None)` →
`{'bboxes', 'keypoints', 'scores'}`;
`visualize(image, predictions, show_flag=False)` → image with drawings.

### detection/resnet/RCNN_model.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `root_path` | `/home/ubuntu/ant_detection/new_dataset` | folder with `Train_data` and `Test_while_train_data` |
| `num_epoch` | `100` | epochs |
| `train_batch_size` / `test_batch_size` | `32` / `4` | batch sizes |
| `device` | `gpu` | `cpu` or `gpu` |
| `optim` | `sgd` | optimiser |
| `learning_rate` | `0.0001` | learning rate |
| `weight_decay` | `0.00005` | L2 penalty |
| `lr_step` | `20` | step of the learning rate scheduler |
| `augmentation` | `True` | use albumentations |

Outputs: weights in a folder named after the start time; `get_model(num_classes, weights)`
is used by the GUI and by `universal_RCNN_test.py`.

> Note: `RCNN_model.py` uses positional `argparse` arguments, so they are passed
> without `--`, exactly in the order above.

### detection/resnet/universal_RCNN_test.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--test_data_path` | sample video | video, image or folder |
| `--model_path` | sample `.pth` | weights |
| `--draw_targets` | `False` | draw the ground truth (images only) |
| `--conf_threshold` | `0.7` | box confidence |
| `--nms_threshold` | `0.15` | NMS in the crop overlaps |
| `--iou_threshold` | `0.1` | box IoU |
| `--overlay_w` / `--overlay_h` | `60` / `30` | crop overlap |
| `--splits_vertical` / `--splits_horizontal` | `3` / `2` | number of crops |

Outputs: `<name>.yml` with detections, `<name>_pred.mp4`.
Key functions: `frame_analysis_resnet`, `frame_cropped_resnet`.

### detection/resnet/universal_intersection.py — CLI

Same parameters as `intersection_yolo.py`; crops the dataset for ResNet.

### detection/resnet/train.py, engine.py, coco_eval.py, coco_utils.py, transforms.py, presets.py, group_by_aspect_ratio.py, utils.py — lib

These files come from the torchvision references. `coco_eval.py` is patched for
two keypoints (see [Training](training.md)). Do not rename them: `engine.py` and
`RCNN_model.py` import each other by name.

### tracking/ekf.py — lib

`multiEKF(ants, R_diag, Q, dt, mh, P_limit, W, H, frame_no, inv_matrix, check_status, model_name)`
— one extended Kalman filter per ant, nearest-neighbour association, track
confirmation, `write_tracks(path)`, `draw_tracks_cv2(image)`.

### tracking/ekf_linear_sum_assignment.py — lib

Alternative association (Hungarian algorithm through
`scipy.optimize.linear_sum_assignment`). It is not used by default — the greedy
association wins in speed; import it manually in `ekf_tracker_test.py` if needed
(the import is commented there).

### tracking/ekf_tracker_test.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--yaml_path` | `''` | detections (`.yml`) or a `.txt` dump |
| `--video_path` | `''` | original video |
| `--min_score` | `0.8` | minimum detection confidence |
| `--visualisation` | `True` | write the video with tracks |
| `--check_status` | `False` | colour by track status |
| `--model_name` | `yolo` | `yolo` or `resnet` (motion parameters) |
| `--type_of_background` | `polygon` | `polygon` or `natural` |

Outputs: `<video>/tmp/<video>_tracks.txt`,
`<video>/results/<video>_real_tracks.mp4`.
The optional `progress_callback(done, total)` argument is used by the GUI.

### analysis/from_pixels_to_real_coords.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--video_path` | sample | the video |
| `--num_points` | `25` | number of points to assign (minimum 4) |
| `--action` | `T` | `GM` — assign points and build the matrix, `T` — transform detections |

Outputs: `<video>_real_coords.yml` (GM: point pairs, T: transformed detections),
`<video>_matrix.yml` (GM).

### analysis/dynamic_density.py — CLI / GUI

| Parameter | Default | Description |
| --- | --- | --- |
| `--tracks_path` | sample | tracks `.txt` |
| `--coord_yaml` | sample | area coordinates (`plos.yml`) |
| `--input_video_path` | sample | original video |
| `--csv_path` | `''` | optional manual-count table for comparison |

Outputs: `dynamic_density.png` next to the video.
Functions used by the GUI: `count_all_minutas`, `draw_graficks`.

### analysis/mean_speed.py — CLI / GUI

| Parameter | Default | Description |
| --- | --- | --- |
| `--tracks_path` | sample | tracks `.txt` |

Outputs: `<video>/results/<video>_speed.xlsx`.
Functions used by the GUI: `count_mean_speed`, `read_tracks_from_txt`, `get_speed`.

### analysis/traffic_intensity.py — CLI / GUI

| Parameter | Default | Description |
| --- | --- | --- |
| `--video_path` | sample | the video |
| `--csv_path` | `''` | optional manual-count table |

Asks for two points (the counting line), prints the intensity per minute.
Outputs: `<video>/results/<video>_dynamic_intensity.png`.
Functions used by the GUI: `count_intensity`, `draw_intensity_graficks`.

### analysis/density_area.py, analysis/speed_in_area.py — CLI

| Parameter | Description |
| --- | --- |
| `--video_path` | video for the interactive area selection |

`density_area.py` writes `<video_dir>/plos.yml` (4 points, used by
`dynamic_density.py`); `speed_in_area.py` writes
`<video>/tmp/<video>_speed_plos.yml` (polygon for the corrected speed).

### analysis/stats2.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--tracks_path` | sample | tracks file |

Statistics helper: standard deviation and the required number of frames for a
given confidence interval. Not used by the GUI.

### tools/parser.py — CLI

| Parameter | Description |
| --- | --- |
| `--json_path` | Label Studio export (`.json`) |
| `--images_path` | folder with the images |
| `--root_path` | output folder |
| `--train_fraction` (default `0.8`) | train/val split |

Creates `bboxes/`, `keypoints/` and the split.

### tools/mean_error.py — CLI

| Parameter | Description |
| --- | --- |
| `--root_path` | dataset with images and annotations |

Prints the mean keypoint error (used to fill the measurement noise matrix `R` of
the Kalman filter).

### tools/matching_images.py — CLI

| Parameter | Description |
| --- | --- |
| `--orig_root` | dataset with images |
| `--new_root` | output folder |
| `--excel_path` | Excel table with the frame numbers |

Matches frames of two recordings using a table of timestamps.

### tools/mAP_like_resnet.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--model_path` | `''` | YOLO weights |
| `--dir_path` | `''` | dataset |
| `--conf_thr` | `0.5` | confidence |
| `--nms_thr` | `0.1` | NMS |
| `--iou_thr` | `0.5` | IoU |
| `--overlay_w/h`, `--splits_*` | 60/30, 4/3 | cropping |

Computes mAP in the annotation format used by ResNet, so the two detectors can be
compared on the same data.

### tools/parse_speed.py — CLI

| Parameter | Default | Description |
| --- | --- | --- |
| `--dir_path` | sample | root folder with results |
| `--action` | `1` | `1` — select areas, `2` — recalculate speed |

### tools/bridge_draw.py — GUI tool

A small PyQt window for drawing "bridges" on an image. Not used by the main GUI;
kept for the experiments with the bridge detector.

### tools/cli.py — lib

`str2bool` — argparse type that correctly parses `True/False/yes/no/1/0`.

## 5. Where to change the behaviour

| What | Where |
| --- | --- |
| Detector thresholds, crop layout, background type | `Models_parameters` in `gui/desktop.py` |
| Tracker thresholds | `min_ant_score` in `Models_parameters`, `R_diag`, `Q`, `P_limit` in `tracking/ekf.py` |
| Estimated default speed for the finish time | `TaskEstimate.DEFAULT_DETECTION_RATE` in `gui/desktop.py` |
| Model paths used by the GUI | `MODEL_DIR` in `gui/desktop.py` + `best_model/` |
| Number of crops (must match the training!) | `--splits_vertical/horizontal`, `Models_parameters` |
| Speed thresholds (stop / movement) | `analysis/mean_speed.py` (`get_speed`, `count_mean_speed`) |
| Analysis time step (1 minute) | `distance = FPS * 60` in `analysis/dynamic_density.py` and `traffic_intensity.py` |
| Graph style | `draw_graficks` / `draw_intensity_graficks` |
| GUI layout | the `.ui` files (Qt Designer), do not edit `desktop.py` for layout changes |

## 6. Building the Windows executable

The installer runs PyInstaller automatically at the end, so `installers\install_windows.bat`
already produces `dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe`.  To rebuild
without reinstalling, use `installers\build_exe_windows.bat`; to skip the build,
run the installer with `-NoBuild`.

The PyInstaller command is inside the .bat and inside the installer script. Important details:

* `--paths .` is required because the packages live in the repository root;
* every `.ui` file is passed with `--add-data "...;."` and loaded through
  `APP_DIR`;
* `--collect-all ultralytics` collects the YAML configs of the library;
* `best_model/` is **not** bundled — it is placed next to the executable
  (`PROJECT_ROOT` for a frozen application is the folder of the .exe).

Build on the same Windows version and Python version that the users will have.
The result is a folder (one-dir mode) — copy the whole folder, not only the .exe.

## 7. Checks before committing

```bash
# syntax of every file
python -m compileall -q .

# unused imports / undefined names (optional)
pip install pyflakes
python -m pyflakes detection tracking analysis tools gui

# the scripts can be started and show help
python detection/yolo/detect.py --help
python tracking/ekf_tracker_test.py --help
python analysis/dynamic_density.py --help
```

A quick smoke test without a GPU and without weights:

```bash
python -c "import gui.desktop"    # Qt is created only in __main__
python -c "from analysis.from_pixels_to_real_coords import read_matrix"
```

Style: four spaces, `snake_case` for functions, `CamelCase` for classes, comments
in Russian are allowed (the original code is Russian), docstrings in English for
new code.
