# Ant detection — automated analysis of ant behaviour

**English** | [Русский](README.ru.md)

![Tracks on the polygon arena](assets/gifs/polygon_tracks.gif)

**Ant detection** is a system for automatic detection, tracking and quantitative
analysis of ant behaviour on video. It was developed for myrmecologists: instead
of hours of manual frame-by-frame counting, the program finds the ants, follows
each individual and calculates the characteristics that biologists usually
measure by hand.

The project combines two detectors, a multi-object tracker and three ready
analyses, behind a desktop application and a set of command-line scripts.

## What the system does

| Step | What happens |
| --- | --- |
| **Detection** | Every frame is split into 12 overlapping crops (3 × 4) and each crop is processed by the detector. The ant is described by a bounding box and two keypoints — the centre of the head and the centre of the abdomen. |
| **Tracking** | An extended Kalman filter links detections between frames into trajectories, taking the position, angle, speed and angular speed of the ant into account. |
| **Analysis** | Trajectories are converted to real coordinates (perspective transformation) and used to calculate dynamic density, mean speed or traffic intensity. |

Two detectors are supported and can be switched in the GUI:

| Model | Speed | Accuracy | Recommended for |
| --- | --- | --- | --- |
| **YOLOv8-pose** | fast | good | laboratory arenas, long videos, experiments |
| **Keypoint R-CNN (ResNet-50 FPN)** | slow | higher | final processing, difficult frames |

Both models see the same annotations, so you can process a video with one model
and re-check the doubtful fragments with the other.

## Quantitative characteristics

![Main window](assets/images/main_window.png)

The picture above shows the main window of the application. Processing is
organised as task queues: press **Add to queue**, select the video and the
parameters, and the program runs detection, tracking and the chosen analysis;
the results are saved next to the video. The full description is in the
[GUI guide](docs/en/gui.md).

### Dynamic density

The number of ants inside a selected area per minute. The user marks an area with
four points and gets a graph of the density over the whole video.

![Dynamic density](assets/images/dynamic_density.png)

### Mean speed

For every ant: path length, displacement, stop time, travel time and mean speed
with and without stops — in metres and metres per second.

![Mean speed](assets/images/mean_speed.png)

### Traffic intensity

The number of ants crossing a user-defined line per minute, in both directions.

![Traffic intensity](assets/images/traffic_intensity.png)

## Video recordings

The test recordings used in the experiments and in the publications are available
on YouTube. The **preprocessed** recordings are the ones already processed by the
system: they show the detected ants and the trajectories. The **raw** recordings
are the original videos — use them to test the system yourself, to compare it with
other systems, or to process the same video with different parameters.

| Recording | Raw | Preprocessed |
| --- | --- | --- |
| 1 | [YouTube](https://youtu.be/an5K5Kt5Sws?si=pLTQqVbrEcbb2hIV) | [YouTube](https://youtu.be/d3njFrF7sF4?si=GuWgtTWCC4HQIV-E) |
| 2 | [YouTube](https://youtu.be/Agx6eAVCC3w?si=WG6prjLb36GpROE4) | [YouTube](https://youtu.be/YAfnWXP6z3E?si=OnvhMK8PyQanDxCY) |

## Quick start

### Windows

1. Install **Python 3.12** (64-bit) and enable *Add python.exe to PATH*.
2. Download the project and extract it to a short path, for example `C:\ant_detection`.
3. Run `installers\install_windows.bat` (creates `.venv`, installs PyTorch and all dependencies).
4. Put the model weights into `best_model/` — see [Models](docs/en/models.md).
5. Run `installers\run_gui.bat`.

Full instruction: [Installation on Windows](docs/en/install-windows.md).

### Ubuntu / Linux

```bash
git clone <repository-url> ant_detection
cd ant_detection
bash installers/install_ubuntu.sh
bash installers/run_gui.sh
```

Full instruction: [Installation on Ubuntu](docs/en/install-ubuntu.md).

## Models

| Model | Architecture | mAP@50 (box) | mAP@50 (pose) | Weights |
| --- | --- | --- | --- | --- |
| ResNet polygon | keypointrcnn_resnet50_fpn | 0.92 | 0.90 | [download](https://disk.yandex.ru/d/vnEd-Xv2X5GUcQ) |
| YOLOv8-nano polygon | yolov8-nano-pose | 0.933 | 0.951 | [download](https://disk.yandex.ru/d/dYfECuAn1LKbXQ) |
| YOLOv8-medium polygon | yolov8-medium-pose | 0.929 | 0.943 | [download](https://disk.yandex.ru/d/TthzS4HOE_Fc8w) |
| YOLOv8-medium sand | yolov8-medium-pose | 0.914 | 0.932 | [download](https://disk.yandex.ru/d/AzBOkhpEeSaCuA) |
| YOLOv8-medium polygon + sand + birch | yolov8-medium-pose | 0.90 | 0.93 | [download](https://disk.yandex.ru/d/MfgvEXvYyyEk-A) |
| YOLOv8-medium natural substrate | yolov8-medium-pose | 0.71 | 0.81 | [download](https://disk.yandex.ru/d/KHBBJXmGUqsvxw) |

The full table, the comparison with the datasets and the folder layout are on the
page [Models](docs/en/models.md).

## Repository structure

```
ant_detection/
├── gui/                  # PyQt5 desktop application
├── detection/
│   ├── yolo/             # YOLOv8: inference, training, dataset preparation
│   └── resnet/           # Keypoint R-CNN (ResNet-50): model, training, testing
├── tracking/             # extended Kalman filter tracker
├── analysis/             # dynamic density, mean speed, traffic intensity, coordinates
├── tools/                # annotation parser, metrics, helper scripts
├── installers/           # Windows / Linux installers, requirements, exe builder
├── docs/
│   ├── en/               # documentation in English
│   └── ru/               # documentation in Russian
├── assets/images/        # screenshots and diagrams
├── best_model/           # downloaded weights (not in git)
└── README.md / README.ru.md
```

A detailed description of every folder and file is in the
[developer guide](docs/en/developers.md).

## Documentation

| Page | Content |
| --- | --- |
| [GUI guide](docs/en/gui.md) | how to process a video in the desktop application |
| [Installation on Windows](docs/en/install-windows.md) | Python, installer, models, .exe |
| [Installation on Ubuntu](docs/en/install-ubuntu.md) | system packages, installer, GPU |
| [CUDA installation](docs/en/install-cuda.md) | driver, CUDA toolkit, PyTorch build |
| [Running scripts](docs/en/scripts.md) | the full pipeline from the command line |
| [Training](docs/en/training.md) | fine-tuning YOLOv8 and ResNet on your own data |
| [Labelling rules](docs/en/labeling.md) | Label Studio setup and annotation rules |
| [Models](docs/en/models.md) | model zoo, download links, folder layout |
| [Developer guide](docs/en/developers.md) | architecture, every script and its parameters |

## Requirements

| Component | Minimum | Recommended |
| --- | --- | --- |
| OS | Windows 10 / Ubuntu 20.04 | Windows 11 / Ubuntu 22.04 |
| Python | 3.12 | 3.12 |
| RAM | 8 GB | 16 GB |
| Disk | 5 GB + space for videos | SSD |
| GPU | not required | NVIDIA with CUDA |

On a CPU, YOLO processes roughly 1–2 frames per second (12 crops per frame);
a GPU gives a 5–20× speed-up. The ResNet model is several times slower than YOLO.

## Good to know

* **File names** must be in Latin letters, without spaces and without the
  characters `/ ' " _` — some libraries cannot open such paths.
* **Do not delete the `tmp/` folder** next to a processed video: it keeps the
  detections, the tracks and the transformation matrix. Re-processing the same
  video with another task then takes seconds instead of hours.
* **12 crops are mandatory.** The detectors were trained on 12 overlapping
  fragments; changing the split at inference time reduces the accuracy.
* **Fine-tuning on a new substrate is easy.** About **20 labelled images** are
  enough to retrain the polygon model. The rules are in
  [Labelling rules](docs/en/labeling.md), the training procedure is in
  [Training](docs/en/training.md), and the ready models and datasets are in
  [Models](docs/en/models.md).
* All instructions are available in **English and Russian** — use the language
  link at the top of every page.

## Publications

1. E.D. Moskovskaya, E.V. Burgov, A.D. Moscowsky, N.A. Grevtsova, "A system for
   recognizing, tracking and describing ant behavior on video footage taken in
   the field" (In Russian), *Software & Systems*, vol. 37, no. 1, pp. 83–94,
   2024. DOI:
   [10.15827/0236-235X.142.083-094](https://doi.org/10.15827/0236-235X.142.083-094).
2. E.V. Burgov, E.D. Moskovskaya, L.S. Bruns, "Automation of insect behavior
   research for the development of constructive models of group robotics"
   (In Russian), *Bulletin of the Military Innovative Technopolis "ERA"*,
   vol. 6, no. 2, pp. 179–186, 2025. DOI:
   [10.56304/S2782375X2501005X](https://doi.org/10.56304/S2782375X2501005X).
3. E.D. Moskovskaya, "Adaptive system for tracking multiple small objects
   against a complex background" (In Russian), *Research Result. Information
   Technologies*, vol. 11, no. 4, 2026. Accepted for publication (page numbers
   and DOI are not assigned yet).
