# Models

[**English**](models.md) | [Русский](../ru/models.md)

All weights are stored outside the repository (they are too large for git).
Download them from the links below and put them into `best_model/`.

## Model zoo

| # | Model | Architecture | mAP@50 (box) | mAP@50 (pose) | Dataset | Preprocessing |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [resnet_polygon](https://disk.yandex.ru/d/vnEd-Xv2X5GUcQ) | keypointrcnn_resnet50_fpn | 0.92 | 0.90 | polygon | 12 crops + augmentation |
| 2 | [yolo8n_sand](https://disk.yandex.ru/d/67wKvl3-gIyzFg) | yolov8-nano-pose | 0.926 | 0.959 | polygon + sand | 12 crops + augmentation |
| 3 | [yolo8n_polygon](https://disk.yandex.ru/d/dYfECuAn1LKbXQ) | yolov8-nano-pose | 0.933 | 0.951 | polygon | 12 crops + augmentation |
| 4 | [yolo8m_polygon](https://disk.yandex.ru/d/TthzS4HOE_Fc8w) | yolov8-medium-pose | 0.929 | 0.943 | polygon | 12 crops + augmentation |
| 5 | [yolo8m_sand](https://disk.yandex.ru/d/AzBOkhpEeSaCuA) | yolov8-medium-pose | 0.914 | 0.932 | polygon + sand | 12 crops + augmentation |
| 6 | [yolo8m_naturate_substrate](https://disk.yandex.ru/d/KHBBJXmGUqsvxw) | yolov8-medium-pose | 0.71 | 0.81 | polygon + natural substrate | 12 crops + augmentation + motion-area illumination |
| 7 | [yolo8m_polygon_sand_birch](https://disk.yandex.ru/d/MfgvEXvYyyEk-A) | yolov8-medium-pose | 0.90 | 0.93 | polygon + sand + birch | 12 crops + augmentation |

*Dataset links*: [polygon](https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset),
[natural substrate](https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset-on-natural-substrate).

## Which model to choose

| Situation | Model |
| --- | --- |
| Laboratory arena, need speed | `yolo8m_polygon` |
| Weak CPU / very long video | `yolo8n_polygon` |
| Final processing, difficult frames | `resnet_polygon` |
| Sand or birch substrate | `yolo8m_sand` / `yolo8m_polygon_sand_birch` |
| Natural (forest) substrate | `yolo8m_naturate_substrate` (YOLO only) |

## Fine-tuning on a new substrate

The polygon YOLOv8 model can be fine-tuned for a new substrate: about **20
labelled images** are enough. The annotation rules are in
[Labelling rules](labeling.md), the training procedure is in
[Training](training.md). Ready-made models for sand and birch are in the model
zoo (`yolo8m_sand`, `yolo8m_polygon_sand_birch`).

Examples of the system on sand and on birch:

<table>
<tr>
<td><img src="../../assets/gifs/sand_tracks.gif" alt="Tracks on sand" width="420"></td>
<td><img src="../../assets/gifs/birch_tracks.gif" alt="Tracks on birch" width="420"></td>
</tr>
</table>

Two visualisation modes are available:

* **Evaluation mode** (*sand_tracks*, `--check_status True` in the tracking
  script): the tracks of confirmed ants and the unconfirmed fragments are drawn
  in different colours. Only confirmed tracks are used for the quantitative
  characteristics, so this mode shows how the tracker works and helps to evaluate
  it.
* **Unique colours** (*birch_tracks*, default, also used in the GUI): every ant
  is drawn in its own colour — a visual auxiliary tool for biologists.

Processing time of one image (12 crops), measured on the released models:

| Model | CPU i5-9400F | GPU RTX 2060 SUPER |
| --- | --- | --- |
| yolov8-nano-pose | 0.09 s | 0.08 s |
| yolov8-medium-pose | 0.48 s | 0.24 s |

The values are given per crop; one video frame needs 12 of them.

Practical estimates for a 1-minute video (1520×1080, 29 fps, RTX 2060 SUPER):

| Model | Per video frame | 1 minute of video |
| --- | --- | --- |
| YOLOv8-medium-pose | ~0.2 s | ~6 minutes |
| Keypoint R-CNN (ResNet-50) | ~1.0 s | ~30 minutes |

ResNet is slower because it runs a heavier two-stage detector on every crop; it is
worth using it for the final processing of short fragments, while YOLO is the
better choice for long videos.

## Where to put the weights

The GUI expects this structure inside the project root:

```
best_model/
├── polygon_yolo/
│   └── weights/
│       └── best.pt            # yolo8m_polygon (rename the downloaded file to best.pt)
├── natural_sub_yolo/
│   └── weights/
│       └── best.pt            # yolo8m_polygon_sand_birch
└── resnet_best.pth            # resnet_polygon
```

* `polygon_yolo` is used when **Model → Yolo** and **Type of background → Polygon**;
* `natural_sub_yolo` — **Yolo** + **Natural**;
* `resnet_best.pth` — **Model → ResNet** (polygon background only).

Any other file can be selected manually in the task form (the **open...** button),
so the folder layout is only needed for the automatic path substitution.

The standalone `.exe` looks for this folder next to itself and then in the parent
folders, so `D:\ant_detection\ant_detection\best_model` is found even when the
program is started from `dist\AntBehaviorAnalyzer`. Nothing is copied into
`dist` — there is only one place with the weights.

The GUI also understands the file names of the model zoo, so the downloaded
files can be put directly into `best_model/`:

| Model | Accepted paths (first match wins) |
| --- | --- |
| YOLO polygon | `polygon_yolo/weights/best.pt`, `yolo8m_polygon.pt`, `best.pt` |
| YOLO natural | `natural_sub_yolo/weights/best.pt`, `yolo8m_polygon_sand_birch.pt`, `yolo8m_naturate_substrate.pt` |
| ResNet | `resnet_best.pth`, `resnet_polygon.pth` |

## Quick check on a single image

`detection/yolo/detect_single_image.py` is a minimal example: load the model,
run it on one image and visualise the result.

```python
import cv2
from detection.yolo.detect_single_image import detect, visualize

image = cv2.imread("ant.png")
predictions = detect(image, "best_model/polygon_yolo/weights/best.pt", 0.5, 0.5)
pred = visualize(image, predictions)
cv2.imwrite("ant_pred.png", pred)
```

`detect` returns a dictionary with `bboxes`, `keypoints` and `scores`.
`visualize` draws the boxes, the points and the confidence values.
