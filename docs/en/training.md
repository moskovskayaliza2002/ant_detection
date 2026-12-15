# Training your own model

[**English**](training.md) | [Русский](../ru/training.md)

Two detectors can be retrained: **YOLOv8-pose** (fast, recommended) and
**Keypoint R-CNN / ResNet-50** (slower, the original model of the project).
Both need the same annotations: a box plus two keypoints (head, abdomen), see
[Labelling rules](labeling.md).

## Table of contents

* [1. Prepare the dataset](#1-prepare-the-dataset)
* [2. YOLOv8: dataset format](#2-yolov8-dataset-format)
* [3. YOLOv8: training](#3-yolov8-training)
* [4. YOLOv8: validation](#4-yolov8-validation)
* [5. Keypoint R-CNN (ResNet): dataset](#5-keypoint-r-cnn-resnet-dataset)
* [6. Keypoint R-CNN (ResNet): training](#6-keypoint-r-cnn-resnet-training)
* [7. Using the new weights](#7-using-the-new-weights)

## 1. Prepare the dataset

1. Label the images in Label Studio and export a single JSON file
   (see [Labelling rules](labeling.md)).
2. Parse the JSON into `.txt` files with boxes and keypoints:

   ```bash
   python tools/parser.py \
       --json_path /data/my_ants/annotations.json \
       --images_path /data/my_ants/images \
       --root_path /data/my_ants/parsed \
       --train_fraction 0.8
   ```

   Result: `parsed/images`, `parsed/bboxes`, `parsed/keypoints` and the
   train/val split.

3. Crop the images into 12 overlapping parts — **this step is mandatory**, the
   models are trained on crops:

   ```bash
   python detection/yolo/intersection_yolo.py \
       --old_root /data/my_ants/parsed \
       --new_root /data/my_ants/cropped \
       --splits_vertical 3 \
       --splits_horizontal 4 \
       --overlay_w 60 \
       --overlay_h 30
   ```

   The script keeps the annotations consistent with the new coordinates.

4. Optional: augment the crops (`augmentation_yolo.py`) to get more training
   examples from a small dataset:

   ```bash
   python detection/yolo/augmentation_yolo.py \
       --original_data /data/my_ants/cropped \
       --final_train_data /data/my_ants/cropped_aug \
       --epoch 40
   ```

## 2. YOLOv8: dataset format

```
data/my_ants/yolo/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── ant.yaml
```

`ant.yaml`:

```yaml
path: /data/my_ants/yolo
train: images/train
val: images/val

kpt_shape: [2, 3]        # 2 keypoints, x + y + visibility
flip_idx: [0, 1]         # symmetric keypoints (head and abdomen are swapped on flip)
names:
  0: ant
```

Every label file is a `.txt` with one line per ant:

```
class x_center y_center width height  x1 y1 v1  x2 y2 v2
```

All coordinates are normalised to `[0, 1]`.

## 3. YOLOv8: training

Training is fully configured by a YAML file (`hyp.yaml`), so you do not need to
edit the code. A working example for the ant dataset:

```yaml
model: yolov8m-pose.pt     # start from the pretrained COCO pose model
data: /data/my_ants/yolo/ant.yaml
project: runs
name: ant_polygon
exist_ok: false

epochs: 100
patience: 30               # early stop if the validation metric does not grow
batch: 16
imgsz: 640
save: true
save_period: -1            # -1: save only the best and the last checkpoint
cache: false
device: 0                  # 0 = first GPU, "cpu" = CPU
workers: 8
pretrained: true
optimizer: auto
verbose: true
seed: 0
deterministic: true
single_cls: false
rect: false
cos_lr: false
close_mosaic: 10
resume: false
amp: true
fraction: 1.0
profile: false
freeze: null
val: true

lr0: 0.001
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3.0
warmup_momentum: 0.8
warmup_bias_lr: 0.1

box: 7.5
cls: 0.5
dfl: 1.5
pose: 12.0
kobj: 1.0
label_smoothing: 0.0
nbs: 64

hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 0.0
translate: 0.1
scale: 0.5
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.0
copy_paste: 0.0
overlap_mask: true
mask_ratio: 4
dropout: 0.0
```

Run:

```bash
python detection/yolo/train.py --hyp_yaml /data/my_ants/hyp.yaml
```

The results appear in `runs/ant_polygon/`:

```
runs/ant_polygon/
├── weights/
│   ├── best.pt        # best validation score — use this one
│   └── last.pt
├── results.csv
└── *.png              # training curves
```

Notes:

* `batch` must fit into the GPU memory; reduce it to 8 or 4 if you get
  `CUDA out of memory`.
* `imgsz` can be reduced to 512 or 384 for faster experiments, but the released
  models use 640.
* Training a medium model on 5 000 crops takes ~1–2 hours on an RTX 2060.
* Weights are also written to `wandb/` if you enable experiment tracking.

## 4. YOLOv8: validation

```bash
python detection/yolo/validate.py \
    --data_yaml /data/my_ants/yolo/ant.yaml \
    --model_path runs/ant_polygon/weights/best.pt \
    --conf 0.5 \
    --iou 0.6 \
    --split val
```

The script prints `mAP50-95`, `mAP50`, `mAP75` and the mean error of the
keypoint coordinates and of the body angle.

## 5. Keypoint R-CNN (ResNet): dataset

The ResNet pipeline uses the parsed dataset (`images`, `bboxes`, `keypoints`)
before cropping. Crop it with the ResNet variant of the script:

```bash
python detection/resnet/universal_intersection.py \
    --old_root /data/my_ants/parsed \
    --new_root /data/my_ants/rcnn/Train_data \
    --splits_vertical 3 \
    --splits_horizontal 4 \
    --overlay_w 60 \
    --overlay_h 30
```

The training script expects the following structure:

```
/data/my_ants/rcnn/
├── Train_data/
│   ├── images/
│   ├── bboxes/
│   └── keypoints/
└── Test_while_train_data/
    ├── images/
    ├── bboxes/
    └── keypoints/
```

## 6. Keypoint R-CNN (ResNet): training

```bash
python detection/resnet/RCNN_model.py \
    --root_path /data/my_ants/rcnn \
    --num_epoch 100 \
    --train_batch_size 8 \
    --test_batch_size 4 \
    --device gpu \
    --optim sgd \
    --learning_rate 0.0001 \
    --weight_decay 0.00005 \
    --lr_step 20
```

The weights are saved into a folder named after the start time of the training
(inside the project or the current directory, depending on the version of the code).

**Important.** `COCOeval` is configured for 17 keypoints by default. The project
uses 2 keypoints, and `detection/resnet/coco_eval.py` already contains the
required replacement:

```python
coco_eval = COCOeval(coco_gt, iouType=iou_type)
coco_eval.params.kpt_oks_sigmas = np.array([.5, .5]) / 10.0
self.coco_eval[iou_type] = coco_eval
```

If you update `torchvision`, check that this block is still there — otherwise the
mAP of the keypoints is calculated with the wrong normalisation.

## 7. Using the new weights

* **GUI**: in the task form press **open...** and choose your `.pt` / `.pth`, or
  replace the file in `best_model/` keeping the same name.
* **Command line**: pass `--model_path` to `detect.py` or
  `universal_RCNN_test.py`.

If the new model was trained on a different number of crops, pass the same
`--splits_vertical` / `--splits_horizontal` at inference time.
