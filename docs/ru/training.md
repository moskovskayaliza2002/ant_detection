# Дообучение модели на своих данных

[English](../en/training.md) | **Русский**

Дообучить можно оба детектора: **YOLOv8-pose** (быстрый, рекомендуется) и
**Keypoint R-CNN / ResNet-50** (медленнее, исходная модель проекта). Обоим нужна
одна и та же разметка: рамка и две ключевые точки (голова, брюшко), см.
[Правила разметки](labeling.md).

## Содержание

* [1. Подготовка датасета](#1-подготовка-датасета)
* [2. YOLOv8: формат датасета](#2-yolov8-формат-датасета)
* [3. YOLOv8: обучение](#3-yolov8-обучение)
* [4. YOLOv8: валидация](#4-yolov8-валидация)
* [5. Keypoint R-CNN (ResNet): датасет](#5-keypoint-r-cnn-resnet-датасет)
* [6. Keypoint R-CNN (ResNet): обучение](#6-keypoint-r-cnn-resnet-обучение)
* [7. Как использовать новые веса](#7-как-использовать-новые-веса)

## 1. Подготовка датасета

1. Разметьте изображения в Label Studio и экспортируйте один JSON-файл
   (см. [Правила разметки](labeling.md)).
2. Разберите JSON на `.txt` с рамками и ключевыми точками:

   ```bash
   python tools/parser.py \
       --json_path /data/my_ants/annotations.json \
       --images_path /data/my_ants/images \
       --root_path /data/my_ants/parsed \
       --train_fraction 0.8
   ```

   Результат: `parsed/images`, `parsed/bboxes`, `parsed/keypoints` и разбиение на
   train/val.

3. Разрежьте изображения на 12 перекрывающихся частей — **этот шаг обязателен**,
   модели обучены на частях:

   ```bash
   python detection/yolo/intersection_yolo.py \
       --old_root /data/my_ants/parsed \
       --new_root /data/my_ants/cropped \
       --splits_vertical 3 \
       --splits_horizontal 4 \
       --overlay_w 60 \
       --overlay_h 30
   ```

   Скрипт пересчитывает аннотации под новые координаты.

4. Необязательно: аугментация (`augmentation_yolo.py`), чтобы получить больше
   примеров из небольшого датасета:

   ```bash
   python detection/yolo/augmentation_yolo.py \
       --original_data /data/my_ants/cropped \
       --final_train_data /data/my_ants/cropped_aug \
       --epoch 40
   ```

## 2. YOLOv8: формат датасета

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

kpt_shape: [2, 3]        # 2 ключевые точки, x + y + видимость
flip_idx: [0, 1]         # симметричные точки (голова и брюшко меняются местами при отражении)
names:
  0: ant
```

Каждый файл разметки — `.txt` с одной строкой на муравья:

```
class x_center y_center width height  x1 y1 v1  x2 y2 v2
```

Все координаты нормированы в `[0, 1]`.

## 3. YOLOv8: обучение

Обучение полностью настраивается YAML-файлом (`hyp.yaml`), код править не нужно.
Рабочий пример для датасета муравьёв:

```yaml
model: yolov8m-pose.pt     # старт с предобученной модели COCO pose
data: /data/my_ants/yolo/ant.yaml
project: runs
name: ant_polygon
exist_ok: false

epochs: 100
patience: 30               # ранняя остановка, если валидационная метрика не растёт
batch: 16
imgsz: 640
save: true
save_period: -1            # -1: сохранять только лучший и последний чекпойнт
cache: false
device: 0                  # 0 = первая видеокарта, "cpu" = процессор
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

Запуск:

```bash
python detection/yolo/train.py --hyp_yaml /data/my_ants/hyp.yaml
```

Результаты появятся в `runs/ant_polygon/`:

```
runs/ant_polygon/
├── weights/
│   ├── best.pt        # лучшая валидационная метрика — используйте этот файл
│   └── last.pt
├── results.csv
└── *.png              # графики обучения
```

Замечания:

* `batch` должен помещаться в память видеокарты; уменьшите до 8 или 4 при ошибке
  `CUDA out of memory`.
* `imgsz` можно уменьшить до 512 или 384 для быстрых экспериментов, но выпущенные
  модели используют 640.
* Обучение medium-модели на 5 000 частей занимает ~1–2 часа на RTX 2060.
* Веса также пишутся в `wandb/`, если включено отслеживание экспериментов.

## 4. YOLOv8: валидация

```bash
python detection/yolo/validate.py \
    --data_yaml /data/my_ants/yolo/ant.yaml \
    --model_path runs/ant_polygon/weights/best.pt \
    --conf 0.5 \
    --iou 0.6 \
    --split val
```

Скрипт выводит `mAP50-95`, `mAP50`, `mAP75` и среднюю ошибку координат ключевых
точек и угла тела.

## 5. Keypoint R-CNN (ResNet): датасет

Конвейер ResNet использует разобранный датасет (`images`, `bboxes`,
`keypoints`) до нарезки. Нарежьте его вариантом скрипта для ResNet:

```bash
python detection/resnet/universal_intersection.py \
    --old_root /data/my_ants/parsed \
    --new_root /data/my_ants/rcnn/Train_data \
    --splits_vertical 3 \
    --splits_horizontal 4 \
    --overlay_w 60 \
    --overlay_h 30
```

Скрипт обучения ожидает такую структуру:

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

## 6. Keypoint R-CNN (ResNet): обучение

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

> В `RCNN_model.py` аргументы позиционные (без `--`), порядок — как в примере
> выше и в таблице [руководства разработчика](developers.md).

Веса сохраняются в папку с именем времени начала обучения.

**Важно.** `COCOeval` по умолчанию настроен на 17 ключевых точек. В проекте их
две, и в `detection/resnet/coco_eval.py` уже стоит нужная замена:

```python
coco_eval = COCOeval(coco_gt, iouType=iou_type)
coco_eval.params.kpt_oks_sigmas = np.array([.5, .5]) / 10.0
self.coco_eval[iou_type] = coco_eval
```

Если обновите `torchvision`, проверьте, что этот блок на месте — иначе mAP
ключевых точек будет считаться с неправильной нормировкой.

## 7. Как использовать новые веса

* **Интерфейс**: в форме задачи нажмите **open...** и выберите свой `.pt` / `.pth`
  либо замените файл в `best_model/`, сохранив имя.
* **Командная строка**: передайте `--model_path` в `detect.py` или
  `universal_RCNN_test.py`.

Если новая модель обучена на другом числе частей, передайте те же
`--splits_vertical` / `--splits_horizontal` при инференсе.
