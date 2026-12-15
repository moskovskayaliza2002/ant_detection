# Модели

[English](../en/models.md) | **Русский**

Все веса хранятся вне репозитория (они слишком большие для git). Скачайте их по
ссылкам ниже и положите в `best_model/`.

## Модельный зоопарк

| № | Модель | Архитектура | mAP@50 (box) | mAP@50 (pose) | Датасет | Предобработка |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [resnet_polygon](https://disk.yandex.ru/d/vnEd-Xv2X5GUcQ) | keypointrcnn_resnet50_fpn | 0.92 | 0.90 | полигон | 12 частей + аугментация |
| 2 | [yolo8n_sand](https://disk.yandex.ru/d/67wKvl3-gIyzFg) | yolov8-nano-pose | 0.926 | 0.959 | полигон + песок | 12 частей + аугментация |
| 3 | [yolo8n_polygon](https://disk.yandex.ru/d/dYfECuAn1LKbXQ) | yolov8-nano-pose | 0.933 | 0.951 | полигон | 12 частей + аугментация |
| 4 | [yolo8m_polygon](https://disk.yandex.ru/d/TthzS4HOE_Fc8w) | yolov8-medium-pose | 0.929 | 0.943 | полигон | 12 частей + аугментация |
| 5 | [yolo8m_sand](https://disk.yandex.ru/d/AzBOkhpEeSaCuA) | yolov8-medium-pose | 0.914 | 0.932 | полигон + песок | 12 частей + аугментация |
| 6 | [yolo8m_naturate_substrate](https://disk.yandex.ru/d/KHBBJXmGUqsvxw) | yolov8-medium-pose | 0.71 | 0.81 | полигон + натуральный субстрат | 12 частей + аугментация + подсветка областей движения |
| 7 | [yolo8m_polygon_sand_birch](https://disk.yandex.ru/d/MfgvEXvYyyEk-A) | yolov8-medium-pose | 0.90 | 0.93 | полигон + песок + берёза | 12 частей + аугментация |

*Ссылки на датасеты*: [полигон](https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset),
[натуральный субстрат](https://www.kaggle.com/datasets/elizamoscovskaya/ant-2-keypoints-dataset-on-natural-substrate).

## Какую модель выбрать

| Ситуация | Модель |
| --- | --- |
| Лабораторная арена, нужна скорость | `yolo8m_polygon` |
| Слабый процессор / очень длинное видео | `yolo8n_polygon` |
| Финальная обработка, сложные кадры | `resnet_polygon` |
| Песок или берёза | `yolo8m_sand` / `yolo8m_polygon_sand_birch` |
| Натуральный (лесной) субстрат | `yolo8m_naturate_substrate` (только YOLO) |

## Дообучение на новый субстрат

Полигонную модель YOLOv8 можно дообучить под новый субстрат: достаточно
разметить около **20 изображений**. Правила разметки — в
[правилах разметки](labeling.md), порядок обучения — в
[инструкции по дообучению](training.md). Готовые модели для песка и берёзы есть
в модельном зоопарке (`yolo8m_sand`, `yolo8m_polygon_sand_birch`).

Примеры работы системы на песке и на берёзе:

<table>
<tr>
<td><img src="../../assets/gifs/sand_tracks.gif" alt="Треки на песке" width="420"></td>
<td><img src="../../assets/gifs/birch_tracks.gif" alt="Треки на берёзе" width="420"></td>
</tr>
</table>

Доступны два режима визуализации:

* **Режим для оценки** (*sand_tracks*, флаг `--check_status True` в скрипте
  трекинга): подтверждённые треки и неподтверждённые фрагменты рисуются разными
  цветами. В расчёте характеристик участвуют только подтверждённые треки,
  поэтому этот режим показывает, как работает трекер, и помогает оценить его
  качество.
* **Уникальные цвета** (*birch_tracks*, режим по умолчанию, используется и в
  графическом интерфейсе): каждый муравей рисуется своим цветом — визуальный
  вспомогательный инструмент для биологов.

Время обработки одного изображения (12 частей), замеренное на выпущенных моделях:

| Модель | CPU i5-9400F | GPU RTX 2060 SUPER |
| --- | --- | --- |
| yolov8-nano-pose | 0.09 с | 0.08 с |
| yolov8-medium-pose | 0.48 с | 0.24 с |

Значения даны на одну часть; на один кадр видео нужно 12 таких частей.

Ориентиры для минутного видео (1520×1080, 29 к/с, RTX 2060 SUPER):

| Модель | На кадр видео | На минуту видео |
| --- | --- | --- |
| YOLOv8-medium-pose | ~0.2 с | ~6 минут |
| Keypoint R-CNN (ResNet-50) | ~1.0 с | ~30 минут |

ResNet медленнее, потому что на каждой части работает более тяжёлый двухстадийный
детектор; его стоит применять для финальной обработки коротких фрагментов, а для
длинных видео лучше подходит YOLO.

## Куда класть веса

Интерфейс ожидает такую структуру в корне проекта:

```
best_model/
├── polygon_yolo/
│   └── weights/
│       └── best.pt            # yolo8m_polygon (переименуйте скачанный файл в best.pt)
├── natural_sub_yolo/
│   └── weights/
│       └── best.pt            # yolo8m_polygon_sand_birch
└── resnet_best.pth            # resnet_polygon
```

* `polygon_yolo` используется при **Model → Yolo** и **Type of background → Polygon**;
* `natural_sub_yolo` — **Yolo** + **Natural**;
* `resnet_best.pth` — **Model → ResNet** (только фон-полигон).

Любой другой файл можно выбрать вручную в форме задачи (кнопка **open...**),
поэтому структура папок нужна только для автоматической подстановки пути.

Автономный `.exe` ищет эту папку рядом с собой и затем в родительских папках,
поэтому `D:\ant_detection\ant_detection\best_model` находится, даже если
программа запущена из `dist\AntBehaviorAnalyzer`. В `dist` ничего не
копируется — веса лежат в одном месте.

Интерфейс понимает и имена файлов модельного зоопарка, поэтому скачанные файлы
можно класть прямо в `best_model/`:

| Модель | Подходящие пути (берётся первый найденный) |
| --- | --- |
| YOLO polygon | `polygon_yolo/weights/best.pt`, `yolo8m_polygon.pt`, `best.pt` |
| YOLO natural | `natural_sub_yolo/weights/best.pt`, `yolo8m_polygon_sand_birch.pt`, `yolo8m_naturate_substrate.pt` |
| ResNet | `resnet_best.pth`, `resnet_polygon.pth` |

## Быстрая проверка на одном изображении

`detection/yolo/detect_single_image.py` — минимальный пример: загрузить модель,
прогнать одно изображение и визуализировать результат.

```python
import cv2
from detection.yolo.detect_single_image import detect, visualize

image = cv2.imread("ant.png")
predictions = detect(image, "best_model/polygon_yolo/weights/best.pt", 0.5, 0.5)
pred = visualize(image, predictions)
cv2.imwrite("ant_pred.png", pred)
```

`detect` возвращает словарь с `bboxes`, `keypoints` и `scores`.
`visualize` рисует рамки, точки и значения уверенности.
