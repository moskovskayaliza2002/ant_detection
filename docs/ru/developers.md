# Руководство разработчика

[English](../en/developers.md) | **Русский**

Эта страница — для тех, кто будет развивать проект: структура репозитория,
соглашения, внутреннее устройство интерфейса и параметры каждого скрипта.

## Содержание

* [1. Структура репозитория](#1-структура-репозитория)
* [2. Как organised код](#2-как-организован-код)
* [3. Устройство интерфейса](#3-устройство-интерфейса)
* [4. Справочник по скриптам](#4-справочник-по-скриптам)
* [5. Где менять поведение](#5-где-менять-поведение)
* [6. Сборка exe для Windows](#6-сборка-exe-для-windows)
* [7. Проверки перед коммитом](#7-проверки-перед-коммитом)

## 1. Структура репозитория

```
ant_detection/
├── README.md                     # главная страница (английский)
├── README.ru.md                  # главная страница (русский)
├── .gitignore
├── docs/
│   ├── en/                       # gui, install-windows, install-ubuntu, install-cuda,
│   │                             # scripts, training, labeling, models, developers
│   └── ru/                       # те же страницы на русском
├── gui/
│   ├── desktop.py                # приложение на PyQt5 (точка входа)
│   ├── antBehaviorAnalyzer.ui    # форма Qt Designer: главное окно
│   ├── DynamicDensityParam.ui    # форма Qt Designer: динамическая плотность
│   ├── MeanSpeed.ui              # форма Qt Designer: средняя скорость
│   ├── TrafficIntensity.ui       # форма Qt Designer: интенсивность движения
│   └── ant.ico                   # иконка приложения
├── detection/
│   ├── yolo/
│   │   ├── detect.py             # инференс: видео / изображение / папка
│   │   ├── train.py              # обучение по hyp.yaml
│   │   ├── validate.py           # mAP + ошибка ключевых точек
│   │   ├── intersection_yolo.py  # нарезка датасета на 12 частей
│   │   ├── augmentation_yolo.py  # аугментация датасета
│   │   ├── data_gen.py           # синтетические кадры из видео
│   │   └── detect_single_image.py # демо: одно изображение → словарь предсказаний
│   └── resnet/
│       ├── RCNN_model.py         # модель + цикл обучения (точка входа)
│       ├── universal_RCNN_test.py# инференс (точка входа)
│       ├── universal_intersection.py # нарезка датасета
│       ├── train.py              # универсальный скрипт обучения torchvision
│       ├── engine.py             # train/evaluate одной эпохи
│       ├── coco_eval.py          # COCOeval с двумя ключевыми точками
│       ├── coco_utils.py         # вспомогательное для COCO
│       ├── transforms.py         # torchvision transforms
│       ├── presets.py            # torchvision presets
│       ├── group_by_aspect_ratio.py
│       └── utils.py
├── tracking/
│   ├── ekf.py                    # расширенный фильтр Калмана, класс multiEKF
│   ├── ekf_linear_sum_assignment.py # альтернативное сопоставление
│   └── ekf_tracker_test.py       # точка входа трекинга
├── analysis/
│   ├── dynamic_density.py        # динамическая плотность + график
│   ├── mean_speed.py             # таблица скоростей (xlsx)
│   ├── traffic_intensity.py      # интенсивность движения
│   ├── from_pixels_to_real_coords.py # гомография: точки → матрица → преобразование
│   ├── density_area.py           # выбор области подсчёта (4 точки)
│   ├── speed_in_area.py          # выбор области для уточнённой скорости
│   └── stats2.py                 # доверительные интервалы
├── tools/
│   ├── parser.py                 # JSON Label Studio → рамки/ключевые точки
│   ├── mean_error.py             # ошибка ключевых точек на датасете
│   ├── matching_images.py        # сопоставление кадров двух видео по Excel
│   ├── mAP_like_resnet.py        # mAP в формате разметки ResNet
│   ├── parse_speed.py            # пакетный пересчёт результатов скорости
│   ├── bridge_draw.py            # мини-инструмент на PyQt для рисования «мостов»
│   └── cli.py                    # str2bool и другие помощники CLI
├── installers/
│   ├── requirements-win.txt      # зависимости + PyInstaller (Windows)
│   ├── requirements-linux.txt    # зависимости (Linux)
│   ├── install_windows.bat/.ps1  # установщик для Windows
│   ├── install_ubuntu.sh         # установщик для Linux
│   ├── run_gui.bat/.sh           # запуск интерфейса из .venv
│   ├── build_exe_windows.bat     # сборка PyInstaller
│   └── reference/                # старые pip freeze (только для справки)
├── assets/images/                # скриншоты и схемы для документации
├── best_model/                   # скачанные веса (в git не хранятся)
└── .venv/                        # виртуальное окружение (в git не хранится)
```

## 2. Как организован код

Папки верхнего уровня — это Python-**пакеты**. Скрипты импортируют друг друга по
абсолютному имени:

```python
from detection.yolo.detect import frame_cropped
from tracking.ekf import multiEKF
from analysis.from_pixels_to_real_coords import read_matrix
```

Каждая точка входа начинается с небольшого заголовка, который делает корень
проекта доступным для импорта при прямом запуске
(`python detection/yolo/detect.py ...`):

```python
import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
```

Правила, которые нужно соблюдать:

* новая папка с `.py` → добавьте пустой `__init__.py`;
* только абсолютные импорты (`from detection... import ...`), никаких «плоских»
  импортов соседей (`from detect import ...`) — в проекте есть два файла с
  одинаковым именем (`train.py` в `yolo` и в `resnet`);
* точки входа, которые запускаются напрямую, нуждаются в заголовке выше (число
  `os.path.dirname` равно глубине вложенности);
* модули, которые только импортируются (например `analysis/mean_speed.py`,
  который вызывает интерфейс), тоже сохраняют заголовок: он безвреден и позволяет
  тестировать модуль отдельно.

Интерфейс добавляет корень проекта так же, поэтому `python gui/desktop.py`
работает из любой рабочей папки.

## 3. Устройство интерфейса

`gui/desktop.py` — один файл на ~1900 строк. Важные части:

| Класс | Ответственность |
| --- | --- |
| `MainForm` | главное окно, три очереди (`tableWidget`, `tableWidget_2`, `tableWidget_3`), запуск задач |
| `DensityForm`, `TrafficForm`, `SpeedForm` | диалоги параметров с видеоплеером и выбором точек |
| `VideoProcessingThread` (QThread) | детектирует кадр за кадром, испускает `progress_signal(int)` |
| `TrackingAnalysisThread` (QThread) | переводит координаты, запускает трекер и анализ, испускает `progress_signal(str)` и `tracking_progress_signal(int, int)` |
| `ReorderClass` | изменение порядка очереди |
| `TaskEstimate` | прогноз колонки «Advance finish time» |

### Поток задачи

```
next_task_dd() / next_task_ms() / next_task_ti()
        │
        ├─ "D + XX": VideoProcessingThread → (finished_signal) → TrackingAnalysisThread
        └─ "XX"    : TrackingAnalysisThread
                          │
                          ├─ change_detections_to_real()
                          ├─ proseed_tracking(..., progress_callback)
                          └─ анализ (плотность / скорость / интенсивность) → сигнал в MainForm
```

### Прогресс и время окончания

* `VideoProcessingThread.progress_var` считает обработанные **кадры видео** и
  испускается после каждого кадра.
* `MainForm.update_progress()` переводит его в проценты (не больше 100) и передаёт
  в `TaskEstimate.update_detection()`.
* `TrackingAnalysisThread` передаёт `self._report_tracking_progress` в
  `proseed_tracking()`; трекер вызывает его для каждого кадра, и интерфейс
  обновляет `TaskEstimate.update_tracking()`.
* `TaskEstimate.finish_time()` = сейчас + оставшееся время детектирования +
  оставшееся время трекинга, причём скорости **измеряются** по уже обработанным
  кадрам. В предыдущей версии использовались жёстко заданные константы
  `TimeSteps` (все нули, кроме детектирования) и время трекинга умножалось на
  число частей, поэтому прогноз был неверным; класс заменён.
* Ячейка обновляется не чаще раза в секунду (`update_finish_time()`).

### Пути

`APP_DIR` — папка с `desktop.py` (оттуда загружаются `.ui`), `PROJECT_ROOT` — её
родитель, `MODEL_DIR` — `PROJECT_ROOT/best_model`. В сборке PyInstaller `APP_DIR`
становится `sys._MEIPASS`, а `PROJECT_ROOT` — папкой исполняемого файла, поэтому
один и тот же код работает в обоих случаях.

### Параметры трекера для модели и фона

Меню **Model** (Yolo / ResNet) и **Type of background** (Polygon / Natural) выбирают
параметры фильтра Калмана. Цепочка: `MainForm.set_model / set_background` →
`Models_parameters` → `TrackingAnalysisThread` →
`proseed_tracking(..., model_name, type_of_background)` →
`change_global_var()` в `tracking/ekf_tracker_test.py` (R, Q, mh) и в
`tracking/ekf.py` (V0, W0, шаги подтверждения треков).

| Параметр | YOLO + polygon | YOLO + natural | ResNet + polygon | ResNet + natural |
| --- | --- | --- | --- | --- |
| `R_diag` (шум измерений) | 0.0917, 0.0592, 0.83 | то же | 0.0028, 0.0014, 0.62 | то же |
| `Q` по диагонали (шум процесса) | 0.09, 0.09, 0.01, 0.006, 0.002 | то же | 0.002, 0.002, 0.1, 0.0001, 0.0001 | то же |
| `mh` (порог сопоставления) | 1.7 | 1.5 | 1.7 | 1.5 |
| `V0` (опорная скорость) | 0.0065 м/с | то же | 0.003 м/с | то же |
| `W0` (опорная угловая скорость) | 2.2 рад/с | то же | 2.0 рад/с | то же |
| Шаги Conf / Unconf / Del | 25 / 15 / 40 | то же | 30 / 10 / 30 | то же |

Если перспективной калибровки нет (единичная матрица), `V0` заменяется на скорость,
измеренную по самому видео (см. `estimate_velocity_reference`): значение в метрах
было бы в тысячи раз меньше одного пикселя.

## 4. Справочник по скриптам

Обозначения: *CLI* — запускается как `python <путь> --help`, *lib* — только
импортируется другими модулями.

### detection/yolo/detect.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--test_data_path` | `''` | видео, изображение или папка изображений |
| `--model_path` | `/home/ubuntu/yolo8/Run/Training/weights/best.pt` | веса `.pt` |
| `--conf_threshold` | `0.3` | уверенность рамки |
| `--iou_threshold` | `0.7` | IoU для NMS детектора |
| `--nms_threshold` | `0.3` | IoU объединения рамок в перекрытиях частей |
| `--save_vis` | `True` | писать видео/изображение с разметкой |
| `--overlay_w` | `60` | ширина перекрытия частей, px |
| `--overlay_h` | `30` | высота перекрытия частей, px |
| `--splits_vertical` | `2` | число частей по горизонтали (для выпущенных моделей — 3) |
| `--splits_horizontal` | `2` | число частей по вертикали (для выпущенных моделей — 4) |

Результаты: `<name>.txt` с детекциями, `<name>_pred.mp4` / `_pred.png` с
визуализацией, `predictions/` для папки изображений.
Ключевые функции: `frame_analysis`, `frame_cropped`, `video_cropped`,
`batch_of_cropped_images`, `get_out_kp_bb`, `iou_filter`.

### detection/yolo/train.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--hyp_yaml` | `hyp.yaml` | YAML с аргументами обучения ultralytics (см. [Дообучение](training.md)) |

Результаты: `runs/<name>/weights/best.pt`, `last.pt`, метрики.

### detection/yolo/validate.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--data_yaml` | `''` | YAML датасета |
| `--model_path` | `''` | веса |
| `--conf` | `0.5` | порог уверенности |
| `--iou` | `0.6` | IoU для NMS |
| `--split` | `val` | `train`, `val` или `test` |

Выводит `mAP50-95`, `mAP50`, `mAP75`, среднюю ошибку ключевых точек и угла.

### detection/yolo/intersection_yolo.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--old_root` | `/home/ubuntu/yolo8/data/dataset` | разобранный датасет (`images`, `bboxes`, `keypoints`) |
| `--new_root` | `/home/ubuntu/yolo8/data/cropped` | папка результата |
| `--overlay_w` / `--overlay_h` | `60` / `30` | перекрытие, px |
| `--splits_vertical` / `--splits_horizontal` | `2` / `2` | число частей |

Результат: нарезанные изображения с согласованной разметкой.

### detection/yolo/augmentation_yolo.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--original_data` | `''` | исходный датасет |
| `--final_train_data` | `''` | датасет результата |
| `--epoch` | `40` | сколько раз повторить цикл нарезки |

### detection/yolo/data_gen.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--video_path` | `''` | исходное видео |
| `--data_path` | `''` | датасет, который дополняем |
| `--pref` | `''` | префикс имён сгенерированных файлов |

Генерирует синтетические кадры (три подряд идущих кадра, слитых по каналам),
чтобы увеличить датасет.

### detection/yolo/detect_single_image.py — lib / демо

`detect(image, model_path, conf_thresh, iou_thresh, device=None)` →
`{'bboxes', 'keypoints', 'scores'}`;
`visualize(image, predictions, show_flag=False)` → изображение с отрисовкой.

### detection/resnet/RCNN_model.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `root_path` | `/home/ubuntu/ant_detection/new_dataset` | папка с `Train_data` и `Test_while_train_data` |
| `num_epoch` | `100` | число эпох |
| `train_batch_size` / `test_batch_size` | `32` / `4` | размеры батчей |
| `device` | `gpu` | `cpu` или `gpu` |
| `optim` | `sgd` | оптимизатор |
| `learning_rate` | `0.0001` | скорость обучения |
| `weight_decay` | `0.00005` | L2-штраф |
| `lr_step` | `20` | шаг планировщика скорости обучения |
| `augmentation` | `True` | использовать albumentations |

Результат: веса в папке с именем времени запуска; `get_model(num_classes, weights)`
используется интерфейсом и `universal_RCNN_test.py`.

> Важно: в `RCNN_model.py` аргументы позиционные, поэтому они передаются без `--`
> и строго в указанном порядке.

### detection/resnet/universal_RCNN_test.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--test_data_path` | пример видео | видео, изображение или папка |
| `--model_path` | пример `.pth` | веса |
| `--draw_targets` | `False` | рисовать эталонную разметку (только изображения) |
| `--conf_threshold` | `0.7` | уверенность рамки |
| `--nms_threshold` | `0.15` | NMS в перекрытиях частей |
| `--iou_threshold` | `0.1` | IoU рамок |
| `--overlay_w` / `--overlay_h` | `60` / `30` | перекрытие частей |
| `--splits_vertical` / `--splits_horizontal` | `3` / `2` | число частей |

Результаты: `<name>.yml` с детекциями, `<name>_pred.mp4`.
Ключевые функции: `frame_analysis_resnet`, `frame_cropped_resnet`.

### detection/resnet/universal_intersection.py — CLI

Параметры как у `intersection_yolo.py`; нарезает датасет для ResNet.

### detection/resnet/train.py, engine.py, coco_eval.py, coco_utils.py, transforms.py, presets.py, group_by_aspect_ratio.py, utils.py — lib

Эти файлы происходят из примеров torchvision. `coco_eval.py` исправлен под две
ключевые точки (см. [Дообучение](training.md)). Не переименовывайте их:
`engine.py` и `RCNN_model.py` импортируют друг друга по имени.

### tracking/ekf.py — lib

`multiEKF(ants, R_diag, Q, dt, mh, P_limit, W, H, frame_no, inv_matrix, check_status, model_name)`
— по одному расширенному фильтру Калмана на муравья, сопоставление по ближайшему
соседу, подтверждение траекторий, `write_tracks(path)`, `draw_tracks_cv2(image)`.

### tracking/ekf_linear_sum_assignment.py — lib

Альтернативное сопоставление (венгерский алгоритм через
`scipy.optimize.linear_sum_assignment`). По умолчанию не используется — жадное
сопоставление быстрее; при необходимости подключите его вручную в
`ekf_tracker_test.py` (импорт там закомментирован).

### tracking/ekf_tracker_test.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--yaml_path` | `''` | детекции (`.yml`) или `.txt`-дамп |
| `--video_path` | `''` | исходное видео |
| `--min_score` | `0.8` | минимальная уверенность детекции |
| `--visualisation` | `True` | писать видео с траекториями |
| `--check_status` | `False` | раскрашивать по статусу траектории |
| `--model_name` | `yolo` | `yolo` или `resnet` (параметры движения) |
| `--type_of_background` | `polygon` | `polygon` или `natural` |

Результаты: `<video>/tmp/<video>_tracks.txt`,
`<video>/results/<video>_real_tracks.mp4`.
Необязательный аргумент `progress_callback(done, total)` используется интерфейсом.

### analysis/from_pixels_to_real_coords.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--video_path` | пример | видео |
| `--num_points` | `25` | число точек (минимум 4) |
| `--action` | `T` | `GM` — задать точки и построить матрицу, `T` — преобразовать детекции |

Результаты: `<video>_real_coords.yml` (GM — пары точек, T — преобразованные
детекции), `<video>_matrix.yml` (GM).

### analysis/dynamic_density.py — CLI / GUI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--tracks_path` | пример | траектории `.txt` |
| `--coord_yaml` | пример | координаты области (`plos.yml`) |
| `--input_video_path` | пример | исходное видео |
| `--csv_path` | `''` | необязательная таблица ручного подсчёта для сравнения |

Результат: `dynamic_density.png` рядом с видео.
Функции для интерфейса: `count_all_minutas`, `draw_graficks`.

### analysis/mean_speed.py — CLI / GUI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--tracks_path` | пример | траектории `.txt` |

Результат: `<video>/results/<video>_speed.xlsx`.
Функции для интерфейса: `count_mean_speed`, `read_tracks_from_txt`, `get_speed`.

### analysis/traffic_intensity.py — CLI / GUI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--video_path` | пример | видео |
| `--csv_path` | `''` | необязательная таблица ручного подсчёта |

Просит две точки (линия подсчёта), печатает интенсивность по минутам.
Результат: `<video>/results/<video>_dynamic_intensity.png`.
Функции для интерфейса: `count_intensity`, `draw_intensity_graficks`.

### analysis/density_area.py, analysis/speed_in_area.py — CLI

| Параметр | Описание |
| --- | --- |
| `--video_path` | видео для интерактивного выбора области |

`density_area.py` пишет `<папка_видео>/plos.yml` (4 точки для
`dynamic_density.py`); `speed_in_area.py` пишет
`<video>/tmp/<video>_speed_plos.yml` (полигон для уточнённой скорости).

### analysis/stats2.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--tracks_path` | пример | файл траекторий |

Статистический помощник: стандартное отклонение и необходимое число кадров для
заданного доверительного интервала. Интерфейсом не используется.

### tools/parser.py — CLI

| Параметр | Описание |
| --- | --- |
| `--json_path` | экспорт Label Studio (`.json`) |
| `--images_path` | папка с изображениями |
| `--root_path` | папка результата |
| `--train_fraction` (по умолчанию `0.8`) | доля train |

Создаёт `bboxes/`, `keypoints/` и разбиение.

### tools/mean_error.py — CLI

| Параметр | Описание |
| --- | --- |
| `--root_path` | датасет с изображениями и разметкой |

Печатает среднюю ошибку ключевых точек (для заполнения матрицы шума измерений `R`
фильтра Калмана).

### tools/matching_images.py — CLI

| Параметр | Описание |
| --- | --- |
| `--orig_root` | датасет с изображениями |
| `--new_root` | папка результата |
| `--excel_path` | таблица Excel с номерами кадров |

Сопоставляет кадры двух записей по таблице меток времени.

### tools/mAP_like_resnet.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--model_path` | `''` | веса YOLO |
| `--dir_path` | `''` | датасет |
| `--conf_thr` | `0.5` | уверенность |
| `--nms_thr` | `0.1` | NMS |
| `--iou_thr` | `0.5` | IoU |
| `--overlay_w/h`, `--splits_*` | 60/30, 4/3 | нарезка |

Считает mAP в формате разметки ResNet, чтобы сравнивать детекторы на одних данных.

### tools/parse_speed.py — CLI

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `--dir_path` | пример | корневая папка с результатами |
| `--action` | `1` | `1` — выбор областей, `2` — пересчёт скорости |

### tools/bridge_draw.py — GUI-инструмент

Небольшое окно на PyQt для рисования «мостов» на изображении. Основным
интерфейсом не используется, оставлено для экспериментов с детектором мостов.

### tools/cli.py — lib

`str2bool` — тип argparse, который корректно разбирает `True/False/yes/no/1/0`.

## 5. Где менять поведение

| Что | Где |
| --- | --- |
| Пороги детектора, нарезка, тип фона | `Models_parameters` в `gui/desktop.py` |
| Пороги трекера | `min_ant_score` в `Models_parameters`, `R_diag`, `Q`, `P_limit` в `tracking/ekf.py` |
| Начальная оценка скорости для времени окончания | `TaskEstimate.DEFAULT_DETECTION_RATE` в `gui/desktop.py` |
| Пути к моделям интерфейса | `MODEL_DIR` в `gui/desktop.py` + `best_model/` |
| Число частей (должно совпадать с обучением!) | `--splits_vertical/horizontal`, `Models_parameters` |
| Пороги скорости (остановка / движение) | `analysis/mean_speed.py` (`get_speed`, `count_mean_speed`) |
| Шаг анализа (1 минута) | `distance = FPS * 60` в `analysis/dynamic_density.py` и `traffic_intensity.py` |
| Оформление графиков | `draw_graficks` / `draw_intensity_graficks` |
| Внешний вид интерфейса | файлы `.ui` (Qt Designer); не правьте `desktop.py` ради оформления |

## 6. Сборка exe для Windows

Установщик запускает PyInstaller автоматически в конце, поэтому
`installers\install_windows.bat` сразу создаёт
`dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe`. Чтобы пересобрать без
переустановки, используйте `installers\build_exe_windows.bat`; чтобы пропустить
сборку — запустите установщик с `-NoBuild`.

Команда PyInstaller находится внутри .bat и внутри скрипта установщика. Важные детали:

* `--paths .` обязателен, потому что пакеты лежат в корне репозитория;
* каждый `.ui` передаётся через `--add-data "...;."` и загружается через `APP_DIR`;
* `--collect-all ultralytics` собирает YAML-конфиги библиотеки;
* `best_model/` **не** включается в сборку — папка кладётся рядом с .exe
  (`PROJECT_ROOT` для замороженного приложения — это папка .exe).

Собирайте на той же версии Windows и Python, что будет у пользователей.
Результат — папка (режим one-dir): копировать нужно всю папку, а не только .exe.

## 7. Проверки перед коммитом

```bash
# синтаксис всех файлов
python -m compileall -q .

# неиспользуемые импорты / неопределённые имена (необязательно)
pip install pyflakes
python -m pyflakes detection tracking analysis tools gui

# скрипты запускаются и показывают справку
python detection/yolo/detect.py --help
python tracking/ekf_tracker_test.py --help
python analysis/dynamic_density.py --help
```

Быстрая проверка без GPU и весов:

```bash
python -c "import gui.desktop"    # Qt создаётся только в __main__
python -c "from analysis.from_pixels_to_real_coords import read_matrix"
```

Стиль: четыре пробела, `snake_case` для функций, `CamelCase` для классов,
комментарии на русском допустимы (исходный код русский), docstring у нового кода —
на английском.
