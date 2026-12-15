# Запуск скриптов из командной строки

[English](../en/scripts.md) | **Русский**

Графический интерфейс — рекомендуемый способ обработки видео, но каждый шаг
можно выполнить и из командной строки. Это удобно для пакетной обработки, для
работы на сервере и для отладки.

## Содержание

* [1. Перед началом](#1-перед-началом)
* [2. Общая схема](#2-общая-схема)
* [3. Шаг 1: детектирование](#3-шаг-1-детектирование)
* [4. Шаг 2: реальные координаты (только для скорости и интенсивности)](#4-шаг-2-реальные-координаты-только-для-скорости-и-интенсивности)
* [5. Шаг 3: трекинг](#5-шаг-3-трекинг)
* [6. Шаг 4: анализ](#6-шаг-4-анализ)
* [7. Где появляются результаты](#7-где-появляются-результаты)
* [8. Замечания и ограничения](#8-замечания-и-ограничения)

## 1. Перед началом

Активируйте виртуальное окружение:

```bash
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate.bat         # Windows
```

Все команды ниже записаны для корня проекта (папки с `README.md`).

> **Windows:** используйте в путях прямые слэши (`D:/ant_data/video.mp4`) или
> берите путь в кавычки. Скрипты разбирают пути по `/`, прямые слэши понимает
> любой Windows API — это избавляет от экранирования `\`.

Любой скрипт можно запускать напрямую (`python detection/yolo/detect.py ...`) —
он сам добавляет корень проекта в `sys.path`, поэтому внутренние импорты
работают.

## 2. Общая схема

```
video.mp4
   │
   ├─ 1. detect.py                → video.txt (+ video_pred.mp4)
   │     universal_RCNN_test.py   → video.yml (+ video_pred.mp4)
   │
   ├─ 2. from_pixels_to_real_coords.py --action GM   (точки → матрица)
   │     from_pixels_to_real_coords.py --action T    (необязательно: реальные координаты)
   │
   ├─ 3. ekf_tracker_test.py      → <video>/tmp/video_tracks.txt
   │                                <video>/results/video_real_tracks.mp4
   │
   └─ 4. dynamic_density.py  |  mean_speed.py  |  traffic_intensity.py
```

Шаг 2 нужен только когда результат должен быть в метрах (средняя скорость,
интенсивность движения). Динамическая плотность работает в пикселях.

Детектор всегда обрабатывает кадр **12 частями** (3 × 4 с перекрывающимися
краями). Это не переключатель оптимизации: модели обучены на фрагментах такого
размера. Если изменить `--splits_vertical` / `--splits_horizontal`, точность
упадёт.

## 3. Шаг 1: детектирование

### YOLOv8 (быстро)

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

Результаты рядом с видео:

* `arena_01.txt` — по строке на каждого найденного муравья в каждом кадре (номер
  кадра, рамка, две ключевые точки, уверенность);
* `arena_01_pred.mp4` — видео с нарисованными детекциями (`--save_vis True`).

Полезные параметры:

| Параметр | По умолчанию | Значение |
| --- | --- | --- |
| `--conf_threshold` | `0.3` | минимальная уверенность рамки |
| `--iou_threshold` | `0.7` | порог IoU для NMS детектора |
| `--nms_threshold` | `0.3` | объединение рамок в перекрытиях частей |
| `--overlay_w`, `--overlay_h` | `60`, `30` | ширина/высота перекрытия в пикселях |
| `--splits_vertical`, `--splits_horizontal` | `2`, `2` | число частей; **для выпущенных моделей используйте 3 и 4** |
| `--save_vis` | `True` | `False` — не писать видео, только `.txt` |

Скрипт принимает также одно изображение (`.jpg`, `.png`) и папку с изображениями.

### Keypoint R-CNN / ResNet (медленнее, точнее)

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

Результаты: `arena_01.yml` и видео с разметкой. `--draw_targets True` рисует
эталонную разметку и имеет смысл только для размеченных изображений.

## 4. Шаг 2: реальные координаты (только для скорости и интенсивности)

### 4.1. Построение матрицы преобразования

```bash
python analysis/from_pixels_to_real_coords.py \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --num_points 10 \
    --action GM
```

Откроется окно с первым кадром:

1. двойной клик левой кнопкой — добавить точку;
2. двойной клик колесиком — убрать последнюю точку;
3. для каждой точки введите её реальные координаты (в метрах);
4. **Enter** — сохранить, **Esc** — отменить.

Результат:

* `arena_01_real_coords.yml` — пары пиксельных и реальных координат;
* `arena_01_matrix.yml` — матрица перспективного преобразования.

Нужно минимум 4 точки, 8–12 дают лучший результат. Точки должны покрывать всю
область и не лежать на одной прямой.

### 4.2. Преобразование детекций

```bash
python analysis/from_pixels_to_real_coords.py \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --action T
```

Создаёт `arena_01_real_coords.yml` с детекциями, переведёнными в метры (файл с
парами точек на этом этапе уже не нужен).

## 5. Шаг 3: трекинг

```bash
python tracking/ekf_tracker_test.py \
    --yaml_path /home/user/ant_data/arena_01_real_coords.yml \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --min_score 0.8 \
    --visualisation True \
    --model_name yolo \
    --type_of_background polygon
```

Для динамической плотности без реальных координат передайте файл детекций
напрямую:

```bash
python tracking/ekf_tracker_test.py \
    --yaml_path /home/user/ant_data/arena_01.txt \
    --video_path /home/user/ant_data/arena_01.mp4 \
    --min_score 0.8
```

Результаты:

* `arena_01/tmp/arena_01_tracks.txt` — траектории;
* `arena_01/results/arena_01_real_tracks.mp4` — видео с траекториями.

| Параметр | По умолчанию | Значение |
| --- | --- | --- |
| `--min_score` | `0.8` | минимальная уверенность, чтобы детекция считалась муравьём |
| `--visualisation` | `True` | `False` — только текстовый файл, быстрее |
| `--check_status` | `False` | раскрашивать траектории по статусу (подтверждена / нет) |
| `--model_name` | `yolo` | `yolo` или `resnet` (разные параметры движения) |
| `--type_of_background` | `polygon` | `polygon` или `natural` |

## 6. Шаг 4: анализ

### 6.1. Динамическая плотность

Выберите область подсчёта (4 точки, Enter для подтверждения):

```bash
python analysis/density_area.py --video_path /home/user/ant_data/arena_01.mp4
```

Создаст `plos.yml` рядом с видео. Затем:

```bash
python analysis/dynamic_density.py \
    --tracks_path /home/user/ant_data/arena_01/tmp/arena_01_tracks.txt \
    --coord_yaml /home/user/ant_data/plos.yml \
    --input_video_path /home/user/ant_data/arena_01.mp4
```

Результат: `dynamic_density.png` рядом с видео. Необязательный `--csv_path`
добавляет на график кривую ручного подсчёта для сравнения.

### 6.2. Средняя скорость

После шагов 1–3 с реальными координатами:

```bash
python analysis/mean_speed.py \
    --tracks_path /home/user/ant_data/arena_01/tmp/arena_01_tracks.txt
```

Результат: `arena_01/results/arena_01_speed.xlsx` — по строке на муравья с длиной
пути, временем остановок, временем пути и средними скоростями.

### 6.3. Интенсивность движения

Нужны матрица (шаг 2) и траектории (шаг 3):

```bash
python analysis/traffic_intensity.py \
    --video_path /home/user/ant_data/arena_01.mp4
```

Выберите **две точки**, задающие линию подсчёта. Скрипт выводит интенсивность по
минутам и сохраняет `arena_01/results/arena_01_dynamic_intensity.png`.

## 7. Где появляются результаты

| Файл | Кто создаёт | Содержимое |
| --- | --- | --- |
| `<video>.txt` | `detect.py` | «сырые» детекции (YOLO) |
| `<video>.yml` | `universal_RCNN_test.py` | «сырые» детекции (ResNet) |
| `<video>_pred.mp4` | оба детектора | видео с рамками и ключевыми точками |
| `<video>_real_coords.yml` | `from_pixels_to_real_coords.py` | точки (GM) или детекции в метрах (T) |
| `<video>_matrix.yml` | `from_pixels_to_real_coords.py --action GM` | матрица преобразования |
| `<video>/tmp/<video>_tracks.txt` | `ekf_tracker_test.py` | траектории |
| `<video>/results/<video>_real_tracks.mp4` | `ekf_tracker_test.py` | видео с траекториями |
| `<video>/results/<video>_speed.xlsx` | `mean_speed.py` | таблица скоростей |
| `dynamic_density.png` | `dynamic_density.py` | график плотности |
| `<video>/results/<video>_dynamic_intensity.png` | `traffic_intensity.py` | график интенсивности |

## 8. Замечания и ограничения

* **Переиспользуйте промежуточные файлы.** Если `<video>.txt` уже существует,
  пропустите шаг 1 и передайте его трекеру. Интерфейс делает это автоматически.
* **Длинные видео.** Детектирование — самый медленный шаг; на процессоре
  10-минутное видео может обрабатываться несколько часов. Используйте YOLO или
  видеокарту.
* **Порог уверенности.** `--min_score` трекера намеренно выше порога детектора
  (`0.8` против `0.3`). Понижайте его, только если муравьи теряются.
* **Имена файлов** не должны содержать пробелов, `/`, `'`, `"`, `_` и должны быть
  на латинице.
* **Перезапись результатов.** Повторный запуск шага 4 с другой областью
  перезапишет предыдущий график. Копируйте результаты, которые нужно сохранить.
