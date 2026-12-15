import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# A windowed build (PyInstaller --windowed) has no console: sys.stdout and
# sys.stderr are None, and every print() inside the processing threads would
# crash.  Redirect them to a null stream.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import datetime
import time
import cv2
import math
import yaml
import torch
import shutil
import PyQt5
import traceback
from PyQt5.QtMultimediaWidgets import QVideoWidget, QGraphicsVideoItem
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtCore import QUrl, QSizeF
from PyQt5 import uic, QtWidgets, QtCore, QtGui
from PyQt5.QtCore import Qt, QPointF, QPoint, QTimer, pyqtSlot, QThread, pyqtSignal, QMutex
from PyQt5.QtWidgets import QWidget, QGraphicsScene, QGraphicsView, QGraphicsEllipseItem, QGraphicsPixmapItem, QLabel, QTableWidget, QTableWidgetItem, QPushButton, QVBoxLayout, QHeaderView, QAbstractItemView, QApplication, QGraphicsSimpleTextItem, QGraphicsItem, QLineEdit, QGraphicsLineItem
from PyQt5.QtGui import QPainter, QPen, QPolygonF, QBrush

from detection.yolo.detect import frame_cropped, video_analysis, frame_analysis
from analysis.dynamic_density import draw_graficks, count_all_minutas
from analysis.from_pixels_to_real_coords import read_matrix, change_detections_to_real, save_coords_to_yaml, find_matrix, save_matrix
from tracking.ekf_tracker_test import proseed_tracking
from analysis.mean_speed import count_mean_speed
from analysis.traffic_intensity import draw_intensity_graficks, count_intensity


from detection.resnet.RCNN_model import get_model
from detection.resnet.universal_RCNN_test import frame_cropped_resnet, frame_analysis_resnet

import numpy as np
from ultralytics import YOLO
from collections import OrderedDict
from threading import Thread, Event, Lock, Semaphore
from queue import Queue

# Application paths. They do not depend on the current working directory,
# so the GUI can be started from any folder.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
if getattr(sys, "frozen", False):                       # PyInstaller build
    APP_DIR = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    PROJECT_ROOT = os.path.dirname(sys.executable)
def _model_directories():
    """Folders where the weights may live, in the order of the search."""
    roots = [PROJECT_ROOT]
    if getattr(sys, "frozen", False):
        # The executable is built into dist/AntBehaviorAnalyzer, while the
        # weights stay in the project root: look in the parent folders too.
        parent = os.path.dirname(PROJECT_ROOT)
        roots.extend([parent, os.path.dirname(parent)])
    roots.append(os.getcwd())
    result = []
    for root in roots:
        directory = os.path.join(root, "best_model")
        if directory not in result:
            result.append(directory)
    return result


MODEL_DIRS = _model_directories()


def find_model_file(*relative_paths):
    """Return the first existing model file, or the first candidate as a hint.

    The model zoo uses its own file names (``yolo8m_polygon.pt``,
    ``resnet_polygon.pth``), while the GUI layout uses ``best.pt`` and
    ``resnet_best.pth``.  Both are accepted, in the order given.
    """
    for directory in MODEL_DIRS:
        for rel in relative_paths:
            path = os.path.join(directory, *rel.split("/"))
            if os.path.isfile(path):
                return path
    return os.path.join(MODEL_DIRS[0], *relative_paths[0].split("/"))

SCENE_WIDTH = 600
SCENE_HEIGHT = 300
D_X = 0
D_Y = 0
progress_var = 0

def change_global_var(w, h, dx, dy):
    global SCENE_WIDTH
    global SCENE_HEIGHT
    global D_X
    global D_Y
    SCENE_WIDTH = w
    SCENE_HEIGHT = h
    D_X = dx
    D_Y = dy


# Оценка времени окончания задачи (колонка "Advance finish time").
class TaskEstimate:
    """Estimates the finish time of the task that is being processed.

    The previous implementation used hard-coded constants and multiplied the
    tracking time by the number of crops (12), so the predicted finish time was
    wrong: it equaled the start time for tracking-only tasks and was far too
    large for YOLO.  Here the speed is measured on the fly and the estimate is
    refreshed from the real frame rate of the detector and of the tracker.
    """

    # Rough starting values in seconds per video frame (the frame is split into
    # 12 crops).  They are used only until the first real measurement arrives.
    DEFAULT_DETECTION_RATE = {"yolo": 1.0, "resnet": 10.0}
    DEFAULT_TRACKING_RATE = 0.01

    def __init__(self):
        self.reset(1, False, "")

    def reset(self, total_frames, has_detection, model_name):
        self.total = max(int(total_frames or 0), 1)
        self.has_detection = has_detection
        self.det_done = 0
        self.track_done = 0
        self.det_rate = None
        self.track_rate = None
        self.start = time.monotonic()
        self.track_start = None
        self.track_start_done = 0
        self.default_det_rate = self.DEFAULT_DETECTION_RATE.get(model_name, 5.0)

    def update_detection(self, done):
        """Recompute the detection speed from the processed frames."""
        self.det_done = max(0, min(int(done), self.total))
        elapsed = time.monotonic() - self.start
        if self.det_done > 0 and elapsed > 0:
            self.det_rate = elapsed / self.det_done

    def update_tracking(self, done, total=None):
        """Recompute the tracking speed from the processed frames."""
        if total:
            self.total = max(self.total, int(total))
        done = max(0, min(int(done), self.total))
        now = time.monotonic()
        if self.track_start is None:
            self.track_start = now
            self.track_start_done = done
        self.track_done = done
        processed = done - self.track_start_done
        elapsed = now - self.track_start
        if processed > 0 and elapsed > 0:
            self.track_rate = elapsed / processed

    def seconds_left(self):
        left = 0.0
        if self.has_detection and self.det_done < self.total:
            left += (self.total - self.det_done) * (self.det_rate or self.default_det_rate)
        left += (self.total - self.track_done) * (self.track_rate or self.DEFAULT_TRACKING_RATE)
        return left

    def finish_time(self):
        return datetime.datetime.now() + datetime.timedelta(seconds=self.seconds_left())

# Параметры модели
#TODO: сделать автоматическую подкачку параметров модели из файла какого-то дополнительного к весам
class Models_parameters:
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model_name = "" #"yolo" or "resnet"
    # Пороги детекторов разные. Значения взяты из исходных скриптов:
    #   detect.py (YOLO)                 -> conf 0.3, NMS-IoU 0.7, слияние частей 0.3
    #   universal_RCNN_test.py (ResNet)  -> conf 0.7, NMS-IoU 0.1, слияние частей 0.15
    # Одинаковые пороги для обеих моделей давали у ResNet дубли рамок (две
    # траектории на одного муравья) и ложные срабатывания.
    DETECTION_PARAMETERS = {
        "yolo":   {"conf": 0.3, "iou": 0.7, "nms": 0.3},
        "resnet": {"conf": 0.7, "iou": 0.1, "nms": 0.15},
    }
    conf_threshold = 0.7
    iou_threshold = 0.1
    nms_threshold = 0.15
    save_vis = False
    overlay_w = 60
    overlay_h = 30
    splits_vertical = 3 #4
    splits_horizontal = 4 #3
    #Tracking
    min_ant_score = 0.65
    type_of_background = "polygon"

def apply_detection_parameters(model_name):
    """Set the detection thresholds that belong to the selected model."""
    parameters = Models_parameters.DETECTION_PARAMETERS.get(model_name)
    if parameters:
        Models_parameters.conf_threshold = parameters["conf"]
        Models_parameters.iou_threshold = parameters["iou"]
        Models_parameters.nms_threshold = parameters["nms"]


class ReorderClass(QWidget):
    correct_queue = pyqtSignal()
    final_queue = pyqtSignal(tuple)
    def __init__(self, video_list, task):
        super().__init__()
        self.initUI(video_list, task)

    def initUI(self, video_list, task):
        self.video_list = video_list
        self.task = task
        self.correct_queue.connect(self.send_final_queue)

        self.setWindowTitle('Reorder queue')
        self.setGeometry(100, 100, 600, 500)
        self.layout = QVBoxLayout()

        # Надпись инструкции
        self.instruction_label = QLabel('Use the buttons to assign a new queue processing order. There should be no zeros or duplicate numbers left in the final version.', self)
        self.instruction_label.setWordWrap(True)
        self.layout.addWidget(self.instruction_label)

        # Кнопка
        self.check_button = QPushButton('Reorder', self)
        self.layout.addWidget(self.check_button)
        self.check_button.clicked.connect(self.check_numbers)

        # Таблица с двумя колонками и заданным количеством строк
        self.table = QTableWidget(self)
        self.table.setColumnCount(2)

        self.filtered_videos = [(name, status, number) for name, status, number in self.video_list if status != 'Finished']

        self.table.setRowCount(len(self.filtered_videos))
        self.table.setHorizontalHeaderLabels(['Video', 'Queue number'])

        for i, (name, _, number) in enumerate(self.filtered_videos):
            item = QTableWidgetItem(name)
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(i, 0, item)
            #self.table.setItem(i, 0, QTableWidgetItem(name))
            button = QPushButton('0')
            button.clicked.connect(lambda _, button=button: self.on_button_click(button))
            self.table.setCellWidget(i, 1, button)

        # Выравнивание таблицы по содержимому колонок
        self.header = self.table.horizontalHeader()
        self.header.setSectionResizeMode(QHeaderView.Stretch)  # Растягиваем все столбцы
        self.header.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # Устанавливаем размер первого столбца по содержимому

        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.layout.addWidget(self.table)
        self.setLayout(self.layout)

    def on_button_click(self, button):
        current_value = button.text()
        if current_value == '':
            new_value = '1'
        else:
            new_value = str(int(current_value) + 1)
        if int(new_value) > self.table.rowCount():
            new_value = '1'
        button.setText(new_value)

    def check_numbers(self):
        all_fine = True
        self.d = {}
        wrong_rows = []
        for row in range(self.table.rowCount()):
            button = self.table.cellWidget(row, 1)
            if button is not None:
                value = int(button.text()) if button.text() else 0
                if value == 0:
                    wrong_rows.append(row)
                self.d[row] = value

        unique_values = {}
        unique_keys = []

        for key, value in self.d.items():
            if value not in unique_values:
                unique_values[value] = key
                unique_keys.append(key)
            else:
                unique_keys = [k for k in unique_keys if k != unique_values[value]]

        for row in range(self.table.rowCount()):
            button = self.table.cellWidget(row, 1)
            if row in unique_keys and not row in wrong_rows:
                button.setStyleSheet("background-color: white")
            else:
                all_fine = False
                button.setStyleSheet("background-color: red")

        if all_fine:
            self.correct_queue.emit()


    def send_final_queue(self):
        queue = [name for name, status, number in self.video_list if status == 'finished']
        sorted_video_names = [self.filtered_videos[key][0] for key, value in sorted(self.d.items(), key=lambda item: item[1])]
        queue += sorted_video_names
        self.final_queue.emit((queue, self.task))
        self.close()
    
# Поток для обработки траекторий
class TrackingAnalysisThread(QThread):
    progress_signal = pyqtSignal(str)
    tracking_progress_signal = pyqtSignal(int, int)
    graphic_signal = pyqtSignal(tuple)
    intensity_signal = pyqtSignal(tuple)
    finished_signal = pyqtSignal()

    def __init__(self, *args, **kwargs):
        super().__init__()
        self._finished = False
        self._stop_requested = False
        self.setup_arguments(*args, **kwargs)


    def setup_arguments(self, *args, **kwargs):
        self.model_name = args[0]
        self.data = args[1]
        self.width = args[2]
        self.height = args[3]
        self.task = args[4]

    def detection_finished(self):
        self.finished_detection = True

    def run(self):
        try:
            if not self._stop_requested:
                self._run()
        except Exception as e:
            print(f"Error in TrackingAnalysisThread: {e}")
            traceback.print_exc()
            self.progress_signal.emit(f"Error: {str(e)}")
        finally:
            self._finished = True

    def _run(self):
        name = self.data[0][self.data[0].rfind('/'):self.data[0].rfind('.')]
        save_dir = self.data[0][:self.data[0].rfind('/')] + name
        save_tmp_dir = save_dir + '/tmp'
        save_results_dir = save_dir + '/results'
        '''
        if os.path.exists(save_dir):
            os.rmdir(save_dir)
        os.makedirs(save_tmp_dir)
        os.makedirs(save_results_dir)
        '''
        #matrix_path = self.data[0][:self.data[0].rfind('/')] + name + '_matrix.yml'
        #pixel_path = self.data[0][:self.data[0].rfind('/')] + name + '.yml'
        #new_detection_yaml = pixel_path[:pixel_path.rfind('/')] + name + '_real_coords.yml'
        matrix_path = save_tmp_dir + name + '_matrix.yml'
        pixel_path = save_tmp_dir + name + '.yml'
        new_detection_yaml = save_tmp_dir + name + '_real_coords.yml'
        if os.path.exists(matrix_path):
            matrix = read_matrix(matrix_path)
            matrix = np.array(matrix, dtype=np.float32)
        else:
            matrix = np.eye(3, dtype=np.float32)
        #преобразование в реальные координаты
        #if not os.path.exists(new_detection_yaml):
        change_detections_to_real(pixel_path, matrix)
        self.progress_signal.emit("Tracking...") # отправляем сигнал
        proseed_tracking(new_detection_yaml, self.data[0], Models_parameters.min_ant_score, self.data[3], False, self.model_name, Models_parameters.type_of_background, self._stop_requested, self._report_tracking_progress)
        if not self._stop_requested:
            tracks_path = save_tmp_dir + name + "_tracks.txt"
            print(f"TRACKING PATH: {tracks_path}")
            self.progress_signal.emit("Analysis...") # отправляем сигнал
            if self.task == "D":
                coord_yaml = save_tmp_dir + name + "_plos.yml"
                #Перевод координат точек из координат сцены в координаты размера кадра
                coords = [[self.conv_coord(point.x(), D_X, 0, SCENE_WIDTH - D_X, self.width), self.conv_coord(point.y(), D_Y, 0, SCENE_HEIGHT - D_Y, self.height)] for point in self.data[5]]
                with open(coord_yaml, 'w') as f:
                    yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))
                    yaml.dump(OrderedDict({'video_path': self.data[0], 'coordinates': coords}), f)
                saving_grafic_path = save_results_dir + name + '_dynamic_density.png'
                self.graphic_signal.emit((coord_yaml, matrix_path, tracks_path, self.data[0], "", name, saving_grafic_path))
            elif self.task == "S":
                real_tracks = save_tmp_dir + name + '_tracks.txt'
                count_mean_speed(real_tracks)
            elif self.task == "I":
                saving_grafic_path = save_results_dir + name + '_traffic_intensity.png'
                coords = [[self.conv_coord(point.x(), D_X, 0, SCENE_WIDTH - D_X, self.width), self.conv_coord(point.y(), D_Y, 0, SCENE_HEIGHT - D_Y, self.height)] for point in self.data[5]]
                pix_points = np.array(coords, dtype=np.float32)
                all_intensity = count_intensity(self.data[0], matrix, tracks_path, pix_points)
                self.intensity_signal.emit((all_intensity, "", name, saving_grafic_path))
            self.progress_signal.emit("Finished") # отправляем сигнал
        else:
            self.progress_signal.emit("Interrupted") # отправляем сигнал
        self.finished_signal.emit()

    def conv_coord(self, old, old_min, new_min, old_max, new_max):
        old_range = old_max - old_min
        new_range = new_max - new_min

        converted = (float((old - old_min) * new_range) / old_range) + new_min
        return converted

    def _report_tracking_progress(self, done, total):
        # Called from the tracker for every processed frame.
        self.tracking_progress_signal.emit(int(done), int(total))

    def stop(self):
        self._stop_requested = True

    def is_stopped(self):
        return self._stop_requested

# Поток для обработки детектированием
class VideoProcessingThread(QThread):
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal()

    def __init__(self, *args, **kwargs):
        super().__init__()
        self._finished = False
        self._stop_requested = False
        self.setup_arguments(*args, **kwargs)
        self.progress_var = 0

    def setup_arguments(self, *args, **kwargs):
        self.model_name = args[0]
        self.model = args[1]
        self.device = args[2]
        self.video_path = args[3]
        self.conf = args[4]
        self.iou = args[5]
        self.delta_w = args[6]
        self.delta_h = args[7]
        self.splits_vertical = args[8]
        self.splits_horizontal = args[9]
        self.nms_threshold = args[10]
        self.vis_flag = args[11]

    def run(self):
        try:
            self._run()
        finally:
            self._finished = True

    def _run(self):
        cap = cv2.VideoCapture(self.video_path)
        while not cap.isOpened() and not self._stop_requested:
            cap = cv2.VideoCapture(self.video_path)
            cv2.waitKey(1000)
            print("Openning the file...")
        maxim_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        size = (int(w), int(h))

        name = self.video_path[self.video_path.rfind('/'):self.video_path.rfind('.')]
        save_dir = self.video_path[:self.video_path.rfind('/')] + name
        save_tmp_dir = save_dir + '/tmp'
        save_results_dir = save_dir + '/results'
        if not os.path.exists(save_dir):
            #shutil.rmtree(save_dir)
            os.makedirs(save_tmp_dir)
            os.makedirs(save_results_dir)

        annot_path = save_tmp_dir + name + '.txt'
        if os.path.isfile(annot_path):
            os.remove(annot_path)
        with open(annot_path, 'w') as f:
            for i in [self.video_path, fps, w, h]:
                s = str(i) + '\n'
                f.write(s)

        if self.vis_flag:
            #output_video = self.video_path[:-4] + '_pred.mp4'
            output_video = save_results_dir + name + '_pred.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video, fourcc, fps, size, True)

        while cap.isOpened() and not self._stop_requested:
            success, frame = cap.read()
            if success:
                self.progress_var += 1
                self.progress_signal.emit(self.progress_var) # отправляем сигнал с прогрессом в основной поток
                pred = frame.copy()
                pos_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
                if self.splits_vertical == 0 and self.splits_horizontal == 0:
                    if self.model_name == "yolo":
                        pred = frame_analysis(self.model, self.device, pred, pos_frame, annot_path, self.conf, self.iou, self.vis_flag)
                    elif self.model_name == "resnet":
                        pred = frame_analysis_resnet(self.model, self.device, pred, pos_frame, annot_path, self.conf, self.iou, self.vis_flag)
                else:
                    if self.model_name == "yolo":
                        pred = frame_cropped(self.model, self.device, pred, pos_frame, annot_path, self.conf, self.iou, self.delta_w, self.delta_h, self.splits_vertical, self.splits_horizontal, self.nms_threshold, self.vis_flag)
                    elif self.model_name == "resnet":
                        pred = frame_cropped_resnet(self.model, self.device, pred, pos_frame, annot_path, self.conf, self.iou, self.delta_w, self.delta_h, self.splits_vertical, self.splits_horizontal, self.nms_threshold, self.vis_flag)
                if self.vis_flag:
                    out.write(pred)
                if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
                    break
                if self._stop_requested:
                    break

        if self.vis_flag:
            out.release()

        cap.release()
        #cv2.destroyAllWindows()
        self.finished_signal.emit()

    def stop(self):
        self._stop_requested = True

    def is_stopped(self):
        return self._stop_requested


class TrafficScene(QtWidgets.QGraphicsScene):
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.is_active = False # Для активации события простановки точек
        self.installEventFilter(self)
        self.points = [] # Для хранения точек будущей линии
        self.crossed_points = []
        self.d_x = 0 # Отступ по х по сцене до видео
        self.d_y = 0 # Отступ по у по сцене до видео
        self.setBackgroundBrush(Qt.transparent)
        self.setForegroundBrush(Qt.transparent)

    # Обработник двойного клика
    def eventFilter(self, obj, event):
        if self.is_active:
            # Обработчик активен, когда количество точек меньше 4
            if len(self.points) < 2:
                # Прорисовывание точки, если был двойной клик левой кнопки мыши
                if event.type() == QtCore.QEvent.GraphicsSceneMouseDoubleClick and event.button() == Qt.LeftButton:
                    pos = event.scenePos()
                    if self.sceneRect != None and (pos.x() >= (0 + self.d_x) and pos.x() <= (600 - self.d_x) and pos.y() >= (0 + self.d_y) and pos.y() <= (300 - self.d_y)):
                        #print(f"x: {pos.x()}, y: {pos.y()}")
                        point_item = QGraphicsEllipseItem(pos.x() - 5, pos.y() - 5, 10, 10)
                        point_item.setPen(QPen(Qt.red))
                        point_item.setZValue(2)
                        self.addItem(point_item)
                        self.points.append(pos)
                # Удаление точки, если был двойной клик правой кнопки мыши
                elif event.type() == QtCore.QEvent.GraphicsSceneMouseDoubleClick and event.button() == Qt.RightButton:
                    if len(self.points) > 0:
                        #print(f"deleted {self.points[-1]}")
                        deteled_point = self.points.pop()
                        for item in self.items():
                            if isinstance(item, QGraphicsEllipseItem):
                                if item.rect().center().x() == deteled_point.x() and item.rect().center().y() == deteled_point.y():
                                    self.removeItem(item)
                        self.view.update()
            # По достижении 2 точек, рисуется линия пересечения
            else:
                top_left = (self.d_x, self.d_y)
                bottom_right = (600 - self.d_x, 300 - self.d_y)
                start_point = self.points[0]
                end_point = self.points[-1]
                x1, y1 = start_point.x(), start_point.y()
                x2, y2 = end_point.x(), end_point.y()

                if x1 == x2:
                    # Vertical line
                    x = x1
                    y1 = min(y1, y2)
                    y2 = max(y1, y2)
                elif y1 == y2:
                    # Horizontal line
                    y = y1
                    x1 = min(x1, x2)
                    x2 = max(x1, x2)
                else:
                    # Calculate the slope and intercept
                    m = (y2 - y1) / (x2 - x1)
                    b = y1 - m * x1

                    # Calculate intersection with top and bottom edges
                    x_top = (top_left[1] - b) / m
                    x_bottom = (bottom_right[1] - b) / m
                    y_left = m * top_left[0] + b
                    y_right = m * bottom_right[0] + b

                    # Find the intersection points within the scene boundaries
                    intersections = []
                    if top_left[0] <= x_top <= bottom_right[0]:
                        intersections.append((x_top, top_left[1]))
                    if top_left[0] <= x_bottom <= bottom_right[0]:
                        intersections.append((x_bottom, bottom_right[1]))
                    if top_left[1] <= y_left <= bottom_right[1]:
                        intersections.append((top_left[0], y_left))
                    if top_left[1] <= y_right <= bottom_right[1]:
                        intersections.append((bottom_right[0], y_right))

                    if intersections:
                        # Draw the line from the start point to the closest intersection point
                        first = min(intersections, key=lambda p: ((p[0] - x1) ** 2 + (p[1] - y1) ** 2))
                        second = max(intersections, key=lambda p: ((p[0] - x1) ** 2 + (p[1] - y1) ** 2))
                        line_item = QGraphicsLineItem(first[0], first[1], second[0], second[1])
                        self.crossed_points = [[first[0], first[1]], [second[0], second[1]]]
                        line_item.setPen(QPen(Qt.green))
                        line_item.setZValue(2)
                        self.addItem(line_item)

        return super().eventFilter(obj, event)


class SpeedScene(QtWidgets.QGraphicsScene):
    pointsChanged = pyqtSignal(int)  # Сигнал для отправки количества точек
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.is_active = False # Для активации события простановки точек
        self.installEventFilter(self)
        self.points = [] # Для хранения точек будущего полигона
        self.d_x = 0 # Отступ по х по сцене до видео
        self.d_y = 0 # Отступ по у по сцене до видео
        self.setBackgroundBrush(Qt.transparent)
        self.setForegroundBrush(Qt.transparent)

    # Обработник двойного клика
    def eventFilter(self, obj, event):
        if self.is_active:
            # Прорисовывание точки, если был двойной клик левой кнопки мыши
            if event.type() == QtCore.QEvent.GraphicsSceneMouseDoubleClick and event.button() == Qt.LeftButton:
                pos = event.scenePos()
                if self.sceneRect != None and (pos.x() >= (0 + self.d_x) and pos.x() <= (600 - self.d_x) and pos.y() >= (0 + self.d_y) and pos.y() <= (300 - self.d_y)):
                    #print(f"x: {pos.x()}, y: {pos.y()}")
                    point_item = QGraphicsEllipseItem(pos.x() - 5, pos.y() - 5, 10, 10)
                    point_item.setPen(QPen(Qt.red))
                    point_item.setZValue(2)
                    # Добавление текстовой метки с порядковым номером
                    text_item = QGraphicsSimpleTextItem(str(len(self.points) + 1))
                    text_item.setPos(pos.x() - 5, pos.y() - 15)
                    text_item.setParentItem(point_item)
                    self.addItem(point_item)
                    self.points.append(pos)
                    self.pointsChanged.emit(len(self.points))  # Отправка сигнала при добавлении точки
            # Удаление точки, если был двойной клик правой кнопки мыши
            elif event.type() == QtCore.QEvent.GraphicsSceneMouseDoubleClick and event.button() == Qt.RightButton:
                if len(self.points) > 0:
                    #print(f"deleted {self.points[-1]}")
                    deteled_point = self.points.pop()
                    for item in self.items():
                        if isinstance(item, QGraphicsEllipseItem):
                            if item.rect().center().x() == deteled_point.x() and item.rect().center().y() == deteled_point.y():
                                self.removeItem(item)
                    self.view.update()
                    self.pointsChanged.emit(len(self.points))  # Отправка сигнала при удалении точки
        return super().eventFilter(obj, event)


class DynamicDensityScene(QtWidgets.QGraphicsScene):
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.is_active = False # Для активации события простановки точек
        self.installEventFilter(self)
        self.points = [] # Для хранения точек будущего полигона
        self.d_x = 0 # Отступ по х по сцене до видео
        self.d_y = 0 # Отступ по у по сцене до видео
        self.setBackgroundBrush(Qt.transparent)
        self.setForegroundBrush(Qt.transparent)
    
    # Обработник двойного клика
    def eventFilter(self, obj, event):
        if self.is_active:
            # Обработчик активен, когда количество точек меньше 4
            if len(self.points) < 4:
                # Прорисовывание точки, если был двойной клик левой кнопки мыши
                if event.type() == QtCore.QEvent.GraphicsSceneMouseDoubleClick and event.button() == Qt.LeftButton:
                    pos = event.scenePos()
                    if self.sceneRect != None and (pos.x() >= (0 + self.d_x) and pos.x() <= (600 - self.d_x) and pos.y() >= (0 + self.d_y) and pos.y() <= (300 - self.d_y)):
                        #print(f"x: {pos.x()}, y: {pos.y()}")
                        point_item = QGraphicsEllipseItem(pos.x() - 5, pos.y() - 5, 10, 10)
                        point_item.setPen(QPen(Qt.red))
                        point_item.setZValue(2)
                        self.addItem(point_item)
                        self.points.append(pos)
                # Удаление точки, если был двойной клик правой кнопки мыши
                elif event.type() == QtCore.QEvent.GraphicsSceneMouseDoubleClick and event.button() == Qt.RightButton:
                    if len(self.points) > 0:
                        #print(f"deleted {self.points[-1]}")
                        deteled_point = self.points.pop()
                        for item in self.items():
                            if isinstance(item, QGraphicsEllipseItem):
                                if item.rect().center().x() == deteled_point.x() and item.rect().center().y() == deteled_point.y():
                                    self.removeItem(item)
                        self.view.update()
            # По достижении 4 точек, рисуется область подсчета динамической плотности
            else:
                polygon = QPolygonF()
                # Сортировка точек, чтобы прорисовывался замкнутый полигон все зависимости от порядка выбора точек
                sorted_points = self.sort_points(self.points)
                for point in sorted_points:
                    ellipse_item = QGraphicsEllipseItem(point.x() - 5, point.y() - 5, 10, 10)
                    ellipse_item.setBrush(QBrush(Qt.red))
                    ellipse_item.setPen(QPen(Qt.red))
                    ellipse_item.setZValue(2)
                    self.addItem(ellipse_item)
                    polygon.append(point)
                polygon_item = QtWidgets.QGraphicsPolygonItem(polygon)
                polygon_item.setBrush(QBrush(Qt.transparent))
                polygon_item.setPen(QPen(Qt.green))
                polygon_item.setZValue(2)
                self.addItem(polygon_item)
        return super().eventFilter(obj, event)
    
    # Функция, которая образует из точек замкнутый четырехугольник
    def sort_points(self, points):
        center = (sum(p.x() for p in points)/len(points), sum(p.y() for p in points)/len(points))
        angles = {}
        for j, point in enumerate(points):
            #r = ((center[0] - point.x()) ** 2 + (center[1] - point.y()) ** 2) ** 0.5
            theta = math.atan2(center[1] - point.y(), center[0] - point.x())
            angles[j] = theta
            
        sorted_angles = sorted(angles, key=angles.get)
        sorted_points = [points[i] for i in sorted_angles]
        return sorted_points

    
class DensityForm(QtWidgets.QDialog):
    #Сигнал для передачи данных между формами
    data_selected = QtCore.pyqtSignal(tuple)
    def __init__(self):
        super().__init__()
        uic.loadUi(os.path.join(APP_DIR, 'DynamicDensityParam.ui'), self)
        self.setFixedSize(self.width(), self.height())
        self.auto_brouse_model()
        # Кнопка подгрузки видео через проводник
        self.pushButton.clicked.connect(self.browse_video)
        # Кнопка подгрузки модели через проводник
        self.pushButton_3.clicked.connect(self.browse_model)
        # Кнопка подгрузки детекций через проводник
        self.pushButton_4.clicked.connect(self.browse_detections)
        # Кнопка отправки задачи в очередь
        self.pushButton_5.clicked.connect(self.add_row_to_table)
        # Кнопка очистки полигона
        self.pushButton_6.setEnabled(False)
        self.pushButton_6.clicked.connect(self.clear_area)
        self.video_path = None
        
        # Инициализация сцены
        self.player = QMediaPlayer()
        video_widget_index = self.gridLayout_3.indexOf(self.video_widget)
        row, column, _, _ = self.gridLayout_3.getItemPosition(video_widget_index)
        self.points_view = QGraphicsView(self)
        self.points_view.setStyleSheet("background:transparent;")
        self.points_scene = DynamicDensityScene(self.points_view)
        self.points_scene.setBackgroundBrush(Qt.transparent)
        self.points_scene.setForegroundBrush(Qt.transparent)
        self.points_view.setScene(self.points_scene)
        self.points_scene.setSceneRect(0, 0, 600, 300)
        self.gridLayout_3.addWidget(self.points_view, row, column, 1, 2)
        self.gridLayout_3.removeWidget(self.video_widget)
        self.video_widget.deleteLater()


    # Подгрузка видео по пути
    def browse_video(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit_3.setText(filename[0])
        self.video_path = filename[0]
        if os.path.isfile(self.video_path) and (self.video_path.split('.')[-1].lower() == "mp4" or self.video_path.split('.')[-1].lower() == "mov"):
            self.pushButton_6.setEnabled(True)
            self.points_scene.is_active = True
            self.load_video_and_display_first_frame()
            self.update()
        else:
            self.video_path = ""
            error_message = QtWidgets.QMessageBox()
            error_message.setIcon(QtWidgets.QMessageBox.Critical)
            error_message.setText("You must specify the paths to the video")
            error_message.setWindowTitle("Error")
            error_message.exec_()
        self.find_detections()
       
    # Загружает и отображает видео
    def load_video_and_display_first_frame(self):
        self.points_scene.setBackgroundBrush(Qt.transparent)
        media = QMediaContent(QUrl.fromLocalFile(self.video_path))
        self.player.setMedia(media)
        self.videoItem = QGraphicsVideoItem()
        self.videoItem.setMediaObject(self.player)
        sceneRect = self.points_scene.sceneRect()
        self.videoItem.setPos((sceneRect.width() - 600) / 2, (sceneRect.height() - 300) / 2)
        self.videoItem.setSize(QSizeF(600, 300))
        self.videoItem.setZValue(1)
        self.points_scene.addItem(self.videoItem)
        self.points_scene.sceneRect = sceneRect
        self.player.mediaStatusChanged.connect(self.play_video)

    def play_video(self, status):
        video_frame = self.videoItem.nativeSize()
        if status == QMediaPlayer.LoadedMedia:
            self.player.play()
            video_frame = self.videoItem.nativeSize()
            video_width = self.videoItem.boundingRect().width()
            video_height = self.videoItem.boundingRect().height()
            # Определение полос отступа от видео
            self.points_scene.d_x = round((self.points_scene.sceneRect.width() - round(video_width)) / 2)
            self.points_scene.d_y = round((self.points_scene.sceneRect.height() - round(video_height)) / 2)
            change_global_var(self.points_scene.sceneRect.width(), self.points_scene.sceneRect.height(), self.points_scene.d_x, self.points_scene.d_y)
        #elif self.player.state() == QMediaPlayer.PlayingState:
            # Освобождение ресурсов
            #self.player.deleteLater()

    # Указание  пути до весов модели
    def browse_model(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit.setText(filename[0])

    def auto_brouse_model(self):
        # Путь к весам всегда строится от корня проекта (не от текущей папки).
        model_path = ""
        if Models_parameters.model_name == "yolo":
            if Models_parameters.type_of_background == 'polygon':
                model_path = find_model_file("polygon_yolo/weights/best.pt",
                                             "yolo8m_polygon.pt", "best.pt")
            elif Models_parameters.type_of_background == 'natural':
                model_path = find_model_file("natural_sub_yolo/weights/best.pt",
                                             "yolo8m_polygon_sand_birch.pt",
                                             "yolo8m_naturate_substrate.pt")
        elif Models_parameters.model_name == "resnet":
            model_path = find_model_file("resnet_best.pth", "resnet_polygon.pth")

        model_path = os.path.normpath(model_path)

        if model_path and os.path.isfile(model_path):
            self.lineEdit.setText(model_path)

    def find_detections(self):
        if self.video_path != "":
            name = self.video_path[self.video_path.rfind('/') + 1 : self.video_path.rfind('.')]
            det_path = self.video_path[:-4] + "/tmp/" + name + ".txt"
            if os.path.exists(det_path):
                self.lineEdit_2.setText(det_path)
            real_coords = self.video_path[:-4] + "/tmp/" + name + "_real_coords.yml"
            if os.path.exists(real_coords) and os.path.exists(det_path):
                self.lineEdit_2.setText(real_coords)

        
    # Указание  пути до детекций
    def browse_detections(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit_2.setText(filename[0])

    # Добавление строки в таблицу очереди
    def add_row_to_table(self):
        video = self.lineEdit_3.text()
        model = self.lineEdit.text()
        detections = self.lineEdit_2.text()
        task = ""
        progress = "0%"
        save_track = self.checkBox.isChecked()
        if (model != '' or detections != '') and len(self.points_scene.points) == 4:
            if detections == '':
                task = "D + DD"
            else:
                task = "DD"
            data_tuple = (video, model, detections, save_track, task, self.points_scene.points)
            self.data_selected.emit(data_tuple)
            self.close()
        else:
            if len(self.points_scene.points) != 4:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("You must specify the area of interest")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("You must specify the paths to the model and video for processing")
                error_message.setWindowTitle("Error")
                error_message.exec_()
    
    # Очищает сцену от точек и полигона
    def clear_area(self):
        for item in self.points_scene.items():
            if isinstance(item, QGraphicsEllipseItem) or isinstance(item, QtWidgets.QGraphicsPolygonItem):
                self.points_scene.removeItem(item)
        self.points_view.update()
        self.points_scene.points = []
    

class TrafficForm(QtWidgets.QDialog):
    data_selected = QtCore.pyqtSignal(tuple)
    def __init__(self):
        super().__init__()
        uic.loadUi(os.path.join(APP_DIR, 'TrafficIntensity.ui'), self)
        self.setFixedSize(self.width(), self.height())
        self.auto_brouse_model()
        # Кнопка подгрузки видео через проводник
        self.pushButton.clicked.connect(self.browse_video)
        # Кнопка подгрузки модели через проводник
        self.pushButton_3.clicked.connect(self.browse_model)
        # Кнопка подгрузки детекций через проводник
        self.pushButton_4.clicked.connect(self.browse_detections)
        # Кнопка отправки задачи в очередь
        self.pushButton_5.clicked.connect(self.add_row_to_table)
        # Кнопка очистки полигона
        self.pushButton_6.setEnabled(False)
        self.pushButton_6.clicked.connect(self.clear_area)
        self.video_path = None

        # Инициализация сцены
        self.player = QMediaPlayer()
        video_widget_index = self.gridLayout_3.indexOf(self.video_widget)
        row, column, _, _ = self.gridLayout_3.getItemPosition(video_widget_index)
        self.points_view = QGraphicsView(self)
        self.points_view.setStyleSheet("background:transparent;")
        self.points_scene = TrafficScene(self.points_view)
        self.points_scene.setBackgroundBrush(Qt.transparent)
        self.points_scene.setForegroundBrush(Qt.transparent)
        self.points_view.setScene(self.points_scene)
        self.points_scene.setSceneRect(0, 0, 600, 300)
        self.gridLayout_3.addWidget(self.points_view, row, column, 1, 2)
        self.gridLayout_3.removeWidget(self.video_widget)
        self.video_widget.deleteLater()

        # Подгрузка видео по пути
    def browse_video(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit_3.setText(filename[0])
        self.video_path = filename[0]
        if os.path.isfile(self.video_path) and (self.video_path.split('.')[-1].lower() == "mp4" or self.video_path.split('.')[-1].lower() == "mov"):
            self.pushButton_6.setEnabled(True)
            self.points_scene.is_active = True
            self.load_video_and_display_first_frame()
            self.update()
        else:
            self.video_path = ""
            error_message = QtWidgets.QMessageBox()
            error_message.setIcon(QtWidgets.QMessageBox.Critical)
            error_message.setText("You must specify the paths to the video")
            error_message.setWindowTitle("Error")
            error_message.exec_()

        self.find_detections()

    # Загружает и отображает видео
    def load_video_and_display_first_frame(self):
        self.points_scene.setBackgroundBrush(Qt.transparent)
        media = QMediaContent(QUrl.fromLocalFile(self.video_path))
        self.player.setMedia(media)
        self.videoItem = QGraphicsVideoItem()
        self.videoItem.setMediaObject(self.player)
        sceneRect = self.points_scene.sceneRect()
        self.videoItem.setPos((sceneRect.width() - 600) / 2, (sceneRect.height() - 300) / 2)
        self.videoItem.setSize(QSizeF(600, 300))
        self.videoItem.setZValue(1)
        self.points_scene.addItem(self.videoItem)
        self.points_scene.sceneRect = sceneRect
        self.player.mediaStatusChanged.connect(self.play_video)

    def play_video(self, status):
        video_frame = self.videoItem.nativeSize()
        if status == QMediaPlayer.LoadedMedia:
            self.player.play()
            video_frame = self.videoItem.nativeSize()
            video_width = self.videoItem.boundingRect().width()
            video_height = self.videoItem.boundingRect().height()
            # Определение полос отступа от видео
            self.points_scene.d_x = round((self.points_scene.sceneRect.width() - round(video_width)) / 2)
            self.points_scene.d_y = round((self.points_scene.sceneRect.height() - round(video_height)) / 2)
            change_global_var(self.points_scene.sceneRect.width(), self.points_scene.sceneRect.height(), self.points_scene.d_x, self.points_scene.d_y)
        #elif self.player.state() == QMediaPlayer.PlayingState:
            # Освобождение ресурсов
            #self.player.deleteLater()

    def auto_brouse_model(self):
        # Путь к весам всегда строится от корня проекта (не от текущей папки).
        model_path = ""
        if Models_parameters.model_name == "yolo":
            if Models_parameters.type_of_background == 'polygon':
                model_path = find_model_file("polygon_yolo/weights/best.pt",
                                             "yolo8m_polygon.pt", "best.pt")
            elif Models_parameters.type_of_background == 'natural':
                model_path = find_model_file("natural_sub_yolo/weights/best.pt",
                                             "yolo8m_polygon_sand_birch.pt",
                                             "yolo8m_naturate_substrate.pt")
        elif Models_parameters.model_name == "resnet":
            model_path = find_model_file("resnet_best.pth", "resnet_polygon.pth")

        model_path = os.path.normpath(model_path)

        if model_path and os.path.isfile(model_path):
            self.lineEdit.setText(model_path)

    def find_detections(self):
        if self.video_path != "":
            name = self.video_path[self.video_path.rfind('/') + 1 : self.video_path.rfind('.')]
            det_path = self.video_path[:-4] + "/tmp/" + name + ".txt"
            if os.path.exists(det_path):
                self.lineEdit_2.setText(det_path)
            real_coords = self.video_path[:-4] + "/tmp/" + name + "_real_coords.yml"
            if os.path.exists(real_coords) and os.path.exists(det_path):
                self.lineEdit_2.setText(real_coords)

    # Указание  пути до весов модели
    def browse_model(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit.setText(filename[0])

    # Указание  пути до детекций
    def browse_detections(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit_2.setText(filename[0])

    # Очищает сцену от точек и линии
    def clear_area(self):
        for item in self.points_scene.items():
            if isinstance(item, QGraphicsEllipseItem) or isinstance(item, QtWidgets.QGraphicsLineItem):
                self.points_scene.removeItem(item)
        self.points_view.update()
        self.points_scene.points = []

    # Добавление строки в таблицу очереди
    def add_row_to_table(self):
        video = self.lineEdit_3.text()
        model = self.lineEdit.text()
        detections = self.lineEdit_2.text()
        task = ""
        progress = "0%"
        save_track = self.checkBox.isChecked()
        if (model != '' or detections != '') and len(self.points_scene.points) == 2:
            if detections == '':
                task = "D + TI"
            else:
                task = "TI"
            data_tuple = (video, model, detections, save_track, task, self.points_scene.points)
            self.data_selected.emit(data_tuple)
            self.close()
        else:
            if len(self.points_scene.points) != 2:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("You must specify the line of crossing")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("You must specify the paths to the model and video for processing")
                error_message.setWindowTitle("Error")
                error_message.exec_()


class AssignClass(QtWidgets.QDialog):
    coords = pyqtSignal(list)

    def __init__(self, num_points):
        super().__init__()
        self.initUI(num_points)

    def initUI(self, num_points):
        self.setWindowTitle('Assign points')
        self.setGeometry(100, 100, 300, 600)
        self.setFixedWidth(300)
        self.layout = QVBoxLayout()

        # Надпись инструкции
        self.instruction_label = QLabel('Provide both real coordinates for each point you place. Measurements are in meters.', self)
        self.instruction_label.setWordWrap(True)
        self.layout.addWidget(self.instruction_label)

        # Кнопка
        self.assign_button = QPushButton('Assign', self)
        self.layout.addWidget(self.assign_button)
        self.assign_button.clicked.connect(self.check_numbers)

        self.table = QTableWidget(self)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Point", "X", "Y"])
        self.table.setRowCount(num_points)

        locale = QtCore.QLocale(QtCore.QLocale.English)
        QtCore.QLocale.setDefault(locale)

        for i in range(num_points):
            #self.table.insertRow(i)
            item = QTableWidgetItem(str(i+1))
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(i, 0, item)

            x_input = QLineEdit()
            double_validator = QtGui.QDoubleValidator()
            double_validator.setLocale(locale)
            x_input.setValidator(double_validator)
            self.table.setCellWidget(i, 1, x_input)

            y_input = QLineEdit()
            double_validator = QtGui.QDoubleValidator()
            double_validator.setLocale(locale)
            y_input.setValidator(double_validator)
            self.table.setCellWidget(i, 2, y_input)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)

        self.layout.addWidget(self.table)
        self.setLayout(self.layout)

    def check_numbers(self):
        empty_fields = []
        coordinates = []
        for i in range(self.table.rowCount()):
            x_item = self.table.cellWidget(i, 1)
            y_item = self.table.cellWidget(i, 2)
            if x_item.text() == '' or y_item.text() == '':
                empty_fields.append(i)
                x_item.setStyleSheet("background-color: pink;")
                y_item.setStyleSheet("background-color: pink;")
            else:
                coordinates.append((float(x_item.text()), float(y_item.text())))

        if not empty_fields:
            self.coords.emit(coordinates)
            self.close()

class SpeedForm(QtWidgets.QDialog):
    #Сигнал для передачи данных между формами
    data_selected = QtCore.pyqtSignal(tuple)
    def __init__(self):
        super().__init__()
        uic.loadUi(os.path.join(APP_DIR, 'MeanSpeed.ui'), self)
        self.setFixedSize(self.width(), self.height())
        self.auto_brouse_model()
        # Кнопка подгрузки видео через проводник
        self.pushButton.clicked.connect(self.browse_video)
        # Кнопка подгрузки модели через проводник
        self.pushButton_3.clicked.connect(self.browse_model)
        # Кнопка подгрузки детекций через проводник
        self.pushButton_4.clicked.connect(self.browse_detections)
        # Кнопка отправки задачи в очередь
        self.pushButton_5.clicked.connect(self.add_row_to_table)
        # Кнопка для вызова сопоставления
        self.pushButton_6.clicked.connect(self.assign_points)
        self.video_path = None
        self.wight = None
        self.hight = None
        self.matrix = None

        # Инициализация сцены
        self.player = QMediaPlayer()
        video_widget_index = self.gridLayout_3.indexOf(self.video_widget)
        row, column, _, _ = self.gridLayout_3.getItemPosition(video_widget_index)
        self.points_view = QGraphicsView(self)
        self.points_view.setStyleSheet("background:transparent;")
        self.points_scene = SpeedScene(self.points_view)
        self.points_scene.setBackgroundBrush(Qt.transparent)
        self.points_scene.setForegroundBrush(Qt.transparent)
        self.points_view.setScene(self.points_scene)
        self.points_scene.setSceneRect(0, 0, 600, 300)
        self.gridLayout_3.addWidget(self.points_view, row, column, 1, 2)
        self.gridLayout_3.removeWidget(self.video_widget)
        self.video_widget.deleteLater()

        self.points_scene.pointsChanged.connect(self.enable_assign)

    @pyqtSlot(int)
    def enable_assign(self, num_points):
        if num_points < 4:
            self.pushButton_6.setEnabled(False)
        else:
            self.pushButton_6.setEnabled(True)

    def assign_points(self):
        self.points_scene.is_active = False
        form = AssignClass(len(self.points_scene.points))
        form.coords.connect(self.count_matrix)
        self.assign_form = form
        self.assign_form.exec_()
        #self.assign_form.show()
        #self.assign_form.setFocus()

    def conv_coord(self, old, old_min, new_min, old_max, new_max):
        old_range = old_max - old_min
        new_range = new_max - new_min

        converted = (float((old - old_min) * new_range) / old_range) + new_min
        return converted

    @pyqtSlot(list)
    def count_matrix(self, coords):
        list_coords = [list(t) for t in coords]
        pixel_coords = [[self.conv_coord(point.x(), 0, 0, 100, self.wight), self.conv_coord(point.y(), 0, 0, 100, self.hight)] for point in self.points_scene.points]
        name = self.video_path[self.video_path.rfind('/'):self.video_path.rfind('.')]
        save_dir = self.video_path[:self.video_path.rfind('/')] + name
        save_tmp_dir = save_dir + '/tmp'
        save_results_dir = save_dir + '/results'
        if not os.path.exists(save_dir):
            os.makedirs(save_tmp_dir)
            os.makedirs(save_results_dir)
        yaml_path = save_tmp_dir + name + "_real_coords.yml"
        save_coords_to_yaml(yaml_path, pixel_coords, list_coords, self.video_path)
        matrix = find_matrix((pixel_coords, list_coords))
        matrix_path = save_tmp_dir + name + '_matrix.yml'
        save_matrix(matrix_path, matrix)
        self.matrix = matrix


    # Подгрузка видео по пути
    def browse_video(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/media/ubuntu/Новый том/ant_detection/compute_files/speed_analysis/')
            #filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit_3.setText(filename[0])
        self.video_path = filename[0]
        if os.path.isfile(self.video_path) and (self.video_path.split('.')[-1].lower() == "mp4" or self.video_path.split('.')[-1].lower() == "mov"):
            cap = cv2.VideoCapture(self.video_path)
            self.wight = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            self.hight = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            self.points_scene.is_active = True
            self.load_video_and_display_first_frame()
            self.update()
        else:
            self.video_path = ""
            error_message = QtWidgets.QMessageBox()
            error_message.setIcon(QtWidgets.QMessageBox.Critical)
            error_message.setText("You must specify the paths to the video")
            error_message.setWindowTitle("Error")
            error_message.exec_()
        self.find_detections()


    # Загружает и отображает видео
    def load_video_and_display_first_frame(self):
        self.points_scene.setBackgroundBrush(Qt.transparent)
        media = QMediaContent(QUrl.fromLocalFile(self.video_path))
        self.player.setMedia(media)
        self.videoItem = QGraphicsVideoItem()
        self.videoItem.setMediaObject(self.player)
        sceneRect = self.points_scene.sceneRect()
        self.videoItem.setPos((sceneRect.width() - 600) / 2, (sceneRect.height() - 300) / 2)
        self.videoItem.setSize(QSizeF(600, 300))
        self.videoItem.setZValue(1)
        self.points_scene.addItem(self.videoItem)
        self.points_scene.sceneRect = sceneRect
        self.player.mediaStatusChanged.connect(self.play_video)

    def play_video(self, status):
        video_frame = self.videoItem.nativeSize()
        if status == QMediaPlayer.LoadedMedia:
            self.player.play()
            video_frame = self.videoItem.nativeSize()
            video_width = self.videoItem.boundingRect().width()
            video_height = self.videoItem.boundingRect().height()
            # Определение полос отступа от видео
            self.points_scene.d_x = round((self.points_scene.sceneRect.width() - round(video_width)) / 2)
            self.points_scene.d_y = round((self.points_scene.sceneRect.height() - round(video_height)) / 2)
            change_global_var(self.points_scene.sceneRect.width(), self.points_scene.sceneRect.height(), self.points_scene.d_x, self.points_scene.d_y)
        #elif self.player.state() == QMediaPlayer.PlayingState:
            # Освобождение ресурсов
            #self.player.deleteLater()

    def auto_brouse_model(self):
        # Путь к весам всегда строится от корня проекта (не от текущей папки).
        model_path = ""
        if Models_parameters.model_name == "yolo":
            if Models_parameters.type_of_background == 'polygon':
                model_path = find_model_file("polygon_yolo/weights/best.pt",
                                             "yolo8m_polygon.pt", "best.pt")
            elif Models_parameters.type_of_background == 'natural':
                model_path = find_model_file("natural_sub_yolo/weights/best.pt",
                                             "yolo8m_polygon_sand_birch.pt",
                                             "yolo8m_naturate_substrate.pt")
        elif Models_parameters.model_name == "resnet":
            model_path = find_model_file("resnet_best.pth", "resnet_polygon.pth")

        model_path = os.path.normpath(model_path)

        if model_path and os.path.isfile(model_path):
            self.lineEdit.setText(model_path)

    def find_detections(self):
        if self.video_path != "":
            name = self.video_path[self.video_path.rfind('/') + 1 : self.video_path.rfind('.')]
            det_path = self.video_path[:-4] + "/tmp/" + name + ".txt"
            if os.path.exists(det_path):
                self.lineEdit_2.setText(det_path)
            real_coords = self.video_path[:-4] + "/tmp/" + name + "_real_coords.yml"
            if os.path.exists(real_coords) and os.path.exists(det_path):
                self.lineEdit_2.setText(real_coords)

    # Указание  пути до весов модели
    def browse_model(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit.setText(filename[0])

    # Указание  пути до детекций
    def browse_detections(self):
        if sys.platform.startswith('linux'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', '/home/')
        elif sys.platform.startswith('win32'):
            filename = QtWidgets.QFileDialog.getOpenFileName(self, 'Open file', 'C:')
        self.lineEdit_2.setText(filename[0])

    # Добавление строки в таблицу очереди
    def add_row_to_table(self):
        video = self.lineEdit_3.text()
        model = self.lineEdit.text()
        detections = self.lineEdit_2.text()
        task = ""
        progress = "0%"
        save_track = self.checkBox.isChecked()
        script_path = str(os.path.abspath(__file__))
        matrix_path = video[:-4] + "/tmp/" + video[video.rfind("/") + 1:-4] + "_matrix.yml"
        if (model != '' or detections != '') and (len(self.points_scene.points) == 4 or os.path.exists(matrix_path)):
            if detections == '':
                task = "D + MS"
            else:
                task = "MS"
            data_tuple = (video, model, detections, save_track, task, self.points_scene.points)
            self.data_selected.emit(data_tuple)
            self.close()
        else:
            if len(self.points_scene.points) != 4 and not os.path.exists(matrix_path):
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("You must match the coordinates of at least 4 points")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("You must specify the paths to the model and video for processing")
                error_message.setWindowTitle("Error")
                error_message.exec_()

class MainForm(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi(os.path.join(APP_DIR, 'antBehaviorAnalyzer.ui'), self)
        self.setFixedSize(self.width(), self.height())
        #Выравнивание таблицы по содержимому колонок
        self.resize_tables()
        #меню для выбора модели
        menubar = self.menuBar()
        file_menu = menubar.addMenu('Model')
        type_substrat_menu = menubar.addMenu('Type of background')
        self.checkbox_yolo = QtWidgets.QAction('Yolo', self, checkable=True)
        self.checkbox_yolo.setChecked(False)
        self.checkbox_resnet = QtWidgets.QAction('ResNet', self, checkable=True)
        self.checkbox_resnet.setChecked(True)
        Models_parameters.model_name = "resnet"
        file_menu.addAction(self.checkbox_yolo)
        file_menu.addAction(self.checkbox_resnet)
        self.checkbox_yolo.triggered.connect(lambda: self.set_model('yolo'))
        self.checkbox_resnet.triggered.connect(lambda: self.set_model('resnet'))
        self.checkbox_polygon = QtWidgets.QAction('Polygon', self, checkable=True)
        self.checkbox_natural = QtWidgets.QAction('Natural', self, checkable=True)
        self.checkbox_natural.setChecked(False)
        self.checkbox_polygon.setChecked(True)
        Models_parameters.type_of_background = "polygon"
        type_substrat_menu.addAction(self.checkbox_polygon)
        type_substrat_menu.addAction(self.checkbox_natural)
        self.checkbox_polygon.triggered.connect(lambda: self.set_background('polygon'))
        self.checkbox_natural.triggered.connect(lambda: self.set_background('natural'))
        # Обработчик кнопок вызова окна параметров
        self.button_add_1.clicked.connect(self.open_density_form)
        self.button_add_3.clicked.connect(self.open_speed_form)
        self.button_add_2.clicked.connect(self.open_traffic_form)
        #TODO: сделать логику для прерывания очереди и соответствующей обработки повсюду
        self.button_start_1.clicked.connect(self.proceed_dd_queue)
        self.button_start_3.clicked.connect(self.proceed_ms_queue)
        self.button_start_2.clicked.connect(self.proceed_i_queue)
        self.button_change_1.clicked.connect(lambda: self.change_queue(self.tableWidget, self.dd_queue_data, "D"))
        self.button_change_2.clicked.connect(lambda: self.change_queue(self.tableWidget_2, self.i_queue_data, "I"))
        self.button_change_3.clicked.connect(lambda: self.change_queue(self.tableWidget_3, self.ms_queue_data, "S"))
        self.dd_queue_data = []
        self.ms_queue_data = []
        self.i_queue_data = []
        self.interrupt_dd = True
        self.interrupt_ms = True
        self.interrupt_ti = True
        self.table_in_proceed = None
        self.model = None
        self.video_processing_thread = None
        self.tracking_thread = None
        # Оценка времени окончания текущей задачи
        self.estimate = TaskEstimate()
        self.last_finish_update = 0.0

    def resize_tables(self):
        header = self.tableWidget.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.tableWidget.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)

        header_2 = self.tableWidget_2.horizontalHeader()
        header_2.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header_2.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.tableWidget_2.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)

        header_3 = self.tableWidget_3.horizontalHeader()
        header_3.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header_3.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        #self.tableWidget_3.setTextElideMode(Qt.ElideLeft)
        self.tableWidget_3.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)

    def set_model(self, model):
        if model == 'yolo':
            self.checkbox_yolo.setChecked(True)
            self.checkbox_resnet.setChecked(False)
            Models_parameters.model_name = "yolo"
        elif model == 'resnet':
            self.checkbox_yolo.setChecked(False)
            self.checkbox_resnet.setChecked(True)
            Models_parameters.model_name = "resnet"

    def set_background(self, type_of_background):
        if type_of_background == 'natural':
            # The natural substrate is supported only by YOLO, so the model is
            # switched together with the background: the Kalman filter parameters
            # depend on both values.
            self.set_model('yolo')
            self.checkbox_natural.setChecked(True)
            self.checkbox_polygon.setChecked(False)
            Models_parameters.type_of_background = 'natural'
        elif type_of_background == 'polygon':
            self.checkbox_natural.setChecked(False)
            self.checkbox_polygon.setChecked(True)
            Models_parameters.type_of_background = 'polygon'

    def open_density_form(self):
        density_form = DensityForm()
        density_form.data_selected.connect(self.add_row_to_table_dd)
        density_form.exec_()
    
    def open_speed_form(self):
        speed_form = SpeedForm()
        speed_form.data_selected.connect(self.add_row_to_table_ms)
        speed_form.exec_()
        
    def open_traffic_form(self):
        traffic_form = TrafficForm()
        traffic_form.data_selected.connect(self.add_row_to_table_ti)
        traffic_form.exec_()
        
    def conv_coord(self, old, old_min, new_min, old_max, new_max):
        old_range = old_max - old_min  
        new_range = new_max - new_min 
    
        converted = (float((old - old_min) * new_range) / old_range) + new_min
        return converted
        
    def change_queue(self, table, queue_data, task):
        if queue_data:
            video_list = []
            for i in range(table.rowCount()):
                if table.item(i, 6).text() == "Waiting":
                    video_list.append((table.item(i, 1).text(), table.item(i, 6).text(), int(table.item(i, 0).text())))

            if video_list:
                form = ReorderClass(video_list, task)
                form.final_queue.connect(self.reorder_table)
                self.reorder_form = form
                self.reorder_form.show()
            else:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("All tasks already proceeded")
                error_message.setWindowTitle("Error")
                error_message.exec_()
        else:
            error_message = QtWidgets.QMessageBox()
            error_message.setIcon(QtWidgets.QMessageBox.Critical)
            error_message.setText("The queue must contain at least 2 pending tasks to change the order of execution")
            error_message.setWindowTitle("Error")
            error_message.exec_()


    def proceed_dd_queue(self):
        if self.interrupt_dd:
            self.interrupt_dd = False
        else:
            confirmation = QtWidgets.QMessageBox.question(self, 'Confirmation', 'Do you want to interrupt the operation?', QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if confirmation == QtWidgets.QMessageBox.Yes:
                self.interrupt_dd = True
        if self.interrupt_dd == False:
            if self.table_in_proceed != None and self.table_in_proceed != self.tableWidget:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("Other queue prosseding now")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                self.table_in_proceed = self.tableWidget
                if self.table_in_proceed.rowCount() == 0:
                    error_message = QtWidgets.QMessageBox()
                    error_message.setIcon(QtWidgets.QMessageBox.Critical)
                    error_message.setText("The queue is empty")
                    error_message.setWindowTitle("Error")
                    error_message.exec_()
                else:
                    #self.drop_to_file()
                    self.task_queue_dd = Queue()

                    for i in range(self.table_in_proceed.rowCount()):
                        if self.table_in_proceed.item(i, 6).text() == "Waiting" or self.table_in_proceed.item(i, 6).text() == "Interrupted":
                            self.task_queue_dd.put((i, self.dd_queue_data[i], self.table_in_proceed.item(i, 2).text()))

                    self.next_task_dd()
    '''
    def proceed_dd_queue(self):
        if self.interrupt_dd:
            self.interrupt_dd = False
        else:
            confirmation = QtWidgets.QMessageBox.question(self, 'Confirmation', 'Do you want to interrupt the operation?', QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if confirmation == QtWidgets.QMessageBox.Yes:
                self.interrupt_dd = True

        if self.interrupt_dd == False:
            if self.table_in_proceed != None and self.table_in_proceed != self.tableWidget:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("Other queue prosseding now")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                self.table_in_proceed = self.tableWidget
                if self.table_in_proceed.rowCount() == 0:
                    error_message = QtWidgets.QMessageBox()
                    error_message.setIcon(QtWidgets.QMessageBox.Critical)
                    error_message.setText("The queue is empty")
                    error_message.setWindowTitle("Error")
                    error_message.exec_()
                else:
                    #self.drop_to_file()
                    self.task_queue_dd = Queue()

                    for i in range(self.table_in_proceed.rowCount()):
                        if self.table_in_proceed.item(i, 6).text() == "Waiting" or self.table_in_proceed.item(i, 6).text() == "Interrupted":
                            self.task_queue_dd.put((i, self.dd_queue_data[i], self.table_in_proceed.item(i, 2).text()))

                    self.next_task_dd()
    '''


    def proceed_ms_queue(self):
        '''
        if self.table_in_proceed != None and self.table_in_proceed != self.tableWidget_3:
            error_message = QtWidgets.QMessageBox()
            error_message.setText("Other queue prosseding now")
            error_message.setWindowTitle("Error")
            error_message.setIcon(QtWidgets.QMessageBox.Critical)
            error_message.exec_()
        else:
            self.table_in_proceed = self.tableWidget_3
            if self.table_in_proceed.rowCount() == 0:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("The queue is empty")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                #self.drop_to_file()
                self.task_queue_ms = Queue()

                for i in range(self.table_in_proceed.rowCount()):
                    if self.table_in_proceed.item(i, 6).text() == "Waiting" or self.table_in_proceed.item(i, 6).text() == "Interrupted":
                        self.task_queue_ms.put((i, self.ms_queue_data[i], self.table_in_proceed.item(i, 2).text()))

                self.next_task_ms()
        '''
        if self.interrupt_ms:
            self.interrupt_ms = False
        else:
            confirmation = QtWidgets.QMessageBox.question(self, 'Confirmation', 'Do you want to interrupt the operation?', QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if confirmation == QtWidgets.QMessageBox.Yes:
                self.interrupt_ms = True
        if self.interrupt_ms == False:
            if self.table_in_proceed != None and self.table_in_proceed != self.tableWidget_3:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("Other queue prosseding now")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                self.table_in_proceed = self.tableWidget_3
                if self.table_in_proceed.rowCount() == 0:
                    error_message = QtWidgets.QMessageBox()
                    error_message.setIcon(QtWidgets.QMessageBox.Critical)
                    error_message.setText("The queue is empty")
                    error_message.setWindowTitle("Error")
                    error_message.exec_()
                else:
                    #self.drop_to_file()
                    self.task_queue_ms = Queue()

                    for i in range(self.table_in_proceed.rowCount()):
                        if self.table_in_proceed.item(i, 6).text() == "Waiting" or self.table_in_proceed.item(i, 6).text() == "Interrupted":
                            self.task_queue_ms.put((i, self.ms_queue_data[i], self.table_in_proceed.item(i, 2).text()))

                    self.next_task_ms()

    #TODO: обработка очереди интенсивности движения
    def proceed_i_queue(self):
        if self.interrupt_ti:
            self.interrupt_ti = False
        else:
            confirmation = QtWidgets.QMessageBox.question(self, 'Confirmation', 'Do you want to interrupt the operation?', QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if confirmation == QtWidgets.QMessageBox.Yes:
                self.interrupt_ti = True

        if self.interrupt_ti == False:
            if self.table_in_proceed != None and self.table_in_proceed != self.tableWidget_2:
                error_message = QtWidgets.QMessageBox()
                error_message.setIcon(QtWidgets.QMessageBox.Critical)
                error_message.setText("Other queue prosseding now")
                error_message.setWindowTitle("Error")
                error_message.exec_()
            else:
                self.table_in_proceed = self.tableWidget_2
                if self.table_in_proceed.rowCount() == 0:
                    error_message = QtWidgets.QMessageBox()
                    error_message.setIcon(QtWidgets.QMessageBox.Critical)
                    error_message.setText("The queue is empty")
                    error_message.setWindowTitle("Error")
                    error_message.exec_()
                else:
                    self.task_queue_ti = Queue()
                    for i in range(self.table_in_proceed.rowCount()):
                        if self.table_in_proceed.item(i, 6).text() == "Waiting" or self.table_in_proceed.item(i, 6).text() == "Interrupted":
                            self.task_queue_ti.put((i, self.i_queue_data[i], self.table_in_proceed.item(i, 2).text()))
                    self.next_task_ti()


    def next_task_dd(self):
        if not self.task_queue_dd.empty() and not self.interrupt_dd:
            i, data, task = self.task_queue_dd.get()
            start = datetime.datetime.now()
            cap = cv2.VideoCapture(data[0])
            self.frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.row = i
            # Если файла с детекциями нет, то сначала выполняется детектирование
            if data[1][-3:] == "pth":
                model = get_model(2, data[1])
                Models_parameters.model_name = "resnet"
                Models_parameters.min_ant_score = 0.9
            elif data[1][-2:] == "pt":
                model = YOLO(data[1])
                Models_parameters.model_name = "yolo"
                Models_parameters.min_ant_score = 0.75
            # Время окончания считается по реальной скорости обработки
            apply_detection_parameters(Models_parameters.model_name)
            self.estimate.reset(self.frames, task.startswith("D + "), Models_parameters.model_name)
            self.last_finish_update = 0.0
            self.change_tablet_item(i, 4, start.strftime('%b %d %H:%M'))
            self.change_tablet_item(i, 5, self.estimate.finish_time().strftime('%b %d %H:%M'))
            self.change_tablet_item(i, 6, "In progress", "yellow")
            if task == "D + DD":
                #вызов детектирования
                print(f"parameters\nmodel:{data[1]}\ndevice:{Models_parameters.device}\ntest_data_path:{data[0]}\n")
                self.video_processing_thread = VideoProcessingThread(Models_parameters.model_name, model, Models_parameters.device, data[0], Models_parameters.conf_threshold, Models_parameters.iou_threshold, Models_parameters.overlay_w, Models_parameters.overlay_h, Models_parameters.splits_vertical, Models_parameters.splits_horizontal, Models_parameters.nms_threshold, Models_parameters.save_vis)
                self.tracking_thread = TrackingAnalysisThread(Models_parameters.model_name, data, width, height, "D")
                self.tracking_thread.progress_signal.connect(self.update_progress_track)
                self.tracking_thread.tracking_progress_signal.connect(self.update_tracking_progress)
                self.tracking_thread.graphic_signal.connect(self.draw_in_main)
                self.video_processing_thread.finished_signal.connect(self._detection_finished)
                self.video_processing_thread.finished_signal.connect(self.tracking_thread.start)
                self.video_processing_thread.progress_signal.connect(self.update_progress)
                self.video_processing_thread.start()
                self.tracking_thread.finished_signal.connect(self.next_task_dd)
                if self.interrupt_dd:
                    if not self.video_processing_thread.is_stopped():
                        self.video_processing_thread.stop()
                    if not self.tracking_thread.is_stopped():
                        self.tracking_thread.stop()

            else:
                self.tracking_thread = TrackingAnalysisThread(Models_parameters.model_name, data, width, height, "D")
                self.tracking_thread.progress_signal.connect(self.update_progress_track)
                self.tracking_thread.tracking_progress_signal.connect(self.update_tracking_progress)
                self.tracking_thread.graphic_signal.connect(self.draw_in_main)
                self.tracking_thread.finished_signal.connect(self.next_task_dd)
                self.tracking_thread.start()
                if self.interrupt_dd:
                    self.tracking_thread.stop()
        else:
            self.table_in_proceed = None
            self.interrupt_dd = True

    def next_task_ms(self):
        if not self.task_queue_ms.empty() and not self.interrupt_ms:
            i, data, task = self.task_queue_ms.get()
            start = datetime.datetime.now()
            cap = cv2.VideoCapture(data[0])
            self.frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.row = i
            # Если файла с детекциями нет, то сначала выполняется детектирование
            if data[1][-3:] == "pth":
                model = get_model(2, data[1])
                Models_parameters.model_name = "resnet"
                Models_parameters.min_ant_score = 0.75
            elif data[1][-2:] == "pt":
                model = YOLO(data[1])
                Models_parameters.model_name = "yolo"
                Models_parameters.min_ant_score = 0.75
            # Время окончания считается по реальной скорости обработки
            apply_detection_parameters(Models_parameters.model_name)
            self.estimate.reset(self.frames, task.startswith("D + "), Models_parameters.model_name)
            self.last_finish_update = 0.0
            self.change_tablet_item(i, 4, start.strftime('%b %d %H:%M'))
            self.change_tablet_item(i, 5, self.estimate.finish_time().strftime('%b %d %H:%M'))
            self.change_tablet_item(i, 6, "In progress", "yellow")
            if task == "D + MS":
                #вызов детектирования
                print(f"parameters\nmodel:{data[1]}\ndevice:{Models_parameters.device}\ntest_data_path:{data[0]}\n")
                self.video_processing_thread = VideoProcessingThread(Models_parameters.model_name, model, Models_parameters.device, data[0], Models_parameters.conf_threshold, Models_parameters.iou_threshold, Models_parameters.overlay_w, Models_parameters.overlay_h, Models_parameters.splits_vertical, Models_parameters.splits_horizontal, Models_parameters.nms_threshold, Models_parameters.save_vis)
                self.tracking_thread = TrackingAnalysisThread(Models_parameters.model_name, data, width, height, "S")
                self.tracking_thread.progress_signal.connect(self.update_progress_track)
                self.tracking_thread.tracking_progress_signal.connect(self.update_tracking_progress)
                self.video_processing_thread.finished_signal.connect(self._detection_finished)
                self.video_processing_thread.finished_signal.connect(self.tracking_thread.start)
                self.video_processing_thread.progress_signal.connect(self.update_progress)
                self.video_processing_thread.start()
                self.tracking_thread.finished_signal.connect(self.next_task_ms)
                if self.interrupt_ms:
                    if not self.video_processing_thread.is_stopped():
                        self.video_processing_thread.stop()
                    if not self.tracking_thread.is_stopped():
                        self.tracking_thread.stop()

            else:
                self.tracking_thread = TrackingAnalysisThread(Models_parameters.model_name, data, width, height, "S")
                self.tracking_thread.progress_signal.connect(self.update_progress_track)
                self.tracking_thread.tracking_progress_signal.connect(self.update_tracking_progress)
                self.tracking_thread.finished_signal.connect(self.next_task_ms)
                self.tracking_thread.start()
                if self.interrupt_ms:
                    self.tracking_thread.stop()
        else:
            self.table_in_proceed = None
            self.interrupt_ms = True


    def next_task_ti(self):
        if not self.task_queue_ti.empty() and not self.interrupt_ti:
            i, data, task = self.task_queue_ti.get()
            start = datetime.datetime.now()
            cap = cv2.VideoCapture(data[0])
            self.frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.row = i
            # Если файла с детекциями нет, то сначала выполняется детектирование
            if data[1][-3:] == "pth":
                model = get_model(2, data[1])
                Models_parameters.model_name = "resnet"
                Models_parameters.min_ant_score = 0.9
            elif data[1][-2:] == "pt":
                model = YOLO(data[1])
                Models_parameters.model_name = "yolo"
                Models_parameters.min_ant_score = 0.75
            # Время окончания считается по реальной скорости обработки
            apply_detection_parameters(Models_parameters.model_name)
            self.estimate.reset(self.frames, task.startswith("D + "), Models_parameters.model_name)
            self.last_finish_update = 0.0
            self.change_tablet_item(i, 4, start.strftime('%b %d %H:%M'))
            self.change_tablet_item(i, 5, self.estimate.finish_time().strftime('%b %d %H:%M'))
            self.change_tablet_item(i, 6, "In progress", "yellow")
            # Если файла с детекциями нет, то сначала выполняется детектирование
            if task == "D + TI":
                #вызов детектирования
                print(f"parameters\nmodel:{data[1]}\ndevice:{Models_parameters.device}\ntest_data_path:{data[0]}\n")
                self.video_processing_thread = VideoProcessingThread(Models_parameters.model_name, model, Models_parameters.device, data[0], Models_parameters.conf_threshold, Models_parameters.iou_threshold, Models_parameters.overlay_w, Models_parameters.overlay_h, Models_parameters.splits_vertical, Models_parameters.splits_horizontal, Models_parameters.nms_threshold, Models_parameters.save_vis)
                self.tracking_thread = TrackingAnalysisThread(Models_parameters.model_name, data, width, height, "I")
                self.tracking_thread.progress_signal.connect(self.update_progress_track)
                self.tracking_thread.tracking_progress_signal.connect(self.update_tracking_progress)
                self.tracking_thread.intensity_signal.connect(self.draw_intensity)
                self.video_processing_thread.finished_signal.connect(self._detection_finished)
                self.video_processing_thread.finished_signal.connect(self.tracking_thread.start)
                self.video_processing_thread.progress_signal.connect(self.update_progress)
                self.video_processing_thread.start()
                self.tracking_thread.finished_signal.connect(self.next_task_ti)
                if self.interrupt_ti:
                    if not self.video_processing_thread.is_stopped():
                        self.video_processing_thread.stop()
                    if not self.tracking_thread.is_stopped():
                        self.tracking_thread.stop()

            else:
                self.tracking_thread = TrackingAnalysisThread(Models_parameters.model_name, data, width, height, "I")
                self.tracking_thread.progress_signal.connect(self.update_progress_track)
                self.tracking_thread.tracking_progress_signal.connect(self.update_tracking_progress)
                self.tracking_thread.intensity_signal.connect(self.draw_intensity)
                self.tracking_thread.finished_signal.connect(self.next_task_ti)
                self.tracking_thread.start()
                if self.interrupt_ti:
                    self.tracking_thread.stop()
        else:
            self.table_in_proceed = None
            self.interrupt_ti = True


    # Меняет значение и цвет в ячейке таблицы
    def change_tablet_item(self, row, column, text, color = None, alpha = 128, table = None):
        max_length = 50
        if self.table_in_proceed != None:
            table = self.table_in_proceed
        '''
        if column == 1:
            #max_length = table.columnWidth(column)
            if len(text) >= max_length:
                print(row, column, text, type(text))
                item = self.create_multiline_cell_item(row, column, text)
                item.setTextAlignment(Qt.AlignLeft)
            else:
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignVCenter)
        else:
            item = QtWidgets.QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignVCenter)
        '''
        item = QtWidgets.QTableWidgetItem(text)
        table.setItem(row, column, item)
        item.setTextAlignment(Qt.AlignVCenter)
        if color != None:
            item.setBackground(QtGui.QColor(color).lighter(alpha))

    '''
    def create_multiline_cell_item(row, col, text, max_length = 50, max_lines =  3):
        # Разбиваем текст на строки, если он слишком длинный
        print(row, col, text, type(text))
        lines = []
        current_line = ""
        for word in text.split():
            if len(current_line + word) <= max_length:
                current_line += word + " "
            else:
                lines.append(current_line.strip())
                current_line = word + " "
                if len(lines) >= max_lines - 1:
                    break
        if current_line:
            lines.append(current_line.strip())

        # Создаем объект QTableWidgetItem с многострочным текстом
        item = QTableWidgetItem("\n".join(lines))
        #item.setTextAlignment(Qt.AlignLeft)
        return item
    '''

    # Функция обновление процесса обработка (отображает в % только детектирование, затем - только задачу)
    #TODO: сделать progress bars в ячейках вместо процентов
    @pyqtSlot(int)
    def update_progress(self, progress):
        if self.video_processing_thread is not None and not self.video_processing_thread.is_stopped():
            self.estimate.update_detection(progress)
            persent = min(100, round(int(progress) * 100 / self.frames)) if self.frames else 0
            self.change_tablet_item(self.row, 3, str(persent) + "%")
            self.update_finish_time()
        else:
            self.change_tablet_item(self.row, 6, "Interrupted", "red")
            self.change_tablet_item(self.row, 3, "0%")

    @pyqtSlot()
    def _detection_finished(self):
        # The detector is done: no detection time is left, only the tracker part.
        self.estimate.det_done = self.estimate.total
        self.update_finish_time(force=True)

    def update_finish_time(self, force=False):
        """Refresh the "Advance finish time" cell, at most once per second."""
        now = time.monotonic()
        if not force and now - self.last_finish_update < 1.0:
            return
        self.last_finish_update = now
        self.change_tablet_item(self.row, 5, self.estimate.finish_time().strftime('%b %d %H:%M'))

    @pyqtSlot(int, int)
    def update_tracking_progress(self, done, total):
        # Real tracking progress: keeps the finish time up to date.
        self.estimate.update_tracking(done, total)
        self.update_finish_time()


    @pyqtSlot(str)
    def update_progress_track(self, task):
        if self.tracking_thread is not None and self.tracking_thread.is_stopped():
            self.change_tablet_item(self.row, 6, "Interrupted", "red")
        elif task == "Tracking...":
            self.change_tablet_item(self.row, 3, "Tracking...")
        elif task == "Analysis...":
            self.change_tablet_item(self.row, 3, "Analysis...")
        elif task == "Finished":
            self.change_tablet_item(self.row, 6, "Finished", "green")
            self.change_tablet_item(self.row, 3, "100%")


    @pyqtSlot(tuple)
    def draw_in_main(self, tup):
        draw_graficks(count_all_minutas(tup[0], tup[1], tup[2], tup[3]), tup[4], tup[5], tup[6])

    @pyqtSlot(tuple)
    def draw_intensity(self, tup):
        draw_intensity_graficks(tup[0], tup[1], tup[2], tup[3])


    @pyqtSlot(tuple)
    def reorder_table(self, tup):
        video_names, task = tup
        if task == "D":
            table = self.tableWidget
        elif task == "I":
            table = self.tableWidget_2
        else:
            table = self.tableWidget_3
        if not table or not video_names:
            pass

        else:
            # Собираем данные из таблицы
            table_data = []
            for row in range(table.rowCount()):
                row_data = []
                for col in range(table.columnCount()):
                    item = table.item(row, col)
                    if item:
                        row_data.append(item.text())
                    else:
                        row_data.append('')
                table_data.append(row_data)

            # Сортируем данные по индексам названий видео
            sorted_table_data = [row for name in video_names for row in table_data if row[1] == name]
            for row, data in enumerate(sorted_table_data):
                for col, value in enumerate(data):
                    if col == 0:
                        item = QTableWidgetItem(str(row + 1))
                    else:
                        item = QTableWidgetItem(value)
                    table.setItem(row, col, item)


    #Функция создает копию параметров очереди
    def drop_to_file(self):
        data = []
        for item in self.queue_data:
            d = {}
            d['video_path'] = item[0]
            d['model_path'] = item[1]
            d['detection_path'] = item[2]
            d['save_detection'] = item[3]
            d['tasks'] = item[4]
            d['coordinates'] = [[point.x(), point.y()] for point in item[5]]
            data.append(d)
        
        save_path = item[0][:item[0].rfind("/") + 1]
        filename = "DD_queue1.yaml"
        i = 2
        while os.path.exists(save_path + filename):
            filename = f"DD_queue({i}).yaml"
            i += 1
        with open(save_path + filename, 'w') as yaml_file:
            yaml.dump(data, yaml_file)
            

    # Функция, передающая параметры задачи в таблицу
    @pyqtSlot(tuple)
    def add_row_to_table_dd(self, data_tuple):
        self.dd_queue_data.append(data_tuple)
        row_position = self.tableWidget.rowCount()
        self.tableWidget.insertRow(row_position)
        start_time = ""
        finished_time = ""
        status = ""
        start_time = "Unknown"
        finished_time = "Unknown"
        status = "Waiting"
        row_data = (row_position + 1, data_tuple[0], data_tuple[4], "0%", start_time, finished_time, status,)
        for col, data in enumerate(row_data):
            item = QtWidgets.QTableWidgetItem(str(data))
            self.tableWidget.setItem(row_position, col, item)
            item.setTextAlignment(Qt.AlignCenter)

    @pyqtSlot(tuple)
    def add_row_to_table_ms(self, data_tuple):
        self.ms_queue_data.append(data_tuple)
        row_position = int(self.tableWidget_3.rowCount())
        self.tableWidget_3.insertRow(row_position)
        start_time = ""
        finished_time = ""
        status = ""
        start_time = "Unknown"
        finished_time = "Unknown"
        status = "Waiting"
        row_data = (row_position + 1, data_tuple[0], data_tuple[4], "0%", start_time, finished_time, status,)
        for col, data in enumerate(row_data):
            if col == 1 and len(data) >= 50:
                video_name = os.path.basename(data)
                last_folder = os.path.basename(os.path.dirname(data))
                data = ".../" + last_folder + "/" + video_name
            item = QtWidgets.QTableWidgetItem(str(data))
            self.tableWidget_3.setItem(row_position, col, item)
            item.setTextAlignment(Qt.AlignCenter)
                
    @pyqtSlot(tuple)
    def add_row_to_table_ti(self, data_tuple):
        self.i_queue_data.append(data_tuple)
        row_position = self.tableWidget_2.rowCount()
        self.tableWidget_2.insertRow(row_position)
        start_time = ""
        finished_time = ""
        status = ""
        start_time = "Unknown"
        finished_time = "Unknown"
        status = "Waiting"
        row_data = (row_position + 1, data_tuple[0], data_tuple[4], "0%", start_time, finished_time, status,)
        for col, data in enumerate(row_data):
            item = QtWidgets.QTableWidgetItem(str(data))
            self.tableWidget_2.setItem(row_position, col, item)
            item.setTextAlignment(Qt.AlignCenter)

if __name__ == '__main__':
    dirname = os.path.dirname(PyQt5.__file__)
    plugin_path = os.path.join(dirname, 'Qt5','plugins', 'platforms')
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = plugin_path

    app = QtWidgets.QApplication(sys.argv)
    main_form = MainForm()
    main_form.show()
    sys.exit(app.exec_())
