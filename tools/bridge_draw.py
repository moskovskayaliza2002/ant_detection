import sys
import cv2
import numpy as np
import PyQt5
import os
from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QFileDialog, QLabel, QVBoxLayout, QHBoxLayout, QMessageBox
from PyQt5.QtGui import QPixmap, QImage, QPainter, QColor, QPen
from PyQt5.QtCore import Qt, QPoint, QRect, QLineF

class PolygonDrawer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bridges Drawer")
        self.setGeometry(100, 100, 800, 600)

        # основной вертикальный макет
        self.layout = QVBoxLayout(self)

        # текстовое поле для сообщений
        self.message_label = QLabel(self)
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.message_label.setWordWrap(True)
        self.layout.addWidget(self.message_label)

        # для отображения изображения
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMouseTracking(True)  # Важно для отслеживания мыши

        # кнопки
        self.load_button = QPushButton("Load Video", self)
        self.load_button.clicked.connect(self.load_video)

        self.confirm_button = QPushButton("Confirm Area", self)
        self.confirm_button.clicked.connect(self.confirm_area)

        self.draw_lines_button = QPushButton("Draw Lines", self)
        self.draw_lines_button.clicked.connect(self.draw_lines)

        self.finish_button = QPushButton("Finish", self)
        self.finish_button.clicked.connect(self.finish_drawing)

        # макет для кнопок
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.load_button)
        button_layout.addWidget(self.confirm_button)
        button_layout.addWidget(self.draw_lines_button)
        button_layout.addWidget(self.finish_button)

        # добавляем в основной макет
        self.layout.addLayout(button_layout)
        self.layout.addWidget(self.image_label)
        self.layout.addStretch()  # Добавляем растяжку

        # макет для растягивания вместе с окном
        self.setLayout(self.layout)

        self.polygons = []  # Список ПОДТВЕРЖДЕННЫХ полигонов (каждый полигон - список точек)
        self.current_polygon = []  # Точки ТЕКУЩЕГО полигона
        self.current_frame = None
        self.image = None
        self.video_path = None

        self.segment_start_point = None  # Первая точка для рисования отрезка
        self.selected_polygon_index = None  # Индекс выбранного полигона
        self.parallel_edge_index = None  # Индекс стороны полигона, которой отрезок должен быть параллелен
        self.segments = {}  # Словарь для хранения отрезков для каждого полигона {polygon_index: [segment1, segment2]}

        # Флаг, указывающий, нужно ли рисовать отрезки
        self.draw_segments_flag = False

        # Список для хранения точек отрезков, которые можно удалять/перемещать
        self.segment_points = []

        # Флаг, что два отрезка уже нарисованы в полигоне
        self.polygon_segments_complete = {}

        self.display_message("Загрузите видео для обработки")

    def display_message(self, message):
        """Отображает сообщение в текстовом поле."""
        self.message_label.setText(message)

    def load_video(self):
        """Загружает первый кадр видео"""
        video_path, _ = QFileDialog.getOpenFileName(self, "Open Video File", "", "Video Files (*.mp4 *.avi)")
        self.video_path = video_path
        if video_path:
            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read()
            if ret:
                self.current_frame = frame
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = image.shape
                bytes_per_line = ch * w
                self.image = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                self.update_image()

                cap.release()

    def update_image(self):
        """Отображение кадра и текущей карты объектов"""
        if self.image:
            pixmap = QPixmap.fromImage(self.image)
            self.image_label.setPixmap(pixmap)


    def mousePressEvent(self, event):
        """Обработчик для отрисовки точек для отрезков"""
        if self.draw_segments_flag:
            # Координаты мыши в глобальной системе
            global_pos = event.globalPos()
            # Переводим их в координаты внутри image_label
            label_pos = self.image_label.mapFromGlobal(global_pos)
            x_label = label_pos.x()
            y_label = label_pos.y()

            # Учтём, что изображение может быть центрировано внутри QLabel
            img_w = self.image.width()
            img_h = self.image.height()
            lbl_w = self.image_label.width()
            lbl_h = self.image_label.height()

            # Смещение (если картинка не растягивается, а просто центрируется)
            dx = (lbl_w - img_w) // 2
            dy = (lbl_h - img_h) // 2

            # Переводим координаты клика к системе координат изображения
            x = x_label - dx
            y = y_label - dy

            # Если это ПРАВАЯ КНОПКА МЫШИ
            if event.button() == Qt.MouseButton.RightButton:
                # Сначала пытаемся удалить отрезок
                for i, polygon in enumerate(self.polygons):
                    if self.is_point_inside_polygon(x, y, polygon):
                        if i in self.segments:
                            # Если есть отрезки в этом полигоне
                            if self.segments[i]:
                                # Удаляем последний отрезок
                                self.segments[i].pop()
                                # Если после удаления не осталось отрезков, удаляем ключ из словаря
                                if not self.segments[i]:
                                    del self.segments[i]
                                # Сбрасываем флаг polygon_segments_complete для этого полигона
                                self.polygon_segments_complete[i] = False
                                self.redraw_all()
                                return

                # Если не удалось удалить отрезок, пытаемся удалить точку
                for point in self.segment_points:
                    px, py = point
                    if (x - px)**2 + (y - py)**2 <= 25:  # Проверяем, что клик был рядом с точкой
                        self.segment_points.remove(point)
                        self.segment_start_point = None
                        self.selected_polygon_index = None
                        self.redraw_all()
                        return

    def mouseDoubleClickEvent(self, event):
        """Обработчик для отрисовки точек полигона"""
        if self.current_frame is not None:
            # Координаты мыши в глобальной системе
            global_pos = event.globalPos()
            # Переводим их в координаты внутри image_label
            label_pos = self.image_label.mapFromGlobal(global_pos)
            x_label = label_pos.x()
            y_label = label_pos.y()

            # Учтём, что изображение может быть центрировано внутри QLabel
            img_w = self.image.width()
            img_h = self.image.height()
            lbl_w = self.image_label.width()
            lbl_h = self.image_label.height()

            # Смещение (если картинка не растягивается, а просто центрируется)
            dx = (lbl_w - img_w) // 2
            dy = (lbl_h - img_h) // 2

            # Переводим координаты клика к системе координат изображения
            x = x_label - dx
            y = y_label - dy

            # Проверяем, что координаты находятся в пределах изображения
            if 0 <= x < img_w and 0 <= y < img_h:

                #  Если ДВОЙНОЙ КЛИК ПРАВОЙ КНОПКОЙ и нет текущего полигона
                if event.button() == Qt.MouseButton.RightButton and not self.current_polygon and not self.draw_segments_flag:
                    # Удаляем последний подтвержденный полигон, если есть
                    if self.polygons:
                        self.polygons.pop()
                        self.display_message("Right double click: Last polygon removed")
                        self.redraw_all()
                        return

                # Если кнопка "Draw Lines" нажата
                if self.draw_segments_flag:
                    if event.button() == Qt.MouseButton.LeftButton:
                        # Находим, в каком полигоне находится точка
                        for i, polygon in enumerate(self.polygons):
                            if self.is_point_inside_polygon(x, y, polygon):
                                # Если для этого полигона уже нарисованы 2 отрезка, не даем рисовать еще
                                if self.polygon_segments_complete.get(i, False):
                                    self.display_message("В этом полигоне уже нарисованы два отрезка.")
                                    return

                                # Если это первый клик для определения отрезка
                                if self.segment_start_point is None:
                                    self.segment_start_point = (x, y)
                                    self.selected_polygon_index = i
                                    self.segment_points.append((x, y))  # Добавляем точку в список
                                    # Вот добавленное сообщение:
                                    self.display_message("Выберите сторону полигона, которой отрезок будет параллелен.")
                                    self.redraw_all()  # Перерисовываем, чтобы отобразить точку
                                    return
                                # Если это второй клик для определения параллельной стороны
                                else:
                                    # Проверяем, что вторая точка тоже в том же полигоне
                                    if i != self.selected_polygon_index:
                                        self.display_message("Вторая точка должна быть в том же полигоне.")
                                        return

                                    # Определяем, на какую сторону полигона был клик
                                    edge_index = self.find_closest_edge(x, y, polygon)
                                    if edge_index is not None:
                                        self.parallel_edge_index = edge_index
                                        self.create_parallel_segment()
                                        self.segment_start_point = None
                                        self.parallel_edge_index = None
                                        self.segment_points = []  # Очищаем список точек

                                        # Проверяем, сколько отрезков в полигоне, и если 2, ставим флаг
                                        polygon_index = self.selected_polygon_index
                                        if len(self.segments.get(polygon_index, [])) >= 2:
                                            self.polygon_segments_complete[polygon_index] = True

                                        self.redraw_all()

                                        # **Вот добавленное сообщение после отрисовки отрезка:**
                                        self.display_message("Поставьте точку для нового отрезка (двойной клик).")
                                        return
                        # Если точка не в полигоне
                        self.display_message("Кликните внутри полигона.")

                # Если кнопка "Draw Lines" не нажата, рисуем полигоны
                else:
                    if event.button() == Qt.MouseButton.LeftButton:
                        self.current_polygon.append((x, y))
                        self.display_message(f"Left click: Point added: {x}, {y}")
                        self.draw_point(x, y)  # Рисуем точку

                    elif event.button() == Qt.MouseButton.RightButton:
                        if self.current_polygon:
                            self.current_polygon.pop()
                            self.display_message("Right click: Last point removed")
                            self.redraw_current_polygon()  # Перерисовываем только текущий полигон

        self.update_image()

    def is_point_inside_polygon(self, x, y, polygon):
        """Определяет, находится ли точка внутри полигона."""
        cv2_polygon = np.array(polygon, np.int32)
        return cv2.pointPolygonTest(cv2_polygon, (x, y), False) >= 0

    def find_closest_edge(self, x, y, polygon):
        """Определяет индекс стороны полигона, ближайшей к точке"""
        min_distance = float('inf')
        closest_edge_index = None
        for i in range(len(polygon)):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % len(polygon)]  # Следующая точка, чтобы получить сторону
            distance = self.distance_to_segment(x, y, x1, y1, x2, y2)
            if distance < min_distance:
                min_distance = distance
                closest_edge_index = i
        return closest_edge_index

    def distance_to_segment(self, px, py, x1, y1, x2, y2):
        """Вычисляет расстояние от точки до отрезка, заданного точками"""
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            # Отрезок вырожден в точку
            return np.sqrt((px - x1)**2 + (py - y1)**2)

        t = ((px - x1) * dx + (py - y1) * dy) / (dx**2 + dy**2)

        if t < 0:
            closest_x = x1
            closest_y = y1
        elif t > 1:
            closest_x = x2
            closest_y = y2
        else:
            closest_x = x1 + t * dx
            closest_y = y1 + t * dy

        return np.sqrt((px - closest_x)**2 + (py - closest_y)**2)

    def create_parallel_segment(self):
        """Создает отрезок, параллельный выбранной стороне полигона и обрезает его."""
        polygon = self.polygons[self.selected_polygon_index]
        x1, y1 = polygon[self.parallel_edge_index]
        x2, y2 = polygon[(self.parallel_edge_index + 1) % len(polygon)]
        # Вычисляем угол наклона выбранной стороны
        angle = np.arctan2(y2 - y1, x2 - x1)

        # Вычисляем координаты двух "бесконечных" точек на линии, параллельной стороне и проходящей через начальную точку
        length = 10000  # Очень большое число
        x3 = self.segment_start_point[0] + length * np.cos(angle)
        y3 = self.segment_start_point[1] + length * np.sin(angle)

        x4 = self.segment_start_point[0] - length * np.cos(angle)
        y4 = self.segment_start_point[1] - length * np.sin(angle)

        # Находим все точки пересечения этой линии с ребрами полигона
        intersections = []
        for i in range(len(polygon)):
            x5, y5 = polygon[i]
            x6, y6 = polygon[(i + 1) % len(polygon)]
            intersection = self.line_intersection(x3, y3, x4, y4, x5, y5, x6, y6)
            if intersection and self.is_point_on_segment(intersection[0], intersection[1], x5, y5, x6, y6):
                intersections.append(intersection)

        # Если нет точек пересечения, возвращаем None
        if len(intersections) < 2:
            return None

        # Сортируем точки пересечения по расстоянию до начальной точки
        intersections.sort(key=lambda p: (p[0] - self.segment_start_point[0])**2 + (p[1] - self.segment_start_point[1])**2)

        # Берем две самые удаленные точки пересечения
        intersection1 = intersections[0]
        intersection2 = intersections[-1]

        # Сохраняем отрезок
        if self.selected_polygon_index not in self.segments:
            self.segments[self.selected_polygon_index] = []

        self.segments[self.selected_polygon_index].append(((int(intersection1[0]), int(intersection1[1])), (int(intersection2[0]), int(intersection2[1]))))  # Сохраняем отрезок
        return ((int(intersection1[0]), int(intersection1[1])), (int(intersection2[0]), int(intersection2[1])))

    def line_polygon_intersection(self, x1, y1, x2, y2, polygon):
        """Определяет точки пересечения линии с полигоном и возвращает ближайшую."""
        min_distance = float('inf')
        closest_intersection = None

        for i in range(len(polygon)):
            x3, y3 = polygon[i]
            x4, y4 = polygon[(i + 1) % len(polygon)]

            # Вычисляем точку пересечения текущей стороны полигона и отрезка
            intersection = self.line_intersection(x1, y1, x2, y2, x3, y3, x4, y4)

            # Проверяем, что точка пересечения существует и лежит на обеих линиях
            if intersection:
                px, py = intersection
                if self.is_point_on_segment(px, py, x1, y1, x2, y2) and self.is_point_on_segment(px, py, x3, y3, x4, y4):
                    # Вычисляем расстояние от начальной точки отрезка до точки пересечения
                    distance = np.sqrt((px - x1)**2 + (py - y1)**2)

                    # Если это ближайшая точка пересечения, запоминаем ее
                    if distance < min_distance:
                        min_distance = distance
                        closest_intersection = (px, py)

        if closest_intersection is not None:
            return closest_intersection
        else:
            return x1, y1

    def line_intersection(self, x1, y1, x2, y2, x3, y3, x4, y4):
        """Вычисляет точку пересечения двух линий, заданных координатами."""
        denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if denominator == 0:
            return None  # Линии параллельны

        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denominator
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denominator
        return px, py

    def is_point_on_segment(self, px, py, x1, y1, x2, y2):
        """Проверяет, лежит ли точка на отрезке, заданном точками"""
        # Проверяем, что точка лежит на линии, содержащей отрезок
        if abs((y2 - y1) * (px - x1) - (x2 - x1) * (py - y1)) > 1e-6:
            return False

        # Проверяем, что точка лежит между концами отрезка
        if px < min(x1, x2) or px > max(x1, x2) or py < min(y1, y2) or py > max(y1, y2):
            return False

        return True

    def draw_point(self, x, y):
        """Рисует точку"""
        painter = QPainter(self.image)
        painter.setPen(QColor(255, 0, 0))  # Красный цвет
        painter.setBrush(QColor(255, 0, 0))
        painter.drawEllipse(QPoint(x, y), 5, 5)
        painter.end()

    def redraw_current_polygon(self):
        """Перерисовывает только текущий полигон."""
        self.clear_image()  # Очищаем изображение
        self.draw_polygons()  # Перерисовываем все подтвержденные полигоны
        # Перерисовываем точки текущего полигона
        for x, y in self.current_polygon:
            self.draw_point(x, y)
        self.update_image()

    def redraw_all(self):
        """Перерисовывает все"""
        self.clear_image()  # Очищаем изображение
        self.draw_polygons()  # Рисуем все подтвержденные полигоны
        self.draw_current_polygon()  # Рисуем текущий полигон
        self.draw_segment_points()  # Рисуем точки отрезков
        if self.draw_segments_flag:
            self.draw_segments()  # Рисуем отрезки, только если установлен флаг
        self.update_image()

    def clear_image(self):
        """Очищает изображение, возвращая исходный кадр."""
        image = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = image.shape
        bytes_per_line = ch * w
        self.image = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

    def draw_polygons(self):
        """Рисует все подтвержденные полигоны на изображении."""
        temp_frame = self.current_frame.copy()  # Создаем копию кадра, чтобы рисовать на ней

        for i, polygon in enumerate(self.polygons):
            pts = np.array(polygon, np.int32).reshape((-1, 1, 2))
            cv2.polylines(temp_frame, [pts], isClosed=True, color=(255, 0, 0), thickness=3)

            # Если для этого полигона есть отрезки, рисуем их
            if i in self.segments:
                for segment in self.segments[i]:
                    if segment is not None:
                        (x1, y1), (x2, y2) = segment
                        cv2.line(temp_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Преобразуем кадр с полигонами в QImage
        image = cv2.cvtColor(temp_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = image.shape
        bytes_per_line = ch * w
        self.image = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

    def draw_current_polygon(self):
        """Рисует текущий полигон на изображении"""
        painter = QPainter(self.image)
        painter.setPen(QColor(255, 0, 0))
        painter.setBrush(QColor(255, 0, 0))
        for x, y in self.current_polygon:
            painter.drawEllipse(QPoint(x, y), 5, 5)
        painter.end()

    def draw_segments(self):
        """Рисует все отрезки на изображении."""
        painter = QPainter(self.image)
        pen = QPen(QColor(0, 255, 0), 2, Qt.SolidLine)  # Зеленый цвет
        painter.setPen(pen)

        for polygon_index, segments in self.segments.items():
            for segment in segments:
                if segment is not None:
                    (x1, y1), (x2, y2) = segment
                    painter.drawLine(QPoint(int(x1), int(y1)), QPoint(int(x2), int(y2)))  # Рисуем линию от точки до точки
        painter.end()

    def draw_segment_points(self):
        """Рисует точки отрезков."""
        painter = QPainter(self.image)
        painter.setPen(QColor(0, 0, 255))  # Синий цвет
        painter.setBrush(QColor(0, 0, 255))
        for x, y in self.segment_points:
            painter.drawEllipse(QPoint(int(x), int(y)), 5, 5)  # Рисуем круг
        painter.end()

    def confirm_area(self):
        """Задает из точек полигон"""
        if len(self.current_polygon) > 2:
            # Добавляем КОПИЮ текущего полигона в список подтвержденных
            self.polygons.append(self.current_polygon.copy())
            self.display_message(f"Polygon confirmed with points: {self.current_polygon}")
            # Очищаем текущий полигон
            self.current_polygon = []
            polygon_index = len(self.polygons) - 1
            self.segments[polygon_index] = []  # Initialize segments for the polygon
            self.polygon_segments_complete[polygon_index] = False  # reset flag for new polygon
            self.redraw_all()  # Перерисовываем все
        self.update_image()

    def draw_lines(self):
        """Обработчик нажатия на кнопку 'Draw Lines'."""
        self.display_message("Поставьте точку, через которую будет проходить отрезок (двойной клик левой кнопкой мыши)")
        self.draw_segments_flag = True
        self.confirm_button.setEnabled(False)  # Отключаем кнопку "Confirm Area"
        self.redraw_all()  # Перерисовываем все с учетом отрезков

    def save_coordinates(self):
        """Сохраняет координаты полигонов и отрезков в текстовый файл в подкаталоге tmp."""
        if self.video_path:
            # Получаем каталог, в котором лежит видео
            video_dir = os.path.dirname(self.video_path)
            # Получаем имя файла видео без расширения
            video_name = os.path.splitext(os.path.basename(self.video_path))[0]

            # Формируем путь к подкаталогу tmp
            tmp_dir = os.path.join(video_dir, video_name, "tmp")

            # Создаем подкаталог tmp, если он не существует
            if not os.path.exists(tmp_dir):
                try:
                    os.makedirs(tmp_dir)
                except OSError as e:
                    self.display_message(f"Error creating directory {tmp_dir}: {e}")
                    return  # Прерываем сохранение, если не удалось создать каталог

            # Формируем полный путь к файлу сохранения
            file_path = os.path.join(tmp_dir, "bridges.txt")

            try:
                with open(file_path, 'w') as f:
                    for i, polygon in enumerate(self.polygons):
                        f.write(f"Polygon {i}:\n")
                        for x, y in polygon:
                            f.write(f"{x}, {y}\n")

                        # Сохраняем информацию об отрезках для текущего полигона
                        if i in self.segments:
                            f.write(f"Segments for Polygon {i}:\n")
                            for segment in self.segments[i]:
                                if segment is not None:
                                    (x1, y1), (x2, y2) = segment
                                    f.write(f"{x1}, {y1}, {x2}, {y2}\n")  # Сохраняем координаты начала и конца отрезка
                        f.write("\n")  # Разделитель между полигонами

                self.display_message(f"Coordinates and segments saved to {file_path}")
            except Exception as e:
                self.display_message(f"Error saving coordinates: {e}")
        else:
            self.display_message("No video loaded. Please load a video first.")

    def finish_drawing(self):
        print("Drawing finished. Polygons saved:" + str(len(self.polygons)))
        self.save_coordinates()
        sys.exit()

if __name__ == "__main__":
    if (sys.platform.startswith("linux") or sys.platform.startswith("win")):
        dirname = os.path.dirname(PyQt5.__file__)
        plugin_path = os.path.join(dirname, 'Qt','plugins', 'platforms')
        os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = plugin_path

    app = QApplication(sys.argv)
    window = PolygonDrawer()
    window.showMaximized()
    sys.exit(app.exec())
