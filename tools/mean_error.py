import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse
import numpy as np
import cv2
from analysis.from_pixels_to_real_coords import read_matrix

def substract_angles(target, source):
    return np.arctan2(np.sin(target-source), np.cos(target-source))


def conv(old, old_min, new_min, old_max, new_max):
    old_range = old_max - old_min
    new_range = new_max - new_min

    converted = (((old - old_min) * new_range) / old_range) + new_min
    if converted < 0:
        print(f'{converted} = ((({old} - {old_min}) * {new_range}) / {old_range}) + {new_min}')
    return int(converted)


# Функции для чтения аннотаций и предсказаний, поиска лучшего предсказания и расчета ошибки
def read_annotations(file_path, height, width):
    annotations = []
    with open(file_path, 'r') as file:
        for line in file:
            data = line.strip().split()
            annotation = {
                'class': int(data[0]),
                'bbox_center_x': conv(float(data[1]), 0, 0, 1, width),
                'bbox_center_y': conv(float(data[2]), 0, 0, 1, height),
                'bbox_width': conv(float(data[3]), 0, 0, 1, width),
                'bbox_height': conv(float(data[4]), 0, 0, 1, height),
                'keypoint_abdomen_x': conv(float(data[5]), 0, 0, 1, width),
                'keypoint_abdomen_y': conv(float(data[6]), 0, 0, 1, height),
                'keypoint_head_x': conv(float(data[8]), 0, 0, 1, width),
                'keypoint_head_y': conv(float(data[9]), 0, 0, 1, height)
            }
            annotations.append(annotation)
    return annotations


def read_predictions(file_path):
    predictions = []
    with open(file_path, 'r') as file:
        for line in file:
            data = line.strip().split()
            if len(data) > 1:
                prediction = {
                    'class': int(data[0]),
                    'bbox_bottom_left_x': float(data[1]),
                    'bbox_bottom_left_y': float(data[2]),
                    'bbox_top_right_x': float(data[3]),
                    'bbox_top_right_y': float(data[4]),
                    'confidence': float(data[5]),
                    'keypoint_abdomen_x': float(data[6]),
                    'keypoint_abdomen_y': float(data[7]),
                    'keypoint_head_x': float(data[8]),
                    'keypoint_head_y': float(data[9])
                }
                predictions.append(prediction)
    return predictions


def find_best_prediction(annotation, predictions):
    best_prediction = None
    best_iou = 0

    for prediction in predictions:
        iou = calculate_iou(annotation, prediction)
        if iou > best_iou:
            best_iou = iou
            best_prediction = prediction
    if best_iou > 0:
        return best_prediction
    else:
        return None


def calculate_iou(annotation, prediction):
    # Извлечение координат прямоугольников
    bbox_annotation = get_bbox_annot(annotation)
    bbox_prediction = get_bbox_pred(prediction)

    # Вычисление координат пересечения
    x_left = max(bbox_annotation[0], bbox_prediction[0])
    y_bottom = max(bbox_annotation[1], bbox_prediction[1])
    x_right = min(bbox_annotation[2], bbox_prediction[2])
    y_top = min(bbox_annotation[3], bbox_prediction[3])

    # Вычисление площадей прямоугольников и пересечения
    intersection_area = max(0, x_right - x_left) * max(0, y_top - y_bottom)
    area_annotation = (bbox_annotation[2] - bbox_annotation[0]) * (bbox_annotation[3] - bbox_annotation[1])
    area_prediction = (bbox_prediction[2] - bbox_prediction[0]) * (bbox_prediction[3] - bbox_prediction[1])
    union_area = area_annotation + area_prediction - intersection_area

    iou = intersection_area / union_area if union_area > 0 else 0

    return iou


def get_bbox_annot(data):
    x1 = data['bbox_center_x'] - data['bbox_width'] / 2
    y1 = data['bbox_center_y'] - data['bbox_height'] / 2
    x2 = data['bbox_center_x'] + data['bbox_width'] / 2
    y2 = data['bbox_center_y'] + data['bbox_height'] / 2

    return x1, y1, x2, y2

def get_bbox_pred(data):
    x1 = data['bbox_bottom_left_x']
    y1 = data['bbox_bottom_left_y']
    x2 = data['bbox_top_right_x']
    y2 = data['bbox_top_right_y']

    return x1, y1, x2, y2


def calculate_error(annotation, prediction):
    # Расчет ошибки по координатам центра рамки
    error_bbox_center_x = abs(annotation['bbox_center_x'] - (prediction['bbox_bottom_left_x'] + prediction['bbox_top_right_x']) / 2)
    error_bbox_center_y = abs(annotation['bbox_center_y'] - (prediction['bbox_bottom_left_y'] + prediction['bbox_top_right_y']) / 2)

    # Расчет ошибки по углу между осью ox и вектором, проходящим через ключевые точки
    alpha_orig = np.arctan2(annotation['keypoint_head_y'] - annotation['keypoint_abdomen_y'], annotation['keypoint_head_x'] - annotation['keypoint_abdomen_x'])
    alpha_pr = np.arctan2(prediction['keypoint_head_y'] - prediction['keypoint_abdomen_y'], prediction['keypoint_head_x'] - prediction['keypoint_abdomen_x'])
    error_angle = abs(substract_angles(alpha_orig, alpha_pr))

    return error_bbox_center_x, error_bbox_center_y, error_angle


def count(test_images_path, test_labels_path, prediction_path):
    x_errors, y_errors, angle_arrors = [], [], []
    for f in os.scandir(test_images_path):
        if f.is_file() and (f.path.split('.')[-1].lower() == 'png' or f.path.split('.')[-1].lower() == 'jpg'):
            number = f.path[f.path.rfind('/'):-4]
            print(number)
            height, width, _ = cv2.imread(f.path).shape
            annotations = read_annotations(test_labels_path + number + ".txt", height, width)
            predictions = read_predictions(prediction_path + number + "_pred.txt")
            for annotation in annotations:
                best_prediction = find_best_prediction(annotation, predictions)
                if best_prediction != None:
                    x_error, y_error, angle_arror = calculate_error(annotation, best_prediction)
                    if x_error < 10 and y_error < 10:
                        print(f"x_error, y_error, angle_arror: {x_error}, {y_error}, {angle_arror}")
                        #print(f"{number}: x: {x_error} y: {y_error}, angle: {angle_arror}")
                        x_errors.append(x_error)
                        y_errors.append(y_error)
                        angle_arrors.append(angle_arror)

    mean_x = sum([i ** 2 for i in x_errors]) / len(x_errors)
    mean_y = sum([i ** 2 for i in y_errors]) / len(y_errors)
    mean_angle = sum([i ** 2 for i in angle_arrors]) / len(angle_arrors)

    #mean_x = np.mean(x_errors)
    #mean_y = np.mean(y_errors)
    #mean_angle = np.mean(angle_arrors)

    return mean_x, mean_y, mean_angle


def real_errors(matrix_path, mean_x, mean_y):
    matrix = read_matrix(matrix_path)
    matrix = np.array(matrix, dtype=np.float32)
    points = np.array([[[mean_x, mean_y]]], dtype=np.float32)  # Оберните точку в массив

    transformed_points = cv2.perspectiveTransform(points, matrix)

    x_error = round(transformed_points[0][0][0], 5)  # Извлеките x-координату из преобразованной точки
    y_error = round(transformed_points[0][0][1], 5)  # Извлеките y-координату из преобразованной точки

    print("*****************************************")
    print(f"x error: {x_error}\ny error: {y_error}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', nargs='?', default='', help="Specify the path to the root folder", type=str)
    args = parser.parse_args()

    test_images_path = args.root_path + "images/val"
    test_labels_path = args.root_path + "labels/val"
    prediction_path = test_images_path + "/predictions/labels/"

    mean_x, mean_y, mean_angle = count(test_images_path, test_labels_path, prediction_path)
    print(f"x error: {round(mean_x, 2)}\ny error: {round(mean_y, 2)}\nangle error: {round(mean_angle, 2)}")
    real_errors("/home/ubuntu/yolo/speed_test/videos/mean_speed_1/tmp/mean_speed_1_matrix.yml", mean_x, mean_y)
