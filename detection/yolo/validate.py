import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


import argparse
from ultralytics import YOLO
import yaml
import torch
from detection.yolo.detect import batch_of_image_analysis
import numpy as np
import cv2


def intersection_over_union(boxA, boxB):
    #Считает IoU для двух боксов
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    
    iou = interArea / float(boxAArea + boxBArea - interArea)
    iou = round(iou, 2)
    return iou 


def read_hyp_parameters(path):
    with open(path, 'r') as file:
        data = yaml.safe_load(file)
    return data


def substract_angles(target, source):
    return np.arctan2(np.sin(target-source), np.cos(target-source))


def val(model, device, conf, iou, split):
    metrics = model.val(data=data_yaml, batch=5, conf=conf, iou=iou, device=device, split=split)
    print(f'map50-95: {metrics.box.map}')# Mean AP at IoU thresholds from 0.5 to 0.95 for all classes.
    print(f'map50: {metrics.box.map50}')# Mean AP at IoU threshold of 0.5 for all classes.
    print(f'map75: {metrics.box.map75}')# Mean AP at IoU threshold of 0.75 for all classes. 
    

def get_orig_annot(annot_path, h, w):
    transformed_kp = []
    transformed_bb = []
    with open(annot_path, 'r') as f:
        for line in f:
            s = line[:-1].split(' ')
            pred_bb = [float(s[1]), float(s[2]), float(s[3]), float(s[4])]
            x_center = int((((pred_bb[0] - 0) * w) / 1) + 0)
            y_center = int((((pred_bb[1] - 0) * h) / 1) + 0)
            width = int((((pred_bb[2] - 0) * w) / 1) + 0)
            height = int((((pred_bb[3] - 0) * h) / 1) + 0)
            xmin = x_center - width//2
            ymin = y_center - height//2
            xmax = x_center + width//2
            ymax = y_center + height//2
            transformed_bb.append([xmin, ymin, xmax, ymax])
            
            pred_kps = [float(s[5]), float(s[6]), float(s[8]), float(s[9])]
            x_h = int((((pred_kps[0] - 0) * w) / 1) + 0)
            y_h = int((((pred_kps[1] - 0) * h) / 1) + 0)
            x_a = int((((pred_kps[2] - 0) * w) / 1) + 0)
            y_a = int((((pred_kps[3] - 0) * h) / 1) + 0)
            transformed_kp.append([x_h, y_h, x_a, y_a])
            
    return transformed_bb, transformed_kp


def get_predictions(path):
    transformed_kp = []
    transformed_bb = []
    with open(path, 'r') as f:
        for line in f:
            s = line[:-1].split(' ')
            if len(s) != 1:
                pred_bb = [float(s[1]), float(s[2]), float(s[3]), float(s[4])]
                transformed_bb.append(pred_bb)
                pred_kps = [[float(s[6]), float(s[7])], [float(s[8]), float(s[9])]]
                transformed_kp.append(pred_kps)
    return transformed_bb, transformed_kp
    
    
def get_right_from_predict(orig_bb, pred_bb, orig_kp, pred_kp, treshold):
    # Подбирает для каждого оригинального объекта, предсказанный, с большей уверенностью
    iou_matrix = [[0 for i in range(len(orig_bb))] for j in range(len(pred_bb))]
    #Заполнение матрицы IOU
    for i in range(len(iou_matrix)):
            for j in range(len(iou_matrix[0])):
                iou_matrix[i][j] = intersection_over_union(pred_bb[i], orig_bb[j])

    new_pred_bb = [[0, 0, 0, 0]] * len(orig_bb)
    new_pred_kp = [[[0, 0], [0, 0]]] * len(orig_kp)
    
    if not iou_matrix:
        return new_pred_bb, new_pred_kp
    
    while max(map(max, iou_matrix)) >= treshold:
        for i in range(len(pred_bb)):
            for j in range(len(orig_bb)):
                if iou_matrix[i][j] == max(map(max, iou_matrix)) and iou_matrix[i][j] >= treshold:
                    new_pred_bb[j] = pred_bb[i]
                    new_pred_kp[j] = pred_kp[i]
                    
                    iou_matrix[i] = [-1] * len(orig_bb)
                    for row in iou_matrix:
                        row[j] = -1
    return new_pred_bb, new_pred_kp


def loss(orig_bb, pred_bb, orig_kp, pred_kp):
    point_error_x = []
    point_error_y = []
    alpha_error = []
    for i in range(len(orig_bb)):
        if pred_bb[i] != [0, 0, 0, 0]:
            center_point_pr = [(pred_bb[i][0] + pred_bb[i][2]) / 2, (pred_bb[i][1] + pred_bb[i][3]) / 2]
            center_point_or = [(orig_bb[i][0] + orig_bb[i][2]) / 2, (orig_bb[i][1] + orig_bb[i][3]) / 2]
            point_error_x.append(center_point_or[0] - center_point_pr[0])
            point_error_y.append(center_point_or[1] - center_point_pr[1])
            alpha_orig = np.arctan2(orig_kp[i][2] - orig_kp[i][0], orig_kp[i][3] - orig_kp[i][1])
            alpha_pr = np.arctan2(pred_kp[i][1][0] - pred_kp[i][0][0], pred_kp[i][1][1] - pred_kp[i][0][1])
            alpha_error.append(substract_angles(alpha_orig, alpha_pr))
    return point_error_x, point_error_y, alpha_error


def count_error(model, data_yaml, split, conf, iou, treshold=0.5):
    data = read_hyp_parameters(data_yaml)
    annot_images = data['path'] + 'images/' + split
    annot_labels = data['path'] + 'labels/' + split
    predict_path = data['path'] + 'images/' + split + '/predictions'
    total_x_error = []
    total_y_error = []
    total_angle_error = []
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    batch_of_image_analysis(model, device, annot_images, conf, iou, True)
    for f in os.scandir(annot_labels):
        if f.is_file() and f.path.split('.')[-1].lower() == 'txt':
            real_path = f.path
            num = real_path[real_path.rfind("/")+1:-4]
            h, w, _ = cv2.imread(annot_images + "/" + num + ".png").shape
            pred_path = predict_path + f.path[f.path.rfind('/'):-4] + '_pred.txt'
            orig_bb, orig_kp = get_orig_annot(real_path, h, w)
            pred_bb, pred_kp = get_predictions(pred_path)
            new_pred_bb, new_pred_kp = get_right_from_predict(orig_bb, pred_bb, orig_kp, pred_kp, treshold)
            x_error, y_error, angle_error = loss(orig_bb, new_pred_bb, orig_kp, new_pred_kp)
            total_x_error.extend(x_error)
            total_y_error.extend(y_error)
            total_angle_error.extend(angle_error)
            
    x_error = sum([i ** 2 for i in total_x_error]) / len(total_x_error)
    y_error = sum([i ** 2 for i in total_y_error]) / len(total_y_error)
    angle_error = sum([i ** 2 for i in total_angle_error]) / len(total_angle_error)
    return x_error, y_error, angle_error
    
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_yaml', nargs='?', default='', help="Path to data yaml with pathes and parameters", type=str)
    parser.add_argument('--model_path', nargs='?', default='', help="Specify weights path", type=str)
    parser.add_argument('--conf', nargs='?', default=0.5, help="Specify object confidence threshold for detection", type=float)
    parser.add_argument('--iou', nargs='?', default=0.6, help="Specify intersection over union (IoU) threshold for NMS", type=float)
    parser.add_argument('--split', nargs='?', default='val', help="Specify dataset split to use for validation, i.e. 'val', 'test' or 'train'", type=str)
    args = parser.parse_args()
    data_yaml = args.data_yaml
    model_path = args.model_path
    conf = args.conf
    iou = args.iou
    split = args.split
    if (not data_yaml) or (not data_yaml):
        print('ERROR: Задайте пути модели и тестовой дирректории!')
    else:
        model = YOLO(model_path)
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        print('**********************************ВАЛИДАЦИЯ**********************************')
        val(model, device, conf, iou, split)
        x, y, a = count_error(model, data_yaml, split, conf, iou)
        print(f'x error: {x}')
        print(f'y error: {y}')
        print(f'angle error: {a}')
        print('*******************************КОНЕЦ ВАЛИДАЦИИ*******************************')
