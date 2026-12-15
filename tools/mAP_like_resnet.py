import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from detection.yolo.intersection_yolo import crop_one_im
from detection.yolo.detect import get_out_kp_bb, iou_filter
import cv2
from ultralytics import YOLO
import numpy as np
import torch
import glob
import matplotlib
import tkinter
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import shutil
import argparse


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

def cleanup_iou_matrix(mat):
    #Выбирает наибольшие совпадения
    conf_cand = []
    for i in range(len(mat)):
        if len(np.where(mat[i]==max(mat[i]))[0].tolist()) != 1:
            ind = int(np.where(mat[i]==max(mat[i]))[0].tolist()[0])
            conf_cand.append(mat[i][ind])
        else:
            ind = int(np.where(mat[i]==max(mat[i]))[0])
            conf_cand.append(mat[i][ind])
    return conf_cand

def conv(old, old_min, new_min, old_max, new_max):
    old_range = old_max - old_min
    new_range = new_max - new_min

    converted = (((old - old_min) * new_range) / old_range) + new_min
    if converted < 0:
        print(f'{converted} = ((({old} - {old_min}) * {new_range}) / {old_range}) + {new_min}')
    return int(converted)

def read_annotations(file_path, height, width):
    annotations = []
    with open(file_path, 'r') as file:
        for line in file:
            data = line.strip().split()
            bbox_center_x = conv(float(data[1]), 0, 0, 1, width)
            bbox_center_y = conv(float(data[2]), 0, 0, 1, height)
            bbox_width = conv(float(data[3]), 0, 0, 1, width)
            bbox_height = conv(float(data[4]), 0, 0, 1, height)
            annotations.append([bbox_center_x - (bbox_width / 2), bbox_center_y - (bbox_height / 2), bbox_center_x + (bbox_width / 2), bbox_center_y + (bbox_height / 2)])
    return annotations

def is_object(gt, scores, pred, tresh_iou = 0.5):
    #Проверяет, является ли объектом (по пороговому значению iou)
    result = []
    iou_matrix = np.zeros((pred.shape[0], gt.shape[0]))
    for i in range(pred.shape[0]):
        for j in range(gt.shape[0]):
            iou_matrix[i][j] = intersection_over_union(pred[i], gt[j])

    conf_cand = cleanup_iou_matrix(iou_matrix)
    for i in conf_cand:
        if i >= tresh_iou:
            result.append(True)
        else:
            result.append(False)

    return result

def P_R_counter(scores, obj, num_obj):
    # Считает точность и отклик
    flat_scores = [item for sublist in scores for item in sublist]
    flat_obj = [item for sublist in obj for item in sublist]

    x = zip(flat_scores,flat_obj)
    xs = sorted(x, key=lambda tup: tup[0], reverse=True)
    new_sc = [x[0] for x in xs]
    new_obj= [x[1] for x in xs]

    all_prec = []
    all_recall = []
    TP = 0 # количество перекрытий больше порога
    FP = 0 # количество перекрытий меньше порога

    for i in new_obj:
        if i:
            TP += 1
        else:
            FP += 1
        try:
            precision = TP / (FP + TP)
            recall = TP / num_obj

        except ZeroDivisionError:

            precision = recall = 0

        all_prec.append(precision)
        all_recall.append(recall)

    return all_prec, all_recall

def count_mAP(model_path, conf_threshold, nms_threshold, iou_threshold, dir_path, overlay_w, overlay_h, splits_vertical, splits_horizontal):
    average_precision = 0
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = YOLO(model_path)
    counter = 1
    all_scores = []
    all_is_objects = []
    number_of_real_obj = 0
    image_path = dir_path + "images/val/"
    labels_path = dir_path + "labels/val/"
    dir_size = len(glob.glob(image_path + '/*'))
    for f in os.scandir(image_path):
        if f.is_file() and f.path.split('.')[-1].lower() == 'png':
            print(f'Изображение №{counter} из {dir_size}')
            counter += 1
            image = cv2.imread(f.path)
            h = image.shape[0]
            w = image.shape[1]
            annot_path = labels_path + f.path[f.path.rfind('/'):-4] + '.txt'
            pred_b, _, pred_sc = one_image_test(model, device, image, conf_threshold, iou_threshold, overlay_w, overlay_h, splits_vertical, splits_horizontal, nms_threshold)
            annot_bboxes = np.array(read_annotations(annot_path, h, w))
            number_of_real_obj += annot_bboxes.shape[0]
            is_obj = is_object(annot_bboxes, pred_sc, np.array(pred_b))
            all_is_objects.append(is_obj)
            all_scores.append(pred_sc)

    pr, rec = P_R_counter(all_scores, all_is_objects, number_of_real_obj)
    inter_pr = np.maximum.accumulate(pr[::-1])[::-1]
    ap = np.trapz(inter_pr, rec)
    return pr, rec, inter_pr, ap


def one_image_test(model, device, frame, conf, iou, delta_w, delta_h, splits_vertical, splits_horizontal, nms_threshold):

    new_images, c_w, c_h = crop_one_im(frame, splits_vertical, splits_horizontal, delta_w, delta_h)
    all_bboxes = [[0 for i in range(splits_vertical)] for j in range(splits_horizontal)]
    all_scores = [[0 for i in range(splits_vertical)] for j in range(splits_horizontal)]
    all_keypoints = [[0 for i in range(splits_vertical)] for j in range(splits_horizontal)]

    l1_r1_l2_r2 = [item for row in new_images for item in row]
    results = model.predict(l1_r1_l2_r2, conf=conf, iou=iou, device=device, verbose=False, stream=True, task='pose')
    h = frame.shape[0]
    w = frame.shape[1]
    for i, line in enumerate(new_images):
        for j, im in enumerate(line):
            if j == 0:
                left_x = 0
            elif j == len(new_images[0]) - 1:
                left_x = w - c_w - delta_w
            else:
                left_x = j * c_w - delta_w
            if i == 0:
                left_y = 0
            elif i == len(new_images) - 1:
                left_y = h - c_h - delta_h
            else:
                left_y = i * c_h - delta_h

            #kp, bb, sc = get_out_kp_bb(results[i * 2 + j], left_x, left_y)
            kp, bb, sc = get_out_kp_bb(next(results), left_x, left_y)
            all_bboxes[i][j] = bb
            all_keypoints[i][j] = kp
            all_scores[i][j] = sc

    pred_b, pred_kp, pred_sc = iou_filter(all_bboxes, all_keypoints, all_scores, nms_threshold)

    return pred_b, pred_kp, pred_sc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()


    parser.add_argument('--model_path', nargs='?', default='', help="path to weights", type=str)
    parser.add_argument('--dir_path', nargs='?', default='', help="path to data", type=str)
    parser.add_argument('--conf_thr', nargs='?', default=0.5, help="Confident threshold for boxes", type=float)
    parser.add_argument('--nms_thr', nargs='?', default=0.1, help="Non maximum suppression threshold for boxes", type=float)
    parser.add_argument('--iou_thr', nargs='?', default=0.5, help="IOU threshold for boxes", type=float)
    parser.add_argument('--overlay_w', nargs='?', default=60, help="Num of pixels that x-axis images intersect", type=int)
    parser.add_argument('--overlay_h', nargs='?', default=30, help="Num of pixels that y-axis images intersect", type=int)
    parser.add_argument('--splits_vertical', nargs='?', default=4, help="Num of pictures in w-axis", type=int)
    parser.add_argument('--splits_horizontal', nargs='?', default=3, help="Num of pictures in h-axis", type=int)
    args = parser.parse_args()

    pr, rec, inter_pr, mAP = count_mAP(args.model_path, args.conf_thr, args.nms_thr, args.iou_thr, args.dir_path, args.overlay_w, args.overlay_h, args.splits_vertical, args.splits_horizontal)
    print(f'AP: {mAP}')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.plot(rec, pr, label="P/R curve", color='blue')
    plt.plot(rec, inter_pr, label="Interpolated P/R curve", linestyle = '--', color='red')
    plt.grid(axis='x', color='0.95')
    plt.legend(loc="best")
    plt.show()
