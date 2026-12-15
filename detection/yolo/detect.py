import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


import cv2
from ultralytics import YOLO
from tools.cli import str2bool
import numpy as np
import argparse
import time
import torch
import glob
from detection.yolo.intersection_yolo import crop_one_im
import matplotlib.pyplot as plt
import shutil

def get_out_kp_bb(out, left_x, left_y):
    # Функция для маштабирования предказанных координат на новый диапазон
    keypoints, bboxes, my_scores = [], [], []
    bb = out.boxes.cpu().numpy()
    kps = out.keypoints.cpu().numpy()
    for i in range(len(bb)): 
        if len(bb[i]) > 0:
            b = bb[i].xyxy[0].astype(int)
            k = kps[i].xy[0].astype(int)
            tranf_b = [b[0] + left_x, b[1] + left_y, b[2] + left_x, b[3] + left_y]
            tranf_k = [[k[0][0] + left_x, k[0][1] + left_y], [k[1][0] + left_x, k[1][1] + left_y]]
            flattened_k = [val for sublist in tranf_k for val in sublist]
            c = bb[i].conf[0]
            
            bboxes.append(tranf_b) 
            keypoints.append(tranf_k) 
            my_scores.append(c)
                
    return keypoints, bboxes, my_scores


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


def chose_right_bbox(bbox, keypoints, scores):
    #Отбор не совпадающих с другим изображением боксов
    new_bb = []
    new_kp = []
    new_scores = []
    for i in range(len(bbox)):
        if type(bbox[i]) != int:
            new_bb.append(bbox[i])
            new_kp.append(keypoints[i])
            new_scores.append(scores[i])
    return new_bb, new_kp, new_scores


def visualize(image, bboxes, keypoints, scores, image_original=None, bboxes_original=None, keypoints_original=None, show_flag = True):
    # Рисует на изображении предсказанные и настоящие боксы и ключевые точки.
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # !!!!! ВОЗМОЖНО НУЖНО УДАЛИТЬ !!!!!
    fontsize = 12
    keypoints_classes_ids2names = {0: 'A', 1: 'H'}
    for idx, bbox in enumerate(bboxes):
        start_point = (bbox[0], bbox[1])
        end_point = (bbox[2], bbox[3])
        image = cv2.rectangle(image.copy(), start_point, end_point, (0,0,255), 2)
        org = (bbox[0] - 3, bbox[1] - 3)
        image = cv2.putText(image.copy(), str(round(scores[idx], 2)), org , cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
    for kps in keypoints:
        for idx, kp in enumerate(kps):
            overlay = image.copy()
            overlay = cv2.circle(overlay, tuple(kp), 2, (0,0,255), 10)
            # try to make transparent
            alpha = 0.5
            image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
            image = cv2.putText(image.copy(), " " + keypoints_classes_ids2names[idx], tuple(kp), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
    if image_original is None and keypoints_original is None:
        if show_flag:
            plt.figure(figsize=(40,40))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            plt.imshow(image)
            plt.show(block=True)
        else:
            #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image

    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_original = cv2.cvtColor(image_original, cv2.COLOR_BGR2RGB)
        for bbox in bboxes_original:
            start_point = (bbox[0], bbox[1])
            end_point = (bbox[2], bbox[3])
            image_original = cv2.rectangle(image_original.copy(), start_point, end_point, (0,255,0), 2)
        
        for kps in keypoints_original:
            for idx, kp in enumerate(kps):
                orig_overlay = image_original.copy()
                orig_overlay = cv2.circle(orig_overlay, tuple(kp), 2, (0,255,0), 10)
                alpha = 0.5
                image_original = cv2.addWeighted(orig_overlay, alpha, image_original, 1 - alpha, 0)
                #image_original = cv2.circle(image_original, tuple(kp), 2, (0,255,0), 10)
                image_original = cv2.putText(image_original, " " + keypoints_classes_ids2names[idx], tuple(kp), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
                
        f, ax = plt.subplots(1, 2, figsize=(40, 20))
        
        #image_original = cv2.cvtColor(image_original, cv2.COLOR_BGR2RGB)
        ax[0].imshow(image_original)
        ax[0].set_title('Original annotations', fontsize=fontsize)
        
        #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax[1].imshow(image)
        ax[1].set_title('Predicted annotations', fontsize=fontsize)
        plt.show(block=True)

# write one image result
def write_txt(frame, bbox, bbox_scores, kps, path):
    with open(path, 'a') as f:
        s = ''
        if len(bbox):
            b = ' '.join(str(i) for i in bbox)
            k = ' '.join(str(i) for i in kps)
            s = str(frame) + ' ' + b + ' ' + str(bbox_scores) + ' ' + k + '\n'
        else:
            s = str(frame) + '\n'
        f.write(s)
          
    
# Print iterations progress
def printProgressBar (iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█', printEnd = "\r"):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end = printEnd)
    # Print New Line on Complete
    if iteration == total: 
        print('\n')

def video_analysis(model, device, video_path, conf, iou, save_vis):
    annot_path = video_path[:-4] + '.txt'
    if os.path.isfile(annot_path):
        os.remove(annot_path)
        
    cap = cv2.VideoCapture(video_path)
    #parameters for output video
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    size = (int(w), int(h))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    with open(annot_path, 'a') as f:
        for i in [video_path, fps, w, h]:
            s = str(i) + '\n'
            f.write(s)
        
    if save_vis:
        output_video = video_path[:-4] + '_pred.mp4'
        out = cv2.VideoWriter(output_video, fourcc, fps, size, True)
    #parameters for progress bar
    maxim_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    printProgressBar(0, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
    while cap.isOpened():
        # Read a frame from the video
        success, frame = cap.read()
        if success:
            pred = frame.copy()
            pos_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
            # Run YOLOv8 inference on the frame
            #results = model(frame)
            results = model.predict(frame, conf=conf, iou=iou, verbose=False, device=device)
            result = results[0]
            boxes = result.boxes.cpu().numpy()
            keypoints = result.keypoints.cpu().numpy()
            #probability is not working in yolov8
            for i in range(len(boxes)): 
                if len(boxes[i]) > 0:
                    b = boxes[i].xyxy[0].astype(int)
                    k = keypoints[i].xy[0].astype(int)
                    flattened_k = [val for sublist in k for val in sublist]
                    c = boxes[i].conf[0]
                    write_txt(int(pos_frame), b, c, flattened_k, annot_path)
                    pred = visualize(pred, [b], [k], [c], show_flag=False)
                else:
                    write_txt(int(pos_frame), [], [], [], annot_path)
                
            # Visualize the results on the frame
            #annotated_frame = results[0].plot()
            # write into output video 
            if save_vis:
                out.write(pred)
            printProgressBar(pos_frame, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
            # Break the loop if the end of the video is reached
            break
        
    cap.release()
    if save_vis:
        out.release()
    cv2.destroyAllWindows()
    
    
def one_image_analysis(model, device, image_path, conf, iou, save_vis):
    save_dir = image_path[:image_path.rfind('/')] + '/predictions'
    if not os.path.isdir(save_dir):
        os.mkdir(save_dir)
    source = cv2.imread(image_path)
    pred = source.copy()
    annot_path = save_dir + image_path[image_path.rfind('/'):-4] + '_pred.txt'
    if os.path.isfile(annot_path):
        os.remove(annot_path)
    #get predictions
    results = model.predict(source, conf=conf, iou=iou, device=device, verbose=False)
    result = results[0]
    boxes = result.boxes.cpu().numpy()
    keypoints = result.keypoints.cpu().numpy()
    #visualize and write predictions
    if not (len(boxes)):
        write_txt(0, [], [], [], annot_path)
    for i in range(len(boxes)): 
        if len(boxes[i]) > 0:
            b = boxes[i].xyxy[0].astype(int)
            k = keypoints[i].xy[0].astype(int)
            flattened_k = [val for sublist in k for val in sublist]
            c = boxes[i].conf[0]
            write_txt(0, b, c, flattened_k, annot_path)
            pred = visualize(pred, [b], [k], [c], show_flag=False)
        else:
            write_txt(0, [], [], [], annot_path)
            
    if save_vis:
        save_path = save_dir + image_path[image_path.rfind('/'):-4] + '_pred.png'
        cv2.imwrite(save_path, pred)
    
    
def batch_of_image_analysis(model, device, dirr_path, conf, iou, save_vis):
    dir_size = len(glob.glob(dirr_path + '/*')) - 1
    counter = 1
    printProgressBar(0, dir_size, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
    for f in os.scandir(dirr_path):
        if f.is_file() and (f.path.split('.')[-1].lower() == 'png' or f.path.split('.')[-1].lower() == 'jpg'):
            one_image_analysis(model, device, f.path, conf, iou, save_vis)
            printProgressBar(counter, dir_size, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
            counter += 1
            

def selection(boxA, boxB, kpA, kpB, scA, scB, nms_threshold):
    #Функция, фильтрующая накладывающиеся боксы одного объекта разных частей изображения
    if len(boxA) == 0 or len(boxB) == 0:
        if len(boxA) == 0 and len(boxB) == 0:
            return [], [], []
        elif len(boxA) == 0:
            return boxB, kpB, scB
        elif len(boxB) == 0:
            return boxA, kpA, scA
    else:
        #Матрица Джакардова индекса для всех элементов двух частей изображения
        iou_matrix = [[0 for i in range(len(boxB))] for j in range(len(boxA))]

        for i in range(len(iou_matrix)):
            for j in range(len(iou_matrix[0])):
                iou_matrix[i][j] = intersection_over_union(boxA[i], boxB[j])
        
        mean_bb, mean_kp, mean_sc = [], [], []
        
        while max(map(max, iou_matrix)) >= nms_threshold:
            for i in range(len(boxA)):
                for j in range(len(boxB)):
                    if iou_matrix[i][j] == max(map(max, iou_matrix)) and iou_matrix[i][j] >= nms_threshold:
                        #Из совпадающих боксов берем тот, что больше по площади (т.к. вероятнее всего это - полный муравей)
                        area_1 = abs(boxA[i][2] - boxA[i][0]) * abs(boxA[i][3] - boxA[i][1])
                        area_2 = abs(boxB[j][2] - boxB[j][0]) * abs(boxB[j][3] - boxB[j][1])
                        if area_1 > area_2:
                            mean_bb.append(boxA[i])
                            mean_kp.append(kpA[i])
                            mean_sc.append(scA[i])
                        else:
                            mean_bb.append(boxB[j])
                            mean_kp.append(kpB[j])
                            mean_sc.append(scB[j])
                        #Удаляем совпадающие боксы и заменяем их средним значением    
                        #xmin = int((boxA[i][0] + boxB[j][0]) / 2)
                        #ymin = int((boxA[i][1] + boxB[j][1]) / 2)
                        #xmax = int((boxA[i][2] + boxB[j][2]) / 2)
                        #ymax = int((boxA[i][3] + boxB[j][3]) / 2)
                        #mean_bb.append([xmin, ymin, xmax, ymax])
                        #То же самое с ключевыми точками
                        #x_a = int((kpA[i][0][0] + kpB[j][0][0]) / 2)
                        #y_a = int((kpA[i][0][1] + kpB[j][0][1]) / 2)
                        #x_h = int((kpA[i][1][0] + kpB[j][1][0]) / 2)
                        #y_h = int((kpA[i][1][1] + kpB[j][1][1]) / 2)
                        #mean_kp.append([[x_a, y_a], [x_h, y_h]])
                        #и коэффициентом уверенности
                        #mean_sc.append((scA[i] + scB[j]) / 2)
                        
                        boxA[i] = -1
                        boxB[j] = -1
                        #"Зануляем" соответствущие элементы в матрице
                        iou_matrix[i] = [-1] * len(boxB)
                        for row in iou_matrix:
                            row[j] = -1
        
        #Отбираем несовпадающие боксы и ключевые точки
        new_boxB, new_kpB, new_scoresB = chose_right_bbox(boxB, kpB, scB)
        new_boxA, new_kpA, new_scoresA = chose_right_bbox(boxA, kpA, scA)
        bb, kp, sc = [], [], []
        
        if len(new_boxB) == 0 and len(new_boxA) == 0:
            bb, kp, sc = [], [], []
        elif len(new_boxB) == 0:
            bb, kp, sc = new_boxA, new_kpA, new_scoresA
        elif len(new_boxA) == 0:
            bb, kp, sc = new_boxB, new_kpB, new_scoresB
        else:
            bb = np.vstack([np.array(new_boxA), np.array(new_boxB)]).tolist() 
            kp = np.vstack([np.array(new_kpA), np.array(new_kpB)]).tolist() 
            sc = np.hstack([np.array(new_scoresA), np.array(new_scoresB)]).tolist()

        #Объединяем с новыми и несовпадающими боксами
        if len(mean_bb) != 0:
            if len(bb) == 0:
                bb, kp, sc = mean_bb, mean_kp, mean_sc
            else:
                bb = np.vstack([np.array(bb), np.array(mean_bb)]).tolist()
                kp = np.vstack([np.array(kp), np.array(mean_kp)]).tolist()
                sc = np.hstack([np.array(sc), np.array(mean_sc)]).tolist()
        
        return bb, kp, sc
    
    
def iou_filter(bboxes, keypoints, scores, nms_threshold):
    #Функция, объединяющая предсказанные ключевые точки и боксы
    
    previus_bb, previus_kp, previus_sc, current_bb, current_kp, current_sc = [], [], [], [], [], []
    
    for i in range(len(bboxes)):
        for j in range(len(bboxes[0])):
            current_bb, current_kp, current_sc = bboxes[i][j], keypoints[i][j], scores[i][j]
            bb, kp, sc = selection(current_bb, previus_bb, current_kp, previus_kp, current_sc, previus_sc, nms_threshold)
            previus_bb, previus_kp, previus_sc = bb, kp, sc
    
    return previus_bb, previus_kp, previus_sc


def frame_analysis(model, device, frame, pos_frame, annot_path, conf, iou, vis_flag):
    source = frame
    pred = source.copy()
    results = model.predict(source, conf=conf, iou=iou, device=device, verbose=False)
    result = results[0]
    boxes = result.boxes.cpu().numpy()
    keypoints = result.keypoints.cpu().numpy()
    if not (len(boxes)):
        write_txt(0, [], [], [], annot_path)
    for i in range(len(boxes)):
        if len(boxes[i]) > 0:
            b = boxes[i].xyxy[0].astype(int)
            k = keypoints[i].xy[0].astype(int)
            flattened_k = [val for sublist in k for val in sublist]
            c = boxes[i].conf[0]
            write_txt(int(pos_frame), b, c, flattened_k, annot_path)
            if vis_flag:
                pred = visualize(pred, [b], [k], [c], show_flag=False)
        else:
            write_txt(int(pos_frame), [], [], [], annot_path)

    return pred


def frame_cropped(model, device, frame, pos_frame, annot_path, conf, iou, delta_w, delta_h, splits_vertical, splits_horizontal, nms_threshold, vis_flag):
    #разрезаем изображение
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
    pred_im = []
    if vis_flag:
        pred_im = visualize(frame, pred_b, pred_kp, pred_sc, show_flag=False)
    
    if len(pred_b) == 0:
        write_txt(int(pos_frame), [], [], [], annot_path)
    else:
        for bbox, kps, sc in zip(pred_b, pred_kp, pred_sc):
            flattened_k = [val for sublist in kps for val in sublist]
            write_txt(int(pos_frame), bbox, sc, flattened_k, annot_path)
    return pred_im
    
    
def batch_of_cropped_images(model, device, dirr_path, conf, iou, delta_w, delta_h, splits_vertical, splits_horizontal, nms_threshold, save_vis):
    save_image_dir = dirr_path + '/predictions'
    save_annot_dir = dirr_path + '/predictions/labels'
    for i in [save_image_dir, save_annot_dir]:
        if not os.path.exists(i):
            os.mkdir(i)
        else:
            shutil.rmtree(i)
            os.mkdir(i)
    #общий txt для всех изображений дирректории
    #annot_path = save_dir + '/pred.txt'
    #if os.path.isfile(annot_path):
    #    os.remove(annot_path)
    dir_size = len(glob.glob(dirr_path + '/*')) - 1
    counter = 1
    printProgressBar(0, dir_size, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
    for f in os.scandir(dirr_path):
        if f.is_file() and (f.path.split('.')[-1].lower() == 'png' or f.path.split('.')[-1].lower() == 'jpg'):
            im = cv2.imread(f.path)
            annot_path = save_annot_dir + f.path[f.path.rfind('/'):-4] + '_pred.txt'
            pred_im = frame_cropped(model, device, im, 0, annot_path, conf, iou, delta_w, delta_h, splits_vertical, splits_horizontal, nms_threshold, save_vis)
            if save_vis:
                cv2.imwrite(save_image_dir + f.path[f.path.rfind('/'):-4] + '_pred.png', pred_im)
            printProgressBar(counter, dir_size, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
            counter += 1
            
            
def video_cropped(model, device, video_path, conf, iou, delta_w, delta_h, splits_vertical, splits_horizontal, nms_threshold, vis_flag):
    # Открытие видеофайлов и считывание параметров
    cap = cv2.VideoCapture(video_path)
    while not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        cv2.waitKey(1000)
        print("Openning the file...")
    maxim_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    size = (int(w), int(h))
    
    #аннотации
    annot_path = video_path[:-4] + '.txt'
    if os.path.isfile(annot_path):
        os.remove(annot_path)
    with open(annot_path, 'w') as f:
        for i in [video_path, fps, w, h]:
            s = str(i) + '\n'
            f.write(s)
            
    printProgressBar(0, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
    # Видеофайл с предсказаниями
    if vis_flag:
        output_video = video_path[:-4] + '_pred.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, size, True)
    while cap.isOpened():
        # Read a frame from the video
        success, frame = cap.read()
        if success:
            pred = frame.copy()
            pos_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
            pred = frame_cropped(model, device, pred, pos_frame, annot_path, conf, iou, delta_w, delta_h, splits_vertical, splits_horizontal, nms_threshold, vis_flag)
            printProgressBar(pos_frame, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
            if vis_flag:
                out.write(pred)
            if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
                #Если прочитали все кадры - выходим из цикла
                break
    if vis_flag:
        out.release()

    cap.release()
    cv2.destroyAllWindows()
    
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_data_path', nargs='?', default='', help="Specify the path either to the folder with test images to test everything, or the path to a single image, or to video", type=str)
    parser.add_argument('--model_path', nargs='?', default='/home/ubuntu/yolo8/Run/Training/weights/best.pt', help="Specify weights path", type=str)
    parser.add_argument('--conf_threshold', nargs='?', default=0.3, help="Confident threshold for boxes", type=float)
    parser.add_argument('--iou_threshold', nargs='?', default=0.7, help="iou threshold for boxes detection", type=float)
    parser.add_argument('--nms_threshold', nargs='?', default=0.3, help="iou threshold for boxes in intersected areas", type=float)
    parser.add_argument('--save_vis', nargs='?', default=True, help="if true - saves visualizated predictions, else - only txt", type=str2bool)
    parser.add_argument('--overlay_w', nargs='?', default=60, help="Num of pixels that x-axis images intersect", type=int)
    parser.add_argument('--overlay_h', nargs='?', default=30, help="Num of pixels that y-axis images intersect", type=int)
    parser.add_argument('--splits_vertical', nargs='?', default=2, help="Num of pictures in w-axis", type=int)
    parser.add_argument('--splits_horizontal', nargs='?', default=2, help="Num of pictures in h-axis", type=int)
    args = parser.parse_args()
    
    test_data_path = args.test_data_path
    model_path = args.model_path
    conf_threshold = args.conf_threshold
    iou_threshold = args.iou_threshold
    nms_threshold = args.nms_threshold
    save_vis = args.save_vis
    overlay_w = args.overlay_w
    overlay_h = args.overlay_h
    splits_vertical = args.splits_vertical
    splits_horizontal = args.splits_horizontal
    
    sec_start = time.time()
    struct_start = time.localtime(sec_start)
    start_time = time.strftime('%d.%m.%Y %H:%M', struct_start)
    
    model = YOLO(model_path)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print('*******************************ДЕТЕКТИРОВАНИЕ********************************')
    if torch.cuda.is_available():
        print('INFO: device - GPU')
    else:
        print('INFO: device - CPU')
    
    if test_data_path == '':
        print('INFO: не передан путь файла для анализа')
    elif test_data_path[-3:].lower() == 'png' or test_data_path[-3:].lower() == 'jpg':
        print('INFO: Обработка единственного изображения')
        if splits_vertical == 0 and splits_horizontal == 0:
            one_image_analysis(model, device, test_data_path, conf_threshold, iou_threshold, save_vis)
        else:
            frame = cv2.imread(test_data_path)
            pos_frame = 0
            annot_path = test_data_path[:-4] + '_pred.txt'
            if os.path.isfile(annot_path):
                os.remove(annot_path)
            im = frame_cropped(model, device, frame, pos_frame, annot_path, conf_threshold, iou_threshold, overlay_w, overlay_h, splits_vertical, splits_horizontal, nms_threshold, save_vis)
            if len(im) != 0:
                save_path = test_data_path[:-4] + '_pred.png'
                cv2.imwrite(save_path, im)
                
            
    elif test_data_path[-3:].lower() == 'mp4' or test_data_path[-3:].lower() == 'mov':
        print('INFO: Обработка видеофайла')
        if splits_vertical == 0 and splits_horizontal == 0:
            video_analysis(model, device, test_data_path, conf_threshold, iou_threshold, save_vis)
        else:
            video_cropped(model, device, test_data_path, conf_threshold, iou_threshold, overlay_w, overlay_h, splits_vertical, splits_horizontal, nms_threshold, save_vis)
    else:
        print('Обработка папки изображений')
        if splits_vertical == 0 and splits_horizontal == 0:
            batch_of_image_analysis(model, device, test_data_path, conf_threshold, iou_threshold, save_vis)
        else:
            batch_of_cropped_images(model, device, test_data_path, conf_threshold, iou_threshold, overlay_w, overlay_h, splits_vertical, splits_horizontal, nms_threshold, save_vis)
        
    sec_finish = time.time()
    struct_finish = time.localtime(sec_finish)
    finish_time = time.strftime('%d.%m.%Y %H:%M', struct_finish)
    
    print(f'Started {start_time} Finished {finish_time}')
    print('*****************************КОНЕЦ ДЕТЕКТИРОВАНИЯ*****************************')
