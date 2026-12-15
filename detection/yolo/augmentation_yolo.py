import random
import os
import cv2
import shutil
import argparse
import re
from shapely.geometry import Polygon

class Sizes:
    
    # Минимальные значение для генерации высоты и ширины
    Min_new_w = 100
    Min_new_h = 50
    
    # Максимальные значение для генерации высоты и ширины
    Max_new_w = 200 # bc 1920 // 4 = 480
    Max_new_h = 100 # bc 1080 // 4 = 270
    
'''
Функция выреза из оригинального изображения кусочка 
    image - оригинальное изображение
    im_size - размер (w, h), к которому нужно будет привести вырезанный кусочек
'''
def crop_image(image, im_size):
    height, width= image.shape[:2]
    crop_size = 0
    crop = []
    
    while crop_size <= 0:
        
        x_start = random.randint(0, width - Sizes.Max_new_w)
        y_start = random.randint(0, height - Sizes.Max_new_h)
    
        new_w = random.randint(Sizes.Min_new_w, Sizes.Max_new_w)
        new_h = random.randint(Sizes.Min_new_h, Sizes.Max_new_h)
        crop = image[y_start : y_start + new_h, x_start : x_start + new_w]
        crop_size = crop.size
    
    crop = cv2.resize(crop, im_size, interpolation = cv2.INTER_AREA)
    norm_x_start = conv(x_start, 0, width, 0, 1)
    norm_y_start = conv(y_start, 0, height, 0, 1)
    norm_x_end = conv(x_start + new_w, 0, width, 0, 1)
    norm_y_end = conv(y_start + new_h, 0, height, 0, 1)
    
    return crop, x_start, y_start, x_start + new_w, y_start + new_h

'''
Функция поиска последнего использованного числа в именах файла дирректории
    directory - абсолютный путь до дирректории
'''
def get_last_number(directory):
    file_list = os.listdir(directory)
    max_number = 0
    for file in file_list:
        match = re.search(r'(\d+).png', file)
        if match:
            number = int(match.group(1))
            max_number = max(max_number, number)
    return max_number

'''
Функция записи аннотаций в текстовый файл в формате yolo
    filename - абсолютный путь сохраняемого файла
    bbox - список нормализованных огриничивающих рамок [N, 4]
    kps - список нормализованных ключевых точек [N, 4]
'''
def write_labels(filename, bbox, kps):
    str_list = []
    for i in range(len(bbox)):
        full_str = '0 '
        x_center, y_center, width, height = bbox[i][0], bbox[i][1], bbox[i][2], bbox[i][3]
        x_a, y_a, x_h, y_h = kps[i][0], kps[i][1], kps[i][2], kps[i][3]
        str_bbox = str(x_center) + ' ' + str(y_center) + ' ' + str(width) + ' ' + str(height)
        str_kps = str(x_a) + ' ' + str(y_a) + ' ' + str(2) + ' ' + str(x_h) + ' ' + str(y_h) + ' ' + str(2)
        full_str += str_bbox + ' '
        full_str += str_kps + '\n'
        str_list.append(full_str)
    with open(filename, 'w') as file:
        file.writelines(str_list)
        file.close()
        
'''
Функция проверки через визуализацию рамки и ключевых точек на новом изображении
    im - новое изображение типа numpy.array()
    bboxes - список нормализованных огриничивающих рамок [N, 4]
    keypoints - список нормализованных ключевых точек [N, 4]
'''    
def vis_check(im, bboxes, keypoints):
    w, h = im.shape[:2]
    for bbox in bboxes:
        x_center = conv(bbox[0], 0, 1, 0, w)
        y_center = conv(bbox[1], 0, 1, 0, h)
        width = conv(bbox[2], 0, 1, 0, w)
        height = conv(bbox[3], 0, 1, 0, h)
        xmin = x_center - width//2
        ymin = y_center - height//2
        xmax = x_center + width//2
        ymax = y_center + height//2
        start_point = (int(xmin), int(ymin))
        end_point = (int(xmax), int(ymax))
        im = cv2.rectangle(im.copy(), start_point, end_point, (255,0,0), 1)
    for kps in keypoints:
        x_a = int(conv(kps[0], 0, 1, 0, w))
        y_a = int(conv(kps[1], 0, 1, 0, h))
        x_h = int(conv(kps[2], 0, 1, 0, w))
        y_h = int(conv(kps[3], 0, 1, 0, h))
        overlay = im.copy()
        overlay = cv2.circle(overlay, (x_h, y_h), 2, (255,0,0), 10)
        overlay = cv2.circle(overlay, (x_a, y_a), 2, (255,0,0), 10)
        alpha = 0.5
        im = cv2.addWeighted(overlay, alpha, im, 1 - alpha, 0)
        cv2.putText(im, "A", (x_a, y_a), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
        cv2.putText(im, "H", (x_h, y_h), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
        
    cv2.imshow('im+annot', im)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
'''
Функция перевода значения на другой интервал
    old - значение для перевода
    old_min - минимальное значение прошлого интервала
    old_max - максимальное значение прошлого интервала
    new_min - минимальное значение нового интервала
    new_max - максимальное значение прошлого интервала
''' 
def conv(old, old_min, old_max, new_min, new_max):
    # Переводит координату в новую систему координат
    old_range = old_max - old_min
    new_range = new_max - new_min
    
    converted = (((old - old_min) * new_range) / old_range) + new_min
    return converted

'''
Функция проверки положения двух прямоугольников
    rectangle1 - кортеж координат внешнего прямоугольника
    rectangle2 - кортеж координат внутреннего прямоугольника
'''
def check_rectangle_position(rectangle1, rectangle2):
    x1_min, y1_min, x1_max, y1_max = rectangle1
    x2_min, y2_min, x2_max, y2_max = rectangle2

    if (x2_min >= x1_min and x2_max <= x1_max and y2_min >= y1_min and y2_max <= y1_max):
        return 1  # Прямоугольник 2 внутри прямоугольника 1
    elif (x2_max < x1_min or x2_min > x1_max or y2_max < y1_min or y2_min > y1_max):
        return 3  # Прямоугольники не пересекаются
    else:
        return 2  # Прямоугольники пересекаются, но не лежат внутри друг друга
    
'''
Функция перевода аннотаций под новое изображение
    label_path - путь до аннотаций, соответствующих оригинальному изображению
    left_x - левая граница вырезанного кусочка по х
    left_y - левая граница вырезанного кусочка по у
    right_x - правая граница вырезанного кусочка по х
    right_y - правая граница вырезанного кусочка по у
'''
def resize_labels(label_path, left_x, left_y, right_x, right_y, h, w):
    new_kp = []
    new_bb = []
    real_ants = 0
    nouse_ants = 0
    flag = True
    
    with open(label_path) as f:
        for i in f:
            clas, x_center, y_center, width, height, x_a, y_a, _, x_h, y_h, _ = map(float, i[:-1].split(' '))
            x_center = conv(x_center, 0, 1, 0, w)
            y_center = conv(y_center, 0, 1, 0, h)
            width = conv(width, 0, 1, 0, w)
            height = conv(height, 0, 1, 0, h)
            xmin = x_center - width//2
            ymin = y_center - height//2
            xmax = x_center + width//2
            ymax = y_center + height//2
            x_a = conv(x_a, 0, 1, 0, w)
            y_a = conv(y_a, 0, 1, 0, h)
            x_h = conv(x_h, 0, 1, 0, w)
            y_h = conv(y_h, 0, 1, 0, h)
            status = check_rectangle_position((left_x, left_y, right_x, right_y), (xmin, ymin, xmax, ymax))
            if status == 2:
                nouse_ants += 1
                flag = False
            elif status == 1:
                real_ants += 1
                res_xmin = conv(xmin, left_x, right_x, 0, 1)
                res_ymin = conv(ymin, left_y, right_y, 0, 1)
                res_xmax = conv(xmax, left_x, right_x, 0, 1)
                res_ymax = conv(ymax, left_y, right_y, 0, 1)

                new_bb.append([(res_xmin + res_xmax)/2, (res_ymin + res_ymax)/2, res_xmax - res_xmin, res_ymax - res_ymin])
                res_x_a = conv(x_a, left_x, right_x, 0, 1)
                res_y_a = conv(y_a, left_y, right_y, 0, 1)
                res_x_h = conv(x_h, left_x, right_x, 0, 1)
                res_y_h = conv(y_h, left_y, right_y, 0, 1)
                new_kp.append([res_x_a, res_y_a, res_x_h, res_y_h])
                real_ants += 1
                
    return real_ants, nouse_ants, new_bb, new_kp
        
                
'''
Основная функция генерации аугментации
    epoch - количество раз, сколько будет выполнена генерация области для каждого изображения
    orig_images_path - путь до оригинального оригинальных (полноразмерных) изображений
    orig_labels_path - путь до оригинальных аннотаций
    new_images_path - путь до новых изображений
    new_labels_path - путь до новых аннотаций
'''
def aug(epoch, orig_images_path, orig_labels_path, new_images_path, new_labels_path): 
    counter = get_last_number(new_images_path)
    files = os.listdir(new_images_path)
    random_file = random.choice(files)
    im = cv2.imread(new_images_path + "/" + random_file)
    height, width, _ = im.shape
    im_size = (height, width)
    del files
    save = True #для отладки, чтобы не засорять мусорными изображениями память
    for f in os.scandir(orig_images_path):
        if f.is_file() and f.path.split('.')[-1].lower() == 'png':
            original_image = cv2.imread(f.path)
            h, w = original_image.shape[:2]
            number = f.path[f.path.rfind('/') + 1 : f.path.rfind('.')]
            for i in range(epoch):
                cr_im, left_x, left_y, right_x, right_y = crop_image(original_image, im_size)
                real_ants, nouse_ants, new_bb, new_kp = resize_labels(orig_labels_path + "/" + number + '.txt', left_x, left_y, right_x, right_y, h, w)
                if real_ants > 0 and nouse_ants == 0:
                    image_filename = new_images_path + '/' + str(counter + 1) + '.png'
                    label_filename = new_labels_path + '/' + str(counter + 1) + '.txt'
                    print(image_filename)
                    if save:
                        image_filename = new_images_path + '/' + str(counter + 1) + '.png'
                        label_filename = new_labels_path + '/' + str(counter + 1) + '.txt'
                        cv2.imwrite(image_filename, cr_im)
                        write_labels(label_filename, new_bb, new_kp)
                        counter += 1
                    else:
                        vis_check(cr_im, new_bb, new_kp)
                
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--final_train_data', nargs='?', default="", help="Specify the path to the folder, where are stored all data", type=str)
    parser.add_argument('--original_data', nargs='?', default="", help="Specify the path to the folder to original data", type=str)
    parser.add_argument('--epoch', nargs='?', default=40, help="How many times repeat cropper loop", type=int)
    args = parser.parse_args()
    final_train_data = args.final_train_data
    original_data = args.original_data
    epoch = args.epoch
    
    if final_train_data != "" and original_data != "":
        aug(epoch, original_data + "images/train",  original_data + "labels/train", final_train_data + "images/train", final_train_data + "labels/train")
        aug(epoch, original_data + "images/val",  original_data + "labels/val", final_train_data + "images/val", final_train_data + "labels/val")
        
    
