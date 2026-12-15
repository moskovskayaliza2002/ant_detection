import shutil
import argparse
import os
import cv2
import numpy as np
import re
import matplotlib.pyplot as plt

def get_orig_annot(annot_path):
    transformed_kp = []
    transformed_bb = []
    with open(annot_path, 'r') as f:
        for line in f:
            s = line[:-1].split(' ')
            pred_bb = [float(s[1]), float(s[2]), float(s[3]), float(s[4])]
            transformed_bb.append(pred_bb)
            
            pred_kps = [float(s[5]), float(s[6]), float(s[8]), float(s[9])]
            transformed_kp.append(pred_kps)
            
    return transformed_bb, transformed_kp

   
def crop_one_im(img, splits_vertical, splits_horizontal, delta_w, delta_h):
    crop_w = 0
    crop_h = 0
    
    height = img.shape[0]
    width = img.shape[1]
    
    vertical_split_images = []
    
    # start vertical devide image
    width_cutoff = width // splits_vertical
    crop_w = width_cutoff
    start = 0
    finish = width_cutoff + delta_w
    for i in range(splits_vertical):
        vertical_split_images.append(img[:, start:finish])
        if len(vertical_split_images) < splits_vertical - 1:
            start = finish - 2 * delta_w
            finish += width_cutoff
        else:
            start = finish - 2 * delta_w
            finish = width
    
    all_images = [[0 for i in range(splits_vertical)] for j in range(splits_horizontal)]
    
    for i, ver_im in enumerate(vertical_split_images):
        img = cv2.rotate(ver_im, cv2.ROTATE_90_CLOCKWISE)
        height = img.shape[0]
        width = img.shape[1]
        width_cutoff = width // splits_horizontal
        crop_h = width_cutoff
        start = 0
        finish = width_cutoff + delta_h
        counter_splits = 0
        for j in range(splits_horizontal):
            new_image = img[:, start:finish]
            new_image = cv2.rotate(new_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            counter_splits += 1
            if counter_splits < splits_horizontal - 1:
                start = finish - 2 * delta_h
                finish += width_cutoff
            else:
                start = finish - 2 * delta_h
                finish = width
            all_images[j][i] = new_image
    all_images.reverse()
    return all_images, crop_w, crop_h
    
    
def conv_x(old, old_min, new_min, old_max, new_max):
    old_range = old_max - old_min  
    new_range = new_max - new_min 
    
    converted = (((old - old_min) * new_range) / old_range) + new_min
    if converted < 0:
        print(f'{converted} = ((({old} - {old_min}) * {new_range}) / {old_range}) + {new_min}')
    return converted


def conv_y(old, old_min, new_min, old_max, new_max):
    old_range = old_max - old_min  
    new_range = new_max - new_min 
    
    converted = (((old - old_min) * new_range) / old_range) + new_min
    if converted < 0:
        print(f'{converted} = ((({old} - {old_min}) * {new_range}) / {old_range}) + {new_min}')
    return converted


def resize_bboxes_kps(bboxes, kps, left_x, left_y, right_x, right_y):
    # Изменяет размеры боксов
    new_list_bboxes = []
    new_list_kps = []
    k = 0
    flag = True
    nouse_ant = 0
    for i in range(len(bboxes)):
        # [xmin, ymin, xmax, ymax]
        xmin = bboxes[i][0] - (bboxes[i][2]/2)
        ymin = bboxes[i][1] - (bboxes[i][3]/2)
        xmax = bboxes[i][0] + (bboxes[i][2]/2)
        ymax = bboxes[i][1] + (bboxes[i][3]/2)
        #ymin, xmin, ymax, xmax = bboxes[i][1], bboxes[i][0], bboxes[i][3], bboxes[i][2]
        
        # проверка на то, что границы не пересекают муравья
        '''
        if left_x <= xmin and left_y <= ymin:
            if xmax <= right_x and ymax <= right_y:
                flag = True
            else:
                flag = False
                nouse_ant += 1
        else:
            flag = False
            nouse_ant += 1

        # проверка на то, что это не бокс за границей обрезанной области
        if flag == True and (xmin >= left_x and ymin >= left_y and xmax <= right_x and ymax <= right_y): 
            #resize to 224 224
            x_f = conv_x(bboxes[i][0], left_x, 0, right_x, 1)
            y_f = conv_y(bboxes[i][1], left_y, 0, right_y, 1)
            #x_s = conv_x(bboxes[i][2], left_x, 0, right_x, 1)
            #y_s = conv_y(bboxes[i][3], left_y, 0, right_y, 1)
            new_list_bboxes.append([x_f, y_f, bboxes[i][2] * 2, bboxes[i][3] * 2])
        
            x_a = conv_x(kps[i][0], left_x, 0, right_x, 1)
            y_a = conv_y(kps[i][1], left_y, 0, right_y, 1)
            x_h = conv_x(kps[i][2], left_x, 0, right_x, 1)
            y_h = conv_y(kps[i][3], left_y, 0, right_y, 1)
            new_list_kps.append([x_a, y_a, x_h, y_h])
            k += 1
        '''
        # проверка на то, что границы не пересекают муравья
        if ((ymin < left_y < ymax or ymin < right_y < ymax) and (xmax > left_x and xmin < right_x)) or ((xmin < left_x < xmax or xmin < right_x < xmax) and (ymax > left_y and ymin < right_y)):
            flag = False
            nouse_ant += 1
        else:
            flag = True
        #if (xmin < left_x < xmax or xmin < right_x < xmax) and (ymax > left_y and ymin < right_y): #left_y < ymin < right_y:
        #    flag = False
        # проверка на то, что это не бокс за границей обрезанной области
        if flag == True and not(xmax <= left_x or ymax <= left_y or ymin >= right_y or xmin >= right_x):
            #new_list_bboxes.append([xmin - left_x, ymin - left_y, xmax - left_x, ymax - left_y])
            #resize to 224 224
            x_f = conv_x(xmin, left_x, 0, right_x, 1)
            y_f = conv_y(ymin, left_y, 0, right_y, 1)
            x_s = conv_x(xmax, left_x, 0, right_x, 1)
            y_s = conv_y(ymax, left_y, 0, right_y, 1)
            new_list_bboxes.append([(x_f + x_s)/2, (y_f + y_s)/2, abs(x_s - x_f), abs(y_s - y_f)])
            #l = [x_f, y_f, x_s, y_s]
            #neg += sum([num for num in l if num < 0])
            x_a = conv_x(kps[i][0], left_x, 0, right_x, 1)
            y_a = conv_y(kps[i][1], left_y, 0, right_y, 1)
            x_h = conv_x(kps[i][2], left_x, 0, right_x, 1)
            y_h = conv_y(kps[i][3], left_y, 0, right_y, 1)
            new_list_kps.append([x_a, y_a, x_h, y_h])
            #new_list_kps.append([x_a - left_x, y_a - left_y, x_h - left_x, y_h - left_y])
            k += 1
    return k, nouse_ant, new_list_bboxes, new_list_kps


def write_txt(bbox, kps, path):
    with open(path, 'w') as f:
        for b, k in zip(bbox, kps):
            s = ''
            bb = ' '.join(str(i) for i in b)
            kp = str(k[0]) + ' ' + str(k[1]) + ' 2 ' + str(k[2]) + ' ' + str(k[3]) + ' 2'
            s = '0 ' + bb + ' ' + kp + '\n'
            f.write(s)
        
        
def verification(split, bb, kps, images, crop_w, crop_h, delta_w, delta_h, w, h, s_path, counter):
    num_lines = len(images)
    num_rows = len(images[0]) 
    
    #converted = (((old - old_min) * new_range) / old_range) + new_min
    #поскольку аннотации нормированы
    n_w = 1
    n_h = 1
    n_crop_w = (((crop_w - 0) * n_w) / w) + 0 
    n_crop_h = (((crop_h - 0) * n_h) / h) + 0
    n_delta_w = (((delta_w - 0) * n_w) / w) + 0
    n_delta_h = (((delta_h - 0) * n_h) / h) + 0
    
    for i, line in enumerate(images):
        for j, image in enumerate(line):
            if j == 0:
                left_x = 0
                right_x = n_crop_w + n_delta_w
            elif j == num_rows - 1:
                left_x = n_w - n_crop_w - n_delta_w
                right_x = n_w
            else:
                left_x = j * n_crop_w - n_delta_w
                right_x = left_x + n_crop_w + 2 * n_delta_w
                
            if i == 0:
                left_y = 0
                right_y = n_crop_h + n_delta_h
            elif i == num_lines - 1:
                left_y = n_h - n_crop_h - n_delta_h
                right_y = n_h
            else:
                left_y = i * n_crop_h - n_delta_h
                right_y = left_y + n_crop_h + 2 * n_delta_h
                
            ants_counter, noise, bboxes, keypoints = resize_bboxes_kps(bb, kps, left_x, left_y, right_x, right_y)
            if ants_counter != 0 and noise == 0:
                resized = cv2.resize(image, (640, 640), interpolation = cv2.INTER_AREA)
                cv2.imwrite(s_path + f'/images/{split}/' + str(counter + 1) + '.png', resized)
                print(s_path + f'/images/{split}/' + str(counter + 1) + '.png')
                write_txt(bboxes, keypoints, s_path + f'/labels/{split}/' + str(counter + 1) + '.txt')
                #write_bbox(bboxes, s_path + '/bboxes' + '/bbox' + str(counter + 1) + '.txt')
                #write_bbox(keypoints, s_path + '/keypoints' + '/keypoint' + str(counter + 1) + '.txt')
                counter += 1
                
    return counter

'''
Функция поиска последнего использованного числа в именах файла дирректории
    directory - абсолютный путь до дирректории
'''
def get_last_number(directory):
    max_number = 0
    if os.listdir(directory):
        file_list = os.listdir(directory)
        for file in file_list:
            match = re.search(r'(\d+).png', file)
            if match:
                number = int(match.group(1))
                max_number = max(max_number, number)
    return max_number

def cropper(old_root_path, new_root_path, split, splits_vertical, splits_horizontal, delta_w, delta_h):
    new_annot_path = new_root_path + f'/labels/{split}'
    new_images_path = new_root_path + f'/images/{split}'
    
    for i in [new_annot_path, new_images_path]:
        if not os.path.exists(i):
            os.mkdir(i)
        #else:
            #shutil.rmtree(i)
            #os.mkdir(i) 
            
    #c count + 1 начнется нумерация
    count = get_last_number(new_images_path)
    for f in os.scandir(old_root_path + f'/images/{split}'):
        if f.is_file() and f.path.split('.')[-1].lower() == 'png':
            original_image = cv2.imread(f.path)
            h, w, _ = original_image.shape
            number = f.path[f.path.rfind('/'):-4]
            original_bboxs, original_keypoints = get_orig_annot(old_root_path + f'/labels/{split}/' + number + '.txt')
            #number = int(f.path[f.path.rfind('e') + 1 : f.path.rfind('.')])
            #original_bboxs = find_bbox(number, old_root_path)
            #_, original_keypoints = find_kp(number, old_root_path)
            new_images, cr_w, cr_h = crop_one_im(original_image, splits_vertical, splits_horizontal, delta_w, delta_h)
            count = verification(split, original_bboxs, original_keypoints, new_images, cr_w, cr_h, delta_w, delta_h, w, h, new_root_path, count)



def visualize(image_path, annot_path, image_original=None, bboxes_original=None, keypoints_original=None):
    image = cv2.imread(image_path)
    h, w, _ = image.shape
    bboxes, keypoints = get_orig_annot(annot_path)
    fontsize = 1
    keypoints_classes_ids2names = {0: 'A', 1: 'H'}
    for bbox in bboxes:
        tr_1 = int((((bbox[0] - 0) * w) / 1) + 0)
        tr_2 = int((((bbox[1] - 0) * h) / 1) + 0)
        tr_3 = int((((bbox[2] - 0) * w) / 1) + 0)
        tr_4 = int((((bbox[3] - 0) * h) / 1) + 0)
        start_point = (tr_1 - (tr_3//2), tr_2 - (tr_4//2))
        end_point = (tr_1 + (tr_3//2), tr_2 + (tr_4//2))
        image = cv2.rectangle(image.copy(), start_point, end_point, (255,0,0), 1)
    
    for kps in keypoints:
        x_a = int((((kps[0] - 0) * w) / 1) + 0)
        y_a = int((((kps[1] - 0) * h) / 1) + 0)
        x_h = int((((kps[2] - 0) * w) / 1) + 0)
        y_h = int((((kps[3] - 0) * h) / 1) + 0)
        image = cv2.circle(image.copy(), (x_a, y_a), 2, (255,0,0), 2)
        image = cv2.putText(image.copy(), " " + keypoints_classes_ids2names[0], (x_a, y_a), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1, cv2.LINE_AA)
        
        image = cv2.circle(image.copy(), (x_h, y_h), 2, (255,0,0), 2)
        image = cv2.putText(image.copy(), " " + keypoints_classes_ids2names[1], (x_h, y_h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1, cv2.LINE_AA)
        
    if image_original is None and keypoints_original is None:
        plt.figure(figsize=(40,40))
        plt.imshow(image)
        plt.show(block=True)

    else:
        for bbox in bboxes_original:
            start_point = (bbox[0], bbox[1])
            end_point = (bbox[2], bbox[3])
            image_original = cv2.rectangle(image_original.copy(), start_point, end_point, (0,255,0), 2)
        
        for kps in keypoints_original:
            for idx, kp in enumerate(kps):
                image_original = cv2.circle(image_original, tuple(kp), 2, (0,255,0), 10)
                image_original = cv2.putText(image_original, " " + keypoints_classes_ids2names[idx], tuple(kp), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

        f, ax = plt.subplots(1, 2, figsize=(40, 20))

        ax[0].imshow(image_original)
        ax[0].set_title('Original image', fontsize=fontsize)

        ax[1].imshow(image)
        ax[1].set_title('Transformed image', fontsize=fontsize)
        plt.show(block=True)
        
        
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--old_root', nargs='?', default='/home/ubuntu/yolo8/data/dataset', help="Specify directory with old dataset, there should be such folders as images, keypoints and bboxes", type=str)
    parser.add_argument('--new_root', nargs='?', default='/home/ubuntu/yolo8/data/cropped', help="Specify path for new data directory", type=str)
    parser.add_argument('--overlay_w', nargs='?', default=60, help="Num of pixels that x-axis images intersect", type=int)
    parser.add_argument('--overlay_h', nargs='?', default=30, help="Num of pixels that y-axis images intersect", type=int)
    parser.add_argument('--splits_vertical', nargs='?', default=2, help="Num of pictures in w-axis", type=int)
    parser.add_argument('--splits_horizontal', nargs='?', default=2, help="Num of pictures in h-axis", type=int)
    args = parser.parse_args()
    
    new_root = args.new_root
    for i, f in enumerate([new_root + '/labels', new_root + '/images', new_root + '/labels/train', new_root + '/labels/val', new_root + '/images/train', new_root + '/images/val']):
        if not os.path.exists(f):
            os.mkdir(f)
        '''
        else:
            if i != 0 and i != 1:
                shutil.rmtree(f)
                os.mkdir(f)
        '''
    
    if os.path.isdir(args.old_root + '/images/train'):
        cropper(args.old_root, args.new_root, 'train', args.splits_vertical, args.splits_horizontal, args.overlay_w, args.overlay_h)
    if os.path.isdir(args.old_root + '/images/val'):
        cropper(args.old_root, args.new_root, 'val', args.splits_vertical, args.splits_horizontal, args.overlay_w, args.overlay_h)
    if os.path.isdir(args.old_root + '/images/test'):
        for i, f in enumerate([new_root + '/images/test', new_root + '/images/test']):
            if not os.path.exists(f):
                os.mkdir(f)
        cropper(args.old_root, args.new_root, 'test', args.splits_vertical, args.splits_horizontal, args.overlay_w, args.overlay_h)
