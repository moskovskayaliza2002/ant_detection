import re
import json
import numpy as np
import glob
import os
import shutil
import argparse
import time


def convert_to_str(bbs, kps, filename):
    str_list = []
    for i in range(len(bbs)):
        if bbs[i] != 0:
            full_str = '0 '
            x_center, y_center, width, height = bbs[i][0], bbs[i][1], bbs[i][2], bbs[i][3]
            x_a, y_a, x_h, y_h = kps[i][0], kps[i][1], kps[i][2], kps[i][3]
            str_bbox = str(x_center) + ' ' + str(y_center) + ' ' + str(width) + ' ' + str(height)
            str_kps = str(x_a) + ' ' + str(y_a) + ' ' + str(2) + ' ' + str(x_h) + ' ' + str(y_h) + ' ' + str(2)
            full_str += str_bbox + ' '
            full_str += str_kps + '\n'
            #chech_convert(bbs[i], [x_center, y_center, width, height], kps[i], [x_a, y_a, x_h, y_h])
            str_list.append(full_str)
    with open(filename, 'w') as file:
        file.writelines(str_list)
        file.close()


def conv_x(old):
    # Переводит координату х в новую систему координат
    old_min = new_min = 0
    old_range = 100 - 0
    new_range = 1 - 0 # 1920 - 0

    converted = (((old - old_min) * new_range) / old_range) + new_min
    return converted


def conv_y(old):
    # Переводит координату у в новую систему координат
    old_min = new_min = 0
    old_range = 100 - 0
    new_range = 1 - 0 # 1080 - 0

    converted = (((old - old_min) * new_range) / old_range) + new_min
    return converted


def separator(h, b):
    #Функция, что ищет ключевые точки, попадающие в несколько боксов.
    d_h = {}
    N_ob = len(h)
    single_im_h = [0] * N_ob
    for j in range(N_ob):
        if b[j] == 0:
            break
        else:
            xmin, ymin, xmax, ymax = b[j][0] - (b[j][2] / 2), b[j][1] - (b[j][3] / 2), b[j][0] + (b[j][2] / 2), b[j][1] + (b[j][3] / 2)
            all_head_in = []
            for g in range(N_ob):
                if h[g] != 0:
                    x_h, y_h = h[g][0], h[g][1]
                    if (xmin < x_h < xmax) and (ymin < y_h < ymax):
                        #single_im_h[j] = [x_h, y_h]
                        all_head_in.append([x_h, y_h])
            if len(all_head_in) == 1:
                single_im_h[j] = all_head_in[0]
            else:
                d_h[j] = all_head_in
    #print(d_h)
    if d_h != {}:
        keys = d_h.keys()
        values = d_h.values()
        repeads = max(len(l) for l in values)
        for _ in range(repeads):
            for key in keys:
                if type(d_h[key]) != float:
                    arr = d_h[key]
                    for val in d_h[key]:
                        if val in single_im_h:
                            arr.remove(val)
                            d_h[key] = arr
                            #print(type(arr[0] != float) and len(arr[0]) == 1)
                            if type(arr[0] != float) and len(arr) == 1:
                                d_h[key] = arr[0]
                                single_im_h[key] = arr[0]
    #print(values)
    #print(d_h[0])
    #print(d_h)
    exit_flag = False
    if d_h == {}:
        return True
    else:
        for key in keys:
            arr = d_h[key]
            if arr == []:
                continue
            exit_flag = type(arr[0]) == float
        return exit_flag


def correct_comparison(h, a, b):
    # Подбирает ключевые точки под соответствующие боксы
    N_ob = len(h)
    single_im_h = [0] * N_ob
    single_im_a = [0] * N_ob
    for j in range(N_ob):
        if b[j] == 0:
            break
        else:
            xmin, ymin, xmax, ymax = b[j][0] - (b[j][2] / 2), b[j][1] - (b[j][3] / 2), b[j][0] + (b[j][2] / 2), b[j][1] + (b[j][3] / 2)
            for g in range(N_ob):
                if h[g] != 0:
                    x_h, y_h = h[g][0], h[g][1]
                    if (xmin < x_h < xmax) and (ymin < y_h < ymax):
                        single_im_h[j] = [x_h, y_h]

            for g in range(N_ob):
                if a[g] != 0:
                    x_a, y_a = a[g][0], a[g][1]
                    if (xmin < x_a < xmax) and (ymin < y_a < ymax):
                        single_im_a[j] = [x_a, y_a]

    return single_im_h, single_im_a, b


def join_keypoints(head, abdomen):
    # Соединяет ключевые точки головы и брюшка в одну запись
    single_im_k = []
    for j in range(len(head)):
        if abdomen[j] != 0 and head[j] != 0:
            x_a, y_a = abdomen[j][0], abdomen[j][1]
            #print(f"{head[j]}, no: {j}")
            x_h, y_h = head[j][0], head[j][1]
            single_im_k.append([x_a, y_a, x_h, y_h])

        else:
            single_im_k.append(0)
    return single_im_k


def read_json(images_path, root_path, path, train_fraction = 0.8, max_obj = 50):
    # Основная функция, перебирает все изображения и сохраняет измененные на новый диапазон координаты боксов и ключевых точек в формат, для считывания модели.

    dir_size = len(os.listdir(images_path))
    train_labels = root_path + "labels/train/"
    test_labels = root_path + "labels/val/"
    train_images = root_path + "images/train/"
    test_images = root_path + "images/val/"

    #if os.path.exists(root_path):
    #    shutil.rmtree(root_path)
    #for i in [train_labels, test_labels, train_images, test_labels]:
    #    os.makedirs(i)

    #head_list = [] # shape [N_im, max_obj, 2]
    #abdomen_list = [] # shape [N_im, max_obj, 2]
    #bboxes_list = [] # shape [N_im, max_obj, 4]

    with open(path) as f:
        data = json.load(f)

    pattern = r"/(\d+/\d+-\d+\.png)$"

    count_images = 1
    for img in data:
        name = img['img'][img['img'].find('-') + 1:-4]
        #print(name)
        single_head_list = [0] * max_obj
        single_abdomen_list = [0] * max_obj
        count_head = 0
        count_abdimen = 0

        if not 'kp-1' in img:
            print(f"Skipped {img['img']}, not labeled")
            continue
        for kps in img['kp-1']:
            label = kps['keypointlabels'][0]
            kp_x = kps['x']
            kp_y = kps['y']

            if label == 'Abdomen':
                single_abdomen_list[count_abdimen] = [conv_x(kp_x), conv_y(kp_y)]
                count_abdimen += 1
            elif label == 'Head':
                single_head_list[count_head] = [conv_x(kp_x), conv_y(kp_y)]
                count_head += 1


        single_bboxes_list = [0] * max_obj
        for i, bboxes in enumerate(img['label']):
            x = bboxes['x'] + (bboxes['width'] / 2)
            y = bboxes['y'] + (bboxes['height'] / 2)
            width = bboxes['width']
            height = bboxes['height']
            #print(f"not conv bb: {x, y, width, height}")

            if bboxes['rectanglelabels'][0] == 'Ant':
                #print(f"conv bb: {conv_x(x), conv_y(y), conv_x(width), conv_y(height)}")
                single_bboxes_list[i] = [conv_x(x), conv_y(y), conv_x(width), conv_y(height)]


        # ТУТ СОПОСТАВЛЕНИЕ И СОХРАНЕНИЕ ПО ИМЕНИ ИЗОБРАЖЕНИЯ + объединение
        if separator(single_head_list, single_bboxes_list) and separator(single_abdomen_list, single_bboxes_list):
            compared_h, compared_a, _ = correct_comparison(single_head_list, single_abdomen_list, single_bboxes_list)
            single_keypoints_list = join_keypoints(compared_h, compared_a)
            #bb_filename = bboxes_path + '/bbox' + str(number) + '.txt'
            #write_txt(single_bboxes_list, bb_filename)
            if count_images <= int(dir_size * train_fraction):
                annot_path = train_labels + name + '.txt'
                image_path = train_images + name + '.png'
            else:
                annot_path = test_labels + name + '.txt'
                image_path = test_images + name + '.png'
            #k_filename = keypoints_path + '/keypoint' + str(number) + '.txt'
            #write_txt(single_keypoints_list, k_filename)
            #print(f"kps {single_keypoints_list}")
            #print(f"bbs {single_bboxes_list}")
            convert_to_str(single_bboxes_list, single_keypoints_list, annot_path)
            shutil.copyfile(images_path + name + '.png', image_path)
            count_images += 1
            #print(f'№ {name}, ants: {np.count_nonzero(single_bboxes_list)}')
        else:
            print(f"Skipped {img['img']}")

    return 0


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


def read_json_natsub(images_path, root_path, path, num_data, train_fraction = 0.8, max_obj = 50):
    # Основная функция, перебирает все изображения и сохраняет измененные на новый диапазон координаты боксов и ключевых точек в формат, для считывания модели.

    dir_size = len(os.listdir(images_path))
    train_labels = root_path + "labels/train/"
    test_labels = root_path + "labels/val/"
    train_images = root_path + "images/train/"
    test_images = root_path + "images/val/"

    train_count = get_last_number(train_images)
    val_count = get_last_number(test_images)
    #if os.path.exists(root_path):
    #    shutil.rmtree(root_path)
    #for i in [train_labels, test_labels, train_images, test_labels]:
    #    os.makedirs(i)

    #head_list = [] # shape [N_im, max_obj, 2]
    #abdomen_list = [] # shape [N_im, max_obj, 2]
    #bboxes_list = [] # shape [N_im, max_obj, 4]

    with open(path) as f:
        data = json.load(f)

    pattern = r"/(\d+/\d+-\d+\.png)$"

    count_images = 1
    for img in data:
        #num_data = img['img'][img['img'].find('-') - 1]
        #number = img['img'][img['img'].find('-') + 1:img['img'].find('_')]
        number = img['img'][img['img'].rfind('e') + 1 : img['img'].rfind('.')]
        old_image_name = "image" + number + ".png"
        #old_image_name = num_data + "_image" + number + ".png"
        #labels_name = num_data + "_labels" + number + ".txt"
        #print(name)
        single_head_list = [0] * max_obj
        single_abdomen_list = [0] * max_obj
        count_head = 0
        count_abdimen = 0

        if not 'kp-1' in img:
            print(f"Skipped {img['img']}, not labeled")
            continue
        for kps in img['kp-1']:
            label = kps['keypointlabels'][0]
            kp_x = kps['x']
            kp_y = kps['y']

            if label == 'Abdomen':
                single_abdomen_list[count_abdimen] = [conv_x(kp_x), conv_y(kp_y)]
                count_abdimen += 1
            elif label == 'Head':
                single_head_list[count_head] = [conv_x(kp_x), conv_y(kp_y)]
                count_head += 1


        single_bboxes_list = [0] * max_obj
        for i, bboxes in enumerate(img['label']):
            x = bboxes['x'] + (bboxes['width'] / 2)
            y = bboxes['y'] + (bboxes['height'] / 2)
            width = bboxes['width']
            height = bboxes['height']
            #print(f"not conv bb: {x, y, width, height}")

            if bboxes['rectanglelabels'][0] == 'Ant':
                #print(f"conv bb: {conv_x(x), conv_y(y), conv_x(width), conv_y(height)}")
                single_bboxes_list[i] = [conv_x(x), conv_y(y), conv_x(width), conv_y(height)]


        # ТУТ СОПОСТАВЛЕНИЕ И СОХРАНЕНИЕ ПО ИМЕНИ ИЗОБРАЖЕНИЯ + объединение
        if separator(single_head_list, single_bboxes_list) and separator(single_abdomen_list, single_bboxes_list):
            compared_h, compared_a, _ = correct_comparison(single_head_list, single_abdomen_list, single_bboxes_list)
            single_keypoints_list = join_keypoints(compared_h, compared_a)
            #bb_filename = bboxes_path + '/bbox' + str(number) + '.txt'
            #write_txt(single_bboxes_list, bb_filename)
            if count_images <= int(dir_size * train_fraction):
                annot_path = train_labels + str(train_count + 1) + ".txt"
                image_path = train_images + str(train_count + 1) + ".png"
                train_count += 1
            else:
                annot_path = test_labels + str(val_count + 1) + ".txt"
                image_path = test_images + str(val_count + 1) + ".png"
                val_count += 1
            #k_filename = keypoints_path + '/keypoint' + str(number) + '.txt'
            #write_txt(single_keypoints_list, k_filename)
            #print(f"kps {single_keypoints_list}")
            #print(f"bbs {single_bboxes_list}")
            convert_to_str(single_bboxes_list, single_keypoints_list, annot_path)
            shutil.copyfile(images_path + old_image_name, image_path)
            count_images += 1
            #print(f'№ {name}, ants: {np.count_nonzero(single_bboxes_list)}')
        else:
            print(f"Skipped {img['img']}")

    return 0


def vis_check(im_path, label_path):
    im = cv2.imread(im_path)
    h, w = im.shape[:2]
    bboxes, keypoints = read_yolo_labels(label_path)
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

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_path', nargs='?', default='', help="Specify directory where images stored", type=str)
    parser.add_argument('--root_path', nargs='?', default='', help="Specify directory to create dataset", type=str)
    parser.add_argument('--json_path', nargs='?', default='', help="Specify path to json file", type=str)
    parser.add_argument('--train_fraction', nargs='?', default=0.8, help="train split fraction", type=float)

    args = parser.parse_args()
    images_path = args.images_path
    ROOT = args.root_path
    JSON = args.json_path
    train_fracktion = args.train_fraction
    read_json_natsub(images_path, ROOT, JSON, "2", train_fracktion)
    #read_json(images_path, ROOT, JSON, train_fracktion)
