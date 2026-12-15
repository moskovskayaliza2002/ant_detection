import sys

import cv2
import numpy as np
import time
import copy
import yaml
import argparse
from collections import OrderedDict
#from universal_RCNN_test import read_yaml
import os
#moskovskaya_ed@rrcki.ru
from ruamel.yaml import YAML

def read_yaml(yml_filename):
    with open(yml_filename) as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))
        datas = list(yaml.safe_load_all(f))
        #datas = list(yaml.danger_load(f))
        return datas[0]

'''
def read_yaml_with_metadata_and_chunks(yml_filename, chunk_size=100):
    """Считывает YAML файл, извлекая метаданные и frames блоками."""
    with open(yml_filename) as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))

        # Считываем первые 4 строки для метаданных
        metadata = {}
        for _ in range(4):
            line = f.readline().strip()
            if line:
                key, value = line.split(': ', 1)
                metadata[key] = value

        # Извлекаем frames
        frames = []
        current_chunk = []

        for line in f:
            line = line.strip()
            if line:
                print("new line")
                print(line)
                current_chunk.append(yaml.safe_load(line))
                if len(current_chunk) >= chunk_size:
                    yield metadata, current_chunk  # Возвращаем метаданные и текущую порцию frames
                    current_chunk = []  # Сбрасываем текущую порцию

        # Возвращаем оставшиеся данные, если они есть
        if current_chunk:
            yield metadata, current_chunk
'''
def read_file_header(file_path):
    with open(file_path, 'r') as file:
        header = {}

        # Читаем первую строку
        line = file.readline().strip()
        if line.startswith('name:'):
            header['name'] = line.split(':')[1].strip()

        # Читаем вторую строку
        line = file.readline().strip()
        if line.startswith('FPS:'):
            header['FPS'] = int(line.split(':')[1].strip())

        # Читаем третью строку
        line = file.readline().strip()
        if line.startswith('weight:'):
            header['weight'] = int(line.split(':')[1].strip())

        # Читаем четвертую строку
        line = file.readline().strip()
        if line.startswith('height:'):
            header['height'] = int(line.split(':')[1].strip())

        return header


class FrameReader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.position = 0  # Начальная позиция
        self.file = open(file_path, 'r')

    def __iter__(self):
        return self

    def __next__(self):
        return self.read_next_frame_block()

    def read_next_frame_block(self):
        #self.file.seek(self.position)  # Перемещаем указатель файла на текущую позицию
        current_frame = None
        b = []
        s = []
        k = []
        b_flag, s_flag, k_flag = False, False, False

        for line in self.file:
            line = line.strip()
            #self.position += 1  # Обновляем позицию
            if line.startswith('frames:'):
                continue

            if line.startswith('- frame:'):
                if current_frame is not None:
                    bboxes = np.array(b).reshape(-1, 4).tolist()
                    keypoints = np.array(k).reshape(-1, 2, 2).tolist()
                    yield {
                        'frame': current_frame,
                        'bboxes': bboxes,
                        'bboxes_scores': s,
                        'keypoints': keypoints
                    }

                current_frame = int(line.split(':')[1].strip())
                b = []
                s = []
                k = []
                b_flag, s_flag, k_flag = False, False, False
                continue

            if line.startswith('bboxes_scores:'):
                b_flag = False
                s_flag = True
                k_flag = False
                continue

            if line.startswith('bboxes:') and not line.startswith('bboxes_scores:'):
                b_flag = True
                s_flag = False
                k_flag = False
                continue

            if line.startswith('keypoints:'):
                b_flag = False
                s_flag = False
                k_flag = True
                continue

            if b_flag:
                bbox_values = line.split()
                b.append(float(bbox_values[-1]))

            if s_flag:
                score_values = line.split()
                s.append(float(score_values[-1]))

            if k_flag:
                keypoint_values = line.split()
                k.append(float(keypoint_values[-1]))

        if current_frame is not None:
            bboxes = np.array(b).reshape(-1, 4).tolist()
            keypoints = np.array(k).reshape(-1, 2, 2).tolist()
            yield {
                'frame': current_frame,
                'bboxes': bboxes,
                'bboxes_scores': s,
                'keypoints': keypoints
            }

        #raise StopIteration  # eсли больше нет кадров

    def close(self):
        self.file.close()


def read_txt(path):
    data = []
    name, fps, weight, height = 0, 0, 0, 0
    bb_one_frame, bs_one_frame, kp_one_frame = [], [], []
    last_frame = 1
    num_lines = 0
    all_frames = []
    with open(path, 'r') as f:
        num_lines = sum(1 for line in f)
    with open(path, 'r') as f:
        for i, s in enumerate(f):
            if i == 0:
                name = s[:-1]
            elif i == 1:
                fps = round(float(s[:-1]))
            elif i == 2:
                weight = int(float(s[:-1]))
            elif i == 3:
                height = int(float(s[:-1]))
            else:
                l = s[:-1].split(' ')
                frame = int(l[0])
                all_frames.append(frame)
                if last_frame != frame:
                    data.append(OrderedDict({'frame': last_frame, 'bboxes': bb_one_frame, 'bboxes_scores': bs_one_frame, 'keypoints': kp_one_frame}))
                    bb_one_frame, bs_one_frame, kp_one_frame = [], [], []
                    last_frame = frame
                if len(l) > 1:
                    bbox = list(map(int, l[1:5]))
                    bbox_scores = float(l[5])
                    kps = list(map(int, l[6:]))
                else:
                    kps, bbox, bbox_scores = [], [], 0
                bb_one_frame.append(bbox)
                bs_one_frame.append(bbox_scores)
                kp_one_frame.append(kps)
                if i == num_lines - 1:
                    data.append(OrderedDict({'frame': frame, 'bboxes': bb_one_frame, 'bboxes_scores': bs_one_frame, 'keypoints': kp_one_frame}))
    d = OrderedDict({'name': name, 'FPS': fps, 'weight': weight, 'height': height, 'frames': data})
    print(f"Кадров с детекциями: {len(data)}")
    return d


def draw_circle_input(event, x, y, flags, param):
    global img
    global cache
    global real_coords
    global pix_coords
    if event == cv2.EVENT_LBUTTONDBLCLK:
        cache = copy.deepcopy(img)
        pix_coords.append([x, y])
        print('Пиксельные координаты (x:',x,',y:',y,')')
        real_x, real_y = map(float, input("Реальные координаты (x,y): ").split(","))
        real_coords.append([real_x, real_y])
        str1 = '(x:'+ str(x) + ',y:'+ str(y) + ')'
        str2 = '(x:'+ str(real_x) + ',y:'+ str(real_y) + ')'
        cv2.putText(img,str1 , (x, y), cv2.FONT_HERSHEY_PLAIN,1.0, (0, 0, 255), thickness=1)
        cv2.circle(img,(x,y),3,(0, 0, 255),-1)
        cv2.putText(img,str2 , (x, y-20), cv2.FONT_HERSHEY_PLAIN,1.0, (0, 255, 0), thickness=1)
        
    if event == cv2.EVENT_MBUTTONDBLCLK:
        img = copy.deepcopy(cache)
        pix_coords.pop()
        real_coords.pop()
        cv2.imshow('src', img)
        
def draw_circle(event, x, y, flags, param):
    global coords
    global img
    global cache
    global real_coords
    global pix_coords
    if event == cv2.EVENT_LBUTTONDBLCLK:
        cache = copy.deepcopy(img)
        pix_coords.append([x, y])
        print('Пиксельные координаты (x:',x,',y:',y,')')
        str1 = '(x:'+ str(x) + ',y:'+ str(y) + ')'
        cv2.putText(img,str1 , (x, y), cv2.FONT_HERSHEY_PLAIN,1.0, (0, 0, 255), thickness=1)
        cv2.circle(img,(x,y),3,(0, 0, 255),-1)
        real = find_point_of_matrix(coords, [x, y])
        str2 = '(x:'+ str(round(real[0],2)) + ',y:'+ str(round(real[1],2)) + ')'
        cv2.putText(img,str2 , (x, y-25), cv2.FONT_HERSHEY_PLAIN,1.0, (0, 255, 0), thickness=2)
        
    if event == cv2.EVENT_MBUTTONDBLCLK:
        img = copy.deepcopy(cache)
        pix_coords.pop()
        cv2.imshow('src', img)
        
        
def save_coords_to_yaml(yaml_path, p_coords, r_coords, video_path):
    with open(yaml_path, 'w') as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))
        yaml.dump(OrderedDict({'video_path': video_path, 'pixel_coordinates': p_coords, 'real_coordinates': r_coords}), f)
        
def read_coords_yaml(yaml_path):
    with open(yaml_path) as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))
        datas = list(yaml.safe_load_all(f))
        return datas[0]['pixel_coordinates'], datas[0]['real_coordinates']
    
    
def correlate_points(video_path, num_points, yaml_path):
    cap = cv2.VideoCapture(video_path)
    while not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        cv2.waitKey(1000)
        print("Openning the file...")
    
    flag, frame = cap.read()
    if flag:
        global img  
        global cache  
        img = frame
        global real_coords
        global pix_coords
        real_coords = []
        pix_coords = []
        cache = copy.deepcopy(img)
        cv2.namedWindow('src', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('src',draw_circle_input)
        exit_flag = True
        while(len(pix_coords) != num_points):
            cv2.imshow('src',img)
            if cv2.waitKey (100) == ord ('q'): # Нажмите q, чтобы выйти
                break
        cv2.destroyAllWindows()
    if len(pix_coords) == num_points:
        print("/-----------------------------------------------------------------------/")
        print("INFO: Нажмите Esс чтобы не сохранять координаты и Enter чтобы сохранить")
        print("/-----------------------------------------------------------------------/")
        while(1):
            cv2.namedWindow('src', cv2.WINDOW_NORMAL)
            cv2.imshow('src', img)
            next_step = cv2.waitKey(0)
            if next_step == 27:
                print("_______УДАЛЕНО_______")
                break
            if next_step == 13:
                save_coords_to_yaml(yaml_path, pix_coords, real_coords, video_path)
                print("_______СОХРАНЕНО_______")
                break
        cv2.destroyAllWindows()
    
    return img
        
def find_point_of_matrix(coords, point):
    src_pts, dst_pts = coords
    matrix, mask = cv2.findHomography(np.float32(src_pts), np.float32(dst_pts))
    matches_mask = mask.ravel().tolist() 
    pts = np.float32(np.array([[point]])) 
    dst = cv2.perspectiveTransform(pts, matrix)
    return dst[0][0]
    
def find_matrix(coords):
    src_pts, dst_pts = coords
    matrix, mask = cv2.findHomography(np.float32(src_pts), np.float32(dst_pts))
    return matrix

def save_matrix(yaml_path, matrix):
    matrix = matrix.tolist()
    with open(yaml_path, 'w') as f:
        yaml.dump({'matrix': matrix}, f)
        
def read_matrix(yaml_path):
    with open(yaml_path) as f:
        datas = list(yaml.safe_load_all(f))
        return datas[0]['matrix']
    
def find_points(im, video_path):
    global coords
    coords = read_coords_yaml(yaml_path)
    matrix = find_matrix(coords)

    name = video_path[video_path.rfind('/'):video_path.rfind('.')]
    matrix_path = video_path[:video_path.rfind('/')] + name + '_matrix.yml'
    #path = yaml_path[:yaml_path.rfind('/')] + name + '_matrix.yml'
    save_matrix(matrix_path, matrix)
    print("INFO: Матрица сохранена")
    global img  
    global cache  
    global real_coords
    global pix_coords
    img = im
    real_coords = []
    pix_coords = []
    cache = copy.deepcopy(img)
    cv2.namedWindow('src', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('src',draw_circle)
    exit_flag = True
    
    print("INFO: Нажмите q, чтобы выйти")
    while(1):
        cv2.imshow('src',img)
        if cv2.waitKey (100) == ord ('q'):
            break
    cv2.destroyAllWindows()


'''
def change_detections_to_real(detection_yaml, matrix):
    #Менятся порядок записи в файл, посмотри, как это влияет
    if os.path.exists(detection_yaml):
        ANT_DATA = read_yaml(detection_yaml)
    else:
        txt_path = detection_yaml[:-3] + 'txt'
        ANT_DATA = read_txt(txt_path)
    for frame in ANT_DATA['frames']:
        #print(frame['frame'])
        if len(frame['bboxes']):
            orig_bb = np.resize(np.float32(np.array(frame['bboxes'])), (len(frame['bboxes']), 2, 2))
            orig_kps = np.resize(np.float32(np.array(frame['keypoints'])), (len(frame['bboxes']), 2, 2))
            frame['bboxes'] = np.resize(cv2.perspectiveTransform(orig_bb, matrix), (len(frame['bboxes']), 4)).tolist()
            frame['keypoints'] = cv2.perspectiveTransform(orig_kps, matrix).tolist()
        
    print("ПРЕОБРАЗОВАНИЯ ЗАКОНЧЕНЫ")
    name = detection_yaml[detection_yaml.rfind('/'):detection_yaml.rfind('.')]
    new_detection_yaml = detection_yaml[:detection_yaml.rfind('/')] + name + '_real_coords' + '.yml'
    with open(new_detection_yaml, 'w') as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))
        yaml.dump(OrderedDict({'name': ANT_DATA['name'], 'FPS': ANT_DATA['FPS'], 'weight': ANT_DATA['weight'], 'height': ANT_DATA['height']}), f)
        data = OrderedDict({"frames":ANT_DATA['frames']})
        yaml.dump(data, f)
    #print(f"INFO: Данные сохранены в файл: {new_detection_yaml}")
'''


def change_detections_to_real(detection_yaml, matrix):
    #Менятся порядок записи в файл, посмотри, как это влияет
    if os.path.exists(detection_yaml):
        ANT_DATA = read_yaml(detection_yaml)
    else:
        txt_path = detection_yaml[:-3] + 'txt'
        ANT_DATA = read_txt(txt_path)
    for frame in ANT_DATA['frames']:
        #print(frame['frame'])
        if len(frame['bboxes']):
            orig_bb = np.resize(np.float32(np.array(frame['bboxes'])), (len(frame['bboxes']), 2, 2))
            orig_kps = np.resize(np.float32(np.array(frame['keypoints'])), (len(frame['bboxes']), 2, 2))
            frame['bboxes'] = np.resize(cv2.perspectiveTransform(orig_bb, matrix), (len(frame['bboxes']), 4)).tolist()
            frame['keypoints'] = cv2.perspectiveTransform(orig_kps, matrix).tolist()

    print("ПРЕОБРАЗОВАНИЯ ЗАКОНЧЕНЫ")
    name = detection_yaml[detection_yaml.rfind('/'):detection_yaml.rfind('.')]
    new_detection_yaml = detection_yaml[:detection_yaml.rfind('/')] + name + '_real_coords' + '.yml'
    count = 1
    with open(new_detection_yaml, 'w') as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))

        # Записываем основные метаданные
        yaml.dump(OrderedDict({'name': ANT_DATA['name'], 'FPS': ANT_DATA['FPS'], 'weight': ANT_DATA['weight'], 'height': ANT_DATA['height']}), f)

        # Записываем кадры по одному
        frames_data = OrderedDict({"frames": []})
        for frame in ANT_DATA['frames']:
            #print(f"кадр {count}")
            #frames_data["frames"].append(frame)
            # Записываем текущий кадр
            yaml.dump(OrderedDict({"frames": [frame]}), f)
            count += 1

        # Записываем оставшиеся кадры, если есть
        if len(frames_data["frames"]) > 0:
            yaml.dump(frames_data, f)
        
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_path', nargs='?', default="/home/ubuntu/ant_detection/problems/parts_of_full/mean_speed.mp4", help="path to video for dynamic density analysis", type=str)
    parser.add_argument('--num_points', nargs='?', default=25, help="number of points", type=int)
    parser.add_argument('--action', nargs='?', default='T', help="T - tranform detection to real coords, GM - get matrix", type=str)
    args = parser.parse_args()
    
    if args.action == 'GM':
        yaml_path = args.video_path[:args.video_path.rfind('/')] + args.video_path[args.video_path.rfind('/'):args.video_path.rfind('.')] + "_real_coords.yml"
        print("INFO: двойной клик левой кнопкой мыши поставит точку, двойной клик колесика отменит последнюю нарисованную точку")
        img = correlate_points(args.video_path, args.num_points, yaml_path)
        find_points(img, args.video_path)
    
    elif args.action == 'T':
        print('***************************ПРЕОБРАЗОВАНИЕ КООРДИНАТ***************************')
        name = args.video_path[args.video_path.rfind('/'):args.video_path.rfind('.')]
        '''
        pixel_path = args.video_path[:args.video_path.rfind('/')] + name + '.yml'
        matrix_path = args.video_path[:args.video_path.rfind('/')] + name + '_matrix.yml'
        matrix = read_matrix(matrix_yaml)
        matrix = np.array(matrix, dtype=np.float32)
        '''
        base_dir = args.video_path[:args.video_path.rfind('/')]
        short_name = name.lstrip('/')
        # The GUI stores the intermediate files in <video_name>/tmp/, the
        # command-line scripts keep them next to the video.  Both layouts work.
        tmp_dir = os.path.join(base_dir, short_name, 'tmp')
        pixel_candidates = [os.path.join(tmp_dir, short_name + '.yml'),
                            os.path.join(base_dir, short_name + '.yml')]
        matrix_candidates = [os.path.join(tmp_dir, short_name + '_matrix.yml'),
                             os.path.join(base_dir, short_name + '_matrix.yml')]
        pixel_path = next((p for p in pixel_candidates if os.path.exists(p)), pixel_candidates[0])
        matrix_path = next((m for m in matrix_candidates if os.path.exists(m)), matrix_candidates[0])
        if not os.path.exists(matrix_path):
            print(f"ERROR: transformation matrix not found: {matrix_path}")
            print("Run this script with --action GM first to assign the real coordinates.")
            sys.exit(1)
        matrix = read_matrix(matrix_path)
        matrix = np.array(matrix, dtype=np.float32)
        change_detections_to_real(pixel_path, matrix)
        print('*****************************КОНЕЦ ПРЕОБРАЗОВАНИЯ*****************************')
    else:
        print("Нет такого параметра запуска")
