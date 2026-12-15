import cv2
import numpy as np
import time
import copy
import yaml
import argparse
from collections import OrderedDict

def draw_circle(event, x, y, flags, param):
    global img
    global cache
    global coords
    if event == cv2.EVENT_LBUTTONDBLCLK:
        cache = copy.deepcopy(img)
        coords.append([x, y])
        print('(x:',x,',y:',y,')')
        str1 = '(x:'+ str(x) + ',y:'+ str(y) + ')'
        cv2.putText(img,str1 , (x, y), cv2.FONT_HERSHEY_PLAIN,1.0, (0, 0, 255), thickness=1)
        cv2.circle(img,(x,y),3,(0, 0, 255),-1)

    if event == cv2.EVENT_MBUTTONDBLCLK:
        img = copy.deepcopy(cache)
        coords.pop()
        cv2.imshow('src', img)

def save_coords_to_yaml(yaml_path, coords, video_path):
    with open(yaml_path, 'a') as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))
        yaml.dump(OrderedDict({'video_path': video_path, 'coordinates': coords}), f)

def show_polygon(im, coords, yml_path, v_path):
    window_name = 'polygon'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    pts = np.array(coords, np.int32)
    pts = pts.reshape((-1, 1, 2))
    isClosed = True
    color = (0, 255, 0)
    thickness = 3
    image = cv2.polylines(im, [pts], isClosed, color, thickness)

    print("INFO: Нажмите Esc чтобы не сохранять координаты и Enter чтобы сохранить")
    while(1):
        cv2.imshow('polygon', image)
        next_step = cv2.waitKey(0)
        if next_step == 27:
            break
        if next_step == 13:
            save_coords_to_yaml(yml_path, coords, v_path)
            break
    cv2.destroyAllWindows()

def choose_polygon(video_path):
    yaml_path = video_path[:-4] + "/tmp" + video_path[video_path.rfind("/"):-4] + "_speed_plos.yml"

    cap = cv2.VideoCapture(video_path)
    while not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        cv2.waitKey(1000)
        print("Openning the file...")

    flag, frame = cap.read()
    if flag:
        global img
        global cache
        global coords
        img = frame
        cache = copy.deepcopy(img)
        cv2.namedWindow('src', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('src',draw_circle)
        coords = []
        exit_flag = True
        while True:
            cv2.imshow('src',img)
            key = cv2.waitKey(100)
            if key == ord('q'): # Нажмите q, чтобы выйти
                break
            if key == 13: # Нажмите Enter, чтобы замкнуть полигон
                if len(coords) >= 4:
                    show_polygon(frame, coords, yaml_path, video_path)
                    break
                else:
                    print("Необходимо как минимум 4 точки для создания полигона")
        cv2.destroyAllWindows()
        print(coords)

if __name__ == '__main__':
    print("INFO: двойной клик левой кнопкой мыши поставит точку, двойной клик колесика отменит последнюю нарисованную точку")
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_path', nargs='?', default="/media/ubuntu/Новый том/ant_detection/compute_files/speed_analysis/test/video0.mp4", help="path to video for dynamic density analysis", type=str)
    args = parser.parse_args()

    video_path = args.video_path
    choose_polygon(video_path)
