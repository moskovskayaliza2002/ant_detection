import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from analysis.from_pixels_to_real_coords import read_matrix
import argparse
import numpy as np
import cv2
import re
import copy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import xlsxwriter
import datetime

def read_tracks_from_txt(path):
    tracks = []
    last_no = 0
    with open(path) as f:
        for i in f:
            dic = {}
            #a = list(map(float, i[:-2].split(' ')))
            a = i[:-2].split(' ')
            no = int(a[0])
            frame_ind = int(a[1])
            ind = int(a[2])
            color = a[3]
            track = [float(i) for i in a[4:]]
            track = np.array(track).reshape((-1, 5)).tolist()
            dic[frame_ind] = track
            tracks.append(dic)
    return tracks


def get_line_coords(video_path):
    #Функция, рисующая линию вдоль которой считаются пересечения
    print("INFO: Поставьте две точки. двойной клик левой кнопкой мыши поставит точку, двойной клик колесика отменит последнюю нарисованную точку")
    cap = cv2.VideoCapture(video_path)
    while not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        cv2.waitKey(1000)
        print("Openning the file...")
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    totalNoFrames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    durationInSeconds = totalNoFrames / fps
    durationInMinutes = round(durationInSeconds / 60, 2)
    fps = round(fps)
    
    flag, frame = cap.read()
    exit_flag = False
    while not exit_flag:
        if flag:
            global img  
            global cache
            global coords
            img = frame
            cache = copy.deepcopy(img)
            cv2.namedWindow('src', cv2.WINDOW_NORMAL)
            cv2.setMouseCallback('src',draw_circle)
            coords = []
            exit_flag = False
            while(len(coords) != 2):
                cv2.imshow('src',img)
                if cv2.waitKey (100) == ord ('q'): # Нажмите q, чтобы выйти
                    break
            cv2.destroyAllWindows()
            if len(coords) == 2:
                exit_flag = show_line(frame, coords)
        else:
            flag, frame = cap.read()
            
    return fps, totalNoFrames, coords, durationInMinutes


def split_1_min(start_frame, data, FPS):
    #Функция, делящая траектории по соответствующим минутным интервалам
    distance = FPS * 60
    tracks_minuta = []
    counter = 0
    new_track = []
    for track in data:
        frame_ind = int(list(track.keys())[0])
        tr = list(track.values())[0]
        if frame_ind == start_frame:
            new_track = [[-1, -1, -1, -1, -1]] * distance
            if len(tr) >= distance:
                new_track = tr[:distance]
            else:
                end = np.array([[-1, -1, -1, -1, -1]] * (distance - len(tr)))
                new_track = np.row_stack((np.array(tr), end)).tolist()
            
            if np.array(new_track).shape != (distance, 5):
                print("Размер изменился в пункте 1")
            
        elif frame_ind < start_frame:
            new_track = [[-1, -1, -1, -1, -1]] * distance
            diffence = start_frame - frame_ind
            if len(tr[diffence:]) != 0:
                if len(tr[diffence:]) >= distance:
                    new_track = tr[diffence:diffence + distance]
                else:
                    end = np.array([[-1, -1, -1, -1, -1]] * (distance - len(tr[diffence:])))
                    new_track = np.row_stack((np.array(tr[diffence:]), end)).tolist()
                    
                
            if np.array(new_track).shape != (distance, 5):
                print("Размер изменился в пункте 2")
                
        elif frame_ind > start_frame:
            new_track = [[-1, -1, -1, -1, -1]] * distance
            diffence = frame_ind - start_frame
            if len(tr) >= distance - diffence:
                if distance - diffence > 0:
                    new_track[diffence:] = tr[:distance-diffence]
                if np.array(new_track).shape != (distance, 5):
                    print("Размер изменился в пункте 3.1", np.array(new_track).shape)
    
            else:
                begin = np.array([[-1,-1,-1,-1,-1]] * diffence)
                begin_center = np.vstack((begin, np.array(tr)))
                ending =  np.array([[-1,-1,-1,-1,-1]] * (distance - len(tr) - diffence))
                new_track = np.vstack((begin_center, ending)).tolist()
                if np.array(new_track).shape != (distance, 5):
                    print("Размер изменился в пункте 3.2", np.array(new_track).shape)
            
        if new_track != [[-1.0, -1.0, -1.0, -1.0, -1.0]] * distance:
            counter += 1
            tracks_minuta.append([new_track])
    
    return tracks_minuta


def side_of_point(x, y, line):
    #Функция, определяющая с какой стороны относительно линии находится каждая точка
    x1, y1 = line[0][0], line[0][1]
    x2, y2 = line[1][0], line[1][1]
    d = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
    if x == -1 and y == -1:
        return 'o'
    elif d < 0:
        return 'l'
    else:
        return 'r'
    
def replace(string, char_list):
    #Функция, заменяющая 2 и более последовательных знаков на 1
    for char in char_list:
        pattern = char + '{2,}'
        string = re.sub(pattern, char, string)
    return string


def draw_circle(event, x, y, flags, param):
    #Эвент, рисующий или отменяющий рисование точки по клику мышки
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
        
def show_line(im, coords):
    #Функция, визуализирующая получившуюся линию
    window_name = 'line'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    pts = np.array(coords, np.int32)
    pts = pts.reshape((-1, 1, 2))
    isClosed = True
    color = (0, 255, 0)
    thickness = 3
    image = cv2.polylines(im, [pts], isClosed, color, thickness)
    
    result = False
    print("INFO: Нажмите Enter чтобы продолжить расчет или Ctrl + c чтобы завершить программу")
    while(1):
        cv2.imshow('line', image)
        next_step = cv2.waitKey(0)
        if next_step == 27:
            break
        if next_step == 13:
            result = True
            break
            
    cv2.destroyAllWindows()
    return result

def counter_per_min(tracks, line):
    #Функция, считающая количество пересечений в минуте
    all_crosses = 0
    for track in tracks:
        if type(track[0]) == float:
            pass
        else:
            way = [side_of_point(point[0], point[1], line) for point in track]
            while 'o' in way:
                way.remove('o')
            short_way = replace(''.join(way), ['l', 'r'])
            all_crosses += len(short_way) - 1
    return all_crosses

'''
def counter_per_min(tracks, line, min_points_threshold=15):
    #Функция, считающащая количество пересечений в минуту
    all_crosses = 0
    prev_cross = None
    prev_half = None
    count = 0
    for track in tracks:
        if type(track[0]) == float:
            pass
        else:
            way = [side_of_point(point[0], point[1], line) for point in track]
            while 'o' in way:
                way.remove('o')
            for i, cross in enumerate(way):
                if cross != prev_cross or (i > 0 and cross != prev_half):
                    if count >= min_points_threshold:
                        all_crosses += 1
                    prev_cross = cross
                    prev_half = cross
                    count = 1
                else:
                    count += 1
    return all_crosses
'''
def read_cvc(path, name):
    #Считывание всех методов подсчета на листе конкретного видео
    df = pd.read_excel(path, sheet_name=name)
    lenth = len(df["time / type"].values) - 3
    intensity = df["Ручной"].values[:lenth].tolist()
    intensity_tracks = df['Ручной с треками'].values[:lenth].tolist()
    intensity_truth = df['Проверка'].values[:lenth].tolist()
    return intensity, intensity_tracks, intensity_truth

'''
def draw_intensity_graficks(intensity, csv_path, name, path):
    #Функция, рисующая график интенсивности
    if csv_path == "":
        plt.title("Динамическая интенсивность")
        plt.xlabel("Номер минуты")
        plt.ylabel("Количество особей")
        plt.grid()
        plt.plot(range(len(intensity)), intensity, linestyle = '--', color='r',linewidth = 3, label='Автоматический подсчет')
        plt.legend(loc = 'best')
        plt.savefig(path)
    else:
        real_data, real_data_tracks, intensity_truth = read_cvc(csv_path, name)
        plt.figure(figsize=(20,12))
        plt.title("Динамическая интенсивность")
        plt.xlabel("Номер минуты")
        plt.ylabel("Количество особей")
        plt.grid()
        plt.plot(range(len(intensity)), intensity, linestyle = '--', color='r',linewidth = 3, label='Автоматический подсчет')
        plt.plot(range(len(real_data)), real_data, color='b',linestyle = ':', linewidth = 3,label='Ручной подсчет')
        plt.plot(range(len(real_data_tracks)), real_data_tracks, color='g',  linewidth = 3, linestyle = '-.', label='Ручной с треками')
        plt.plot(range(len(intensity_truth)), intensity_truth, color='black',  linewidth = 3, linestyle = ':', label='Проверка')
        
        plt.legend(loc = 'best')
        plt.savefig(path)
'''

def create_excel_file(intensity, path):
    workbook = xlsxwriter.Workbook(path)
    worksheet = workbook.add_worksheet()

    # Установка заголовков столбцов
    worksheet.write('A1', 'Время')
    worksheet.write('B1', 'Автоматический подсчет (кол-во особей)')

    # Заполняем ячейки в столбце "время"
    for i in range(len(intensity)):
        start_time = datetime.timedelta(minutes=i)
        end_time = datetime.timedelta(minutes=i+1)
        worksheet.write(i + 1, 0, f"{start_time}-{end_time if i < len(intensity) - 1 else 'конец'}")

    # Заполняем ячейки в столбце "автоматический подсчет (кол-во особей)"
    for i in range(len(intensity)):
        worksheet.write(i + 1, 1, intensity[i])

    workbook.close()


def draw_intensity_graficks(intensity, csv_path, name, path):
    create_excel_file(intensity, path[:-3] + "xlsx")
    # Функция, рисующая график интенсивности
    if csv_path == "":
        plt.title("Динамическая интенсивность")
        plt.xlabel("Номер минуты")
        plt.ylabel("Количество особей")
        plt.grid()
        plt.plot(range(len(intensity)), intensity, linestyle='--', color='r', linewidth=3, label='Автоматический подсчет')
        for i, value in enumerate(intensity):
            plt.scatter(i, value, color='r')  # Добавляем точки значений
            plt.text(i, value, str(value), fontsize=10, va='bottom')  # Подписываем значения
        plt.legend(loc='best')
        plt.savefig(path)
    else:
        real_data, real_data_tracks, intensity_truth = read_cvc(csv_path, name)
        plt.figure(figsize=(20, 12))
        plt.title("Динамическая интенсивность")
        plt.xlabel("Номер минуты")
        plt.ylabel("Количество особей")
        plt.grid()
        plt.plot(range(len(intensity)), intensity, linestyle='--', color='r', linewidth=3, label='Автоматический подсчет')
        plt.plot(range(len(real_data)), real_data, color='b', linestyle=':', linewidth=3, label='Ручной подсчет')
        plt.plot(range(len(real_data_tracks)), real_data_tracks, color='g', linewidth=3, linestyle='-.', label='Ручной с треками')
        plt.plot(range(len(intensity_truth)), intensity_truth, color='black', linewidth=3, linestyle=':', label='Проверка')

        for i, value in enumerate(intensity):
            plt.scatter(i, value, color='r')  # Добавляем точки значений
            plt.text(i, value, str(value), fontsize=10, va='bottom')  # Подписываем значения

        plt.legend(loc='best')
        plt.savefig(path)

def count_intensity(video_path, matrix, tracks_path, pix_points):
    real_points = cv2.perspectiveTransform(pix_points[None, :, :], matrix)
    tracks = read_tracks_from_txt(tracks_path)
    counter = 0
    all_intensity = []

    cap = cv2.VideoCapture(video_path)
    while not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        cv2.waitKey(1000)
        print("Openning the file...")

    FPS = round(cap.get(cv2.CAP_PROP_FPS))
    number_of_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    distance = FPS * 60
    for i in range(1, int(number_of_frames) + 1, distance):
        tracks_minute = []
        if i != 1 and i + distance < number_of_frames:
            tracks_minute = np.squeeze(split_1_min(i+(1*counter), tracks, FPS)).tolist()
        else:
            tracks_minute = np.squeeze(split_1_min(i, tracks, FPS)).tolist()
        ANTS = counter_per_min(tracks_minute, real_points[0])
        counter += 1
        all_intensity.append(ANTS)

    return all_intensity

  
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_path', nargs='?', default="/home/ubuntu/ant_detection/problems/another_full_video/plos.yml", help="Specify path to video", type=str)
    parser.add_argument('--csv_path', nargs='?', default="", help="Specify path to gt data", type=str)
    
    args = parser.parse_args()
    base_dir = os.path.dirname(args.video_path)
    filename = args.video_path[args.video_path.rfind('/')+1:args.video_path.rfind('.')]
    tmp_dir = os.path.join(base_dir, filename, 'tmp')
    # The GUI stores the intermediate files in <video_name>/tmp/; the command
    # line scripts may keep them next to the video.  Both layouts are accepted.
    matrix_candidates = [os.path.join(tmp_dir, filename + '_matrix.yml'),
                         os.path.join(base_dir, filename + '_matrix.yml')]
    tracks_candidates = [os.path.join(tmp_dir, filename + '_tracks.txt'),
                         os.path.join(base_dir, filename + '_tracks.txt')]
    matrix_path = next((m for m in matrix_candidates if os.path.exists(m)), matrix_candidates[0])
    tracks_path = next((tr for tr in tracks_candidates if os.path.exists(tr)), tracks_candidates[0])
    if not os.path.exists(matrix_path):
        print(f"ERROR: transformation matrix not found: {matrix_path}")
        print("Run from_pixels_to_real_coords.py with --action GM first.")
        sys.exit(1)
    if not os.path.exists(tracks_path):
        print(f"ERROR: tracks not found: {tracks_path}")
        print("Run ekf_tracker_test.py first.")
        sys.exit(1)
    saving_grafic_path = os.path.join(base_dir, filename, 'results', filename + '_dynamic_intensity.png')
    os.makedirs(os.path.dirname(saving_grafic_path), exist_ok=True)
    
    print('***********************ОПРЕДЕЛЕНИЕ ИНТЕНСИВНОСТИ ДВИЖЕНИЯ*********************')
    matrix = read_matrix(matrix_path)
    matrix = np.array(matrix, dtype=np.float32)
    FPS, number_of_frames, pix_points, durationInMinutes = get_line_coords(args.video_path)
    pix_points = np.array(pix_points, dtype=np.float32)
    real_points = cv2.perspectiveTransform(pix_points[None, :, :], matrix)
    tracks = read_tracks_from_txt(tracks_path)
    counter = 0
    all_intensity = []
    distance = FPS * 60 #количество кадров в одной минуте
    for i in range(1, int(number_of_frames) + 1, distance):
        tracks_minute = []
        if i != 1 and i + distance < number_of_frames:
            tracks_minute = np.squeeze(split_1_min(i+(1*counter), tracks, FPS)).tolist()
            print(f'from {i+(1*counter)} to {i+(1*counter) + distance} frames')
        else:
            tracks_minute = np.squeeze(split_1_min(i, tracks, FPS)).tolist()
            print(f'from {i} to {i + distance} frames')
        print(f'треков за {counter} минуту: {len(tracks_minute)}')
        ANTS = counter_per_min(tracks_minute, real_points[0])
        print(f'За {counter + 1} минуту интенсивность составила {ANTS}')
        counter += 1
        all_intensity.append(ANTS)
        
    draw_intensity_graficks(all_intensity, args.csv_path, filename, saving_grafic_path)
    print(f'\nИнтенсивность движения на дороге составила {sum(all_intensity)} муравьев за {durationInMinutes} минут')
    '''
    all_crosses = 0
    for track in tracks:
        way = [side_of_point(point[0], point[1], real_points[0]) for point in track]
        short_way = replace(''.join(way), ['l', 'r'])
        all_crosses += len(short_way) - 1
    
    print(f'Интенсивность движения на дороге составила {all_crosses} муравьев за {durationInMinutes} минут')
    '''
    print('********************КОНЕЦ ОПРЕДЕЛЕНИЯ ИНТЕНСИВНОСТИ ДВИЖЕНИЯ******************')
