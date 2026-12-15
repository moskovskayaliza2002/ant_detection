import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import argparse
import cv2
import pandas as pd
import math
import matplotlib.pyplot as plt
import openpyxl 
from openpyxl.styles import PatternFill
from collections import OrderedDict
from analysis.from_pixels_to_real_coords import read_matrix
import yaml
#https://www.codespeedy.com/how-to-add-color-to-excel-cells-using-python/ 
# для того чтобы цвета ячеек эксель менять
def add_colors(colors, track_path):
    path = get_pathes(track_path, 'E')
    wb = openpyxl.load_workbook(path)
    ws = wb['speed']
    for no, c in enumerate(colors):
        fill_cell = PatternFill(patternType='solid', fgColor=c)
        cell = 'B' + str(no + 2)
        ws[cell].fill = fill_cell
    wb.save(path)
    
def rgb_to_hex(r, g, b):
    return '{:02x}{:02x}{:02x}'.format(r, g, b).upper()

def read_tracks_from_txt(path):
    frames = []
    inds = []
    color = []
    tracks = []
    last_no = 0

    with open(path) as f:
        for i in f:
            dic = {}
            a = list(map(str, i[:-2].split(' ')))
            if (len(a) - 4) % 5 != 0 or len(a) == 0:
                pass
                #print(len(a) - 6)
            else:
                no = int(a[0])
                frame_ind = int(a[1])
                identifier = int(a[2])
                #r = int(a[3])
                #g = int(a[4])
                #b = int(a[5])
                #c = rgb_to_hex(r, g, b)
                c = a[3]
                a = np.array([float(x) for x in a[4:]]).reshape((-1, 5)).tolist()
                #dic[frame_ind] = a
                #tracks.append(dic)

                frames.append(frame_ind)
                inds.append(identifier)
                color.append(c)
                tracks.append(a)
            
    return [inds, frames, color, tracks]
 
 
def mean_speed_for_ant(traj, dt):
    all_speed = []
    if len(traj):
        first_p = traj[0]
        traj = traj[1:]
        len_of_traj = 0
        for point in traj:
            l = math.dist(first_p, point)
            len_of_traj += len_of_traj
            speed = l/dt
            all_speed.append(speed)
            first_p = point
        if len(all_speed) == 0:
            return [], 0
        else:
            return all_speed, sum(all_speed)/len(all_speed)
    #print(f"Скорость по особям: {sum(all_speed)/len(all_speed)}")
    else:
        return all_speed, 0

def plot_gist(d_mean_ants, d_mean_steps, d_ns_mean_ants, d_ns_mean_steps, path):
    lenth = max([len(d_mean_ants), len(d_mean_steps), len(d_ns_mean_ants), len(d_ns_mean_steps)])
    none_array = [None] * lenth
    #дополни массивы none тогда они будут одной длины, или попробуй список массивов
    data = [np.array(d_mean_ants), np.array(d_mean_steps), np.array(d_ns_mean_ants), np.array(d_ns_mean_steps)]
    fig, ax = plt.subplots()
    ax.set_title('Распределение скоростей')
    parts = ax.violinplot(
        data, showmeans=False, showmedians=False,
        showextrema=False)
    
    for pc in parts['bodies']:
        pc.set_facecolor('#D43F3A')
        pc.set_edgecolor('black')
        pc.set_alpha(1)
    
    #medians = np.percentile(data, [50], axis=1)
    medians = [np.percentile(d_mean_ants, [50]), np.percentile(d_mean_steps, [50]), np.percentile(d_ns_mean_ants, [50]), np.percentile(d_ns_mean_steps, [50])]

    ax.scatter([1, 2, 3, 4], medians, marker='o', color='white', s=30, zorder=3)
    
    labels = ['Ост./особи', 'Ост./шаги', 'Б.Ост/особи', 'Б.Ост/шаги']
    
    ax.xaxis.set_tick_params(direction='out')
    ax.xaxis.set_ticks_position('bottom')
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(labels)
    ax.set_xlim(0.25, len(labels) + 0.75)
    ax.set_xlabel('Sample name')
    plt.savefig(path)
    
    
def lenth_of_traj(traj):
    len_of_traj = 0
    if traj:
        first_p = traj[0]
        traj = traj[1:]
        for point in traj:
            l = math.dist(first_p, point)
            len_of_traj += l
            first_p = point
    return len_of_traj


def get_pathes(path, param):
    folder = path[:path.rfind('tmp')]
    name = path[path.rfind('/'):path.rfind('_')]
    if param == 'V':
        if os.path.exists(folder[:-1] + '.mp4'):
            return folder[:-1] + '.mp4'
        else:
            return folder[:-1] + '.MOV'
        #return folder + name + '.mp4'
    if param == 'C':
        return folder + name + '_speed.csv'
    if param == 'G':
        return folder + name + '_distrib.png'
    if param == 'E':
        return folder + 'results/' + name + '_speed.xlsx'
    if param == 'S':
        return folder + 'tmp/' + name + '_speed_plos.yml'
    if param == 'M':
        return folder + 'tmp/' + name + '_matrix.yml'
        #return folder + name + '_speed.xlsx'
        
def get_speed(p_1, p_2, dt):
    l = math.dist(p_1, p_2)
    speed = l/dt
    return speed

def read_polygon_points(yml_filename, matrix_path):
    with open(yml_filename) as f:
        yaml.add_representer(OrderedDict, lambda dumper, data: dumper.represent_mapping('tag:yaml.org,2002:map', data.items()))
        datas = list(yaml.safe_load_all(f))
        #datas = list(yaml.danger_load(f))
        coords = np.array([datas[0]['coordinates']], dtype='float32')
        if os.path.exists(matrix_path):
            matrix = read_matrix(matrix_path)
            matrix = np.array(matrix, dtype=np.float32)
        else:
            print("INFO: MATRIX NOT FOUND")
            matrix = np.eye(3, dtype=np.float32)
        tranf_to_real = cv2.perspectiveTransform(coords.reshape(-1, 1, 2), matrix)
        tranf_to_real = np.array(tranf_to_real.reshape((1, -1, 2)))
        #print(tranf_to_real[0].tolist())
        return tranf_to_real[0].tolist()

def is_point_in_polygon(point, polygon):
    """Checks if a point is inside a polygon."""
    from matplotlib.path import Path
    path = Path(polygon)
    return path.contains_point(point)

def count_mean_speed(track_path):
    # Read all trajectories
    with open(track_path, "r") as file:
        content = file.read()

    if not content:
        print("Файл пустой")
        return

    all_ants = read_tracks_from_txt(track_path)
    polygon_file = get_pathes(track_path, 'S')
    video_path = get_pathes(track_path, 'V')
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    print(f"FPS: {fps}")
    dt = 1 / fps

    d_mean_ants = []
    d_mean_steps = []
    d_ns_mean_ants = []
    d_ns_mean_steps = []
    mean_speed = []
    lenthes = []
    movement_lengths = []  # перемещения
    time_of_stops = []
    time_of_movement = []
    time_of_start = []

    v_min = 0.005

    # Load polygon points if the file exists
    polygon_points = None
    if polygon_file:
        try:
            polygon_points = read_polygon_points(polygon_file, get_pathes(track_path, 'M'))

        except Exception as e:
            print(polygon_file)
            print(f"Ошибка при чтении файла полигона: {e}")
            polygon_points = None

    for i in range(len(all_ants[0])):
        ind = all_ants[0][i]
        frame = all_ants[1][i]
        color = all_ants[2][i]
        track = all_ants[3][i]

        time_of_start.append(round(frame * dt, 1))
        curr_pts = []
        mean_ants = []
        speed = 0
        lenth = len(track)
        frames_dont_move = 0

        for num, tr in enumerate(track):
            curr_v = 0
            if num != 0:
                curr_v = get_speed([tr[0], tr[1]], [track[num-1][0], track[num-1][1]], dt)

            # Check if the current point is within the polygon or if no polygon is provided
            if (polygon_points is None) or is_point_in_polygon([tr[0], tr[1]], polygon_points):
                if curr_v > v_min:
                    speed += tr[3]
                    curr_pts.append([tr[0], tr[1]])
                else:
                    frames_dont_move += 1

                mean_ants.append([tr[0], tr[1]])  # For speed distribution with stops

        time_of_stops.append(frames_dont_move - 1)
        time_of_movement.append(len(track) - frames_dont_move + 1)

        ant_speeds, mean_ant_speed = mean_speed_for_ant(mean_ants, dt)
        lenthes.append(round(lenth_of_traj(mean_ants), 4))

        # Вычисляем перемещение
        if len(mean_ants) > 1:
            first_point = mean_ants[0]
            last_point = mean_ants[-1]
            movement_length = math.dist(first_point, last_point)
        else:
            movement_length = 0

        movement_lengths.append(round(movement_length, 4))

        ns_ant_speeds, ns_mean_ant_speed = mean_speed_for_ant(curr_pts, dt)

        d_ns_mean_ants.append(round(ns_mean_ant_speed, 4))
        d_mean_ants.append(round(mean_ant_speed, 4))

        d_mean_steps += ant_speeds
        d_ns_mean_steps += ns_ant_speeds

        if speed != 0:
            mean_speed.append(speed / lenth)

    time_of_stops = (round(x * dt, 4) for x in time_of_stops)
    time_of_movement = (round(x * dt, 4) for x in time_of_movement)

    df = pd.DataFrame({
        'Муравей': all_ants[0],
        'Цвет': all_ants[2],
        'Время начала отслеживания (с)': time_of_start,
        'Длина пути (м)': lenthes,
        'Длина перемещения (м)': movement_lengths,
        'Время остановок (с)': time_of_stops,
        'Время пути (с)': time_of_movement,
        'Средняя скорость с остановками (м/c)': d_mean_ants,
        'Средняя скорость без остановок (м/c)': d_ns_mean_ants
    })

    df['Средняя скорость перемещения (м/c)'] = np.where(df['Время пути (с)'] > 0, df['Длина перемещения (м)'] / df['Время пути (с)'], np.nan) # Если время пути равно 0, ставим NaN

    sort_df = df.sort_values(by='Муравей')
    filtered_df = sort_df[sort_df['Длина пути (м)'] > 0]
    save_path = get_pathes(track_path, 'E')
    filtered_df.to_excel(save_path, sheet_name="speed", index=False)

    add_colors(filtered_df['Цвет'].to_list(), track_path)

    print(f"Средняя скорость по дистанции: {sum(d_ns_mean_ants) / len(d_ns_mean_ants)} м/c")


if __name__ == '__main__':
    # Нужно реализровать вывод таблицы: для каждого трека: длина пути, время остановок, время пути, средняя скорость без остановок, средняя скорость с остановками.
    parser = argparse.ArgumentParser()
    parser.add_argument('--tracks_path', nargs='?', default="/home/ubuntu/ant_detection/problems/full_video/18.08.20_Fp2_плос2_tracks.txt", help="Specify yaml track path", type=str)
    args = parser.parse_args()
    
    print('**********************НАЧАЛО ОПРЕДЕЛЕНИЯ СРЕДНИХ СКОРОСТЕЙ********************')
    count_mean_speed(args.tracks_path)
    print('***********************КОНЕЦ ОПРЕДЕЛЕНИЯ СРЕДНИХ СКОРОСТЕЙ********************')
