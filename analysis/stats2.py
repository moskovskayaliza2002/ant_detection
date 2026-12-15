import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from analysis.mean_speed import read_tracks_from_txt, get_speed
import argparse
import cv2
import scipy
import numpy as np
import csv
import pandas as pd

'''
Сколько нужно кадров чтобы точно считать скорости/интенсивность
'''

def n_samples_required(population, q = 0.95, E = 0.5):
    t = scipy.stats.t.ppf(q=q,df=population.shape[0]-1)
    s = np.std(population)
    #print(f"Стандартное отклонение скоростей: {s:.2f} м/с")
    n = np.power(t * s / E, 2)
    return s, int(n)


def get_all_speed(track_path):
    #Все траектории
    folder = track_path[:track_path.rfind('tmp')]
    video_path = folder[:-1] + '.mp4'
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    dt = 1/round(float(fps))
    speeds = []
    with open(track_path, "r") as file:
        content = file.read()
    if not content:
        print("Файл пустой")
    else:
        all_ants = read_tracks_from_txt(track_path)
        v_min = 0.005
        for i in range(len(all_ants[0])):
            ind = all_ants[0][i]
            track = all_ants[3][i]
            curr_pts = []
            one_track_speed = []
            for num, tr in enumerate(track):
                curr_v = 0
                if num != 0:
                    curr_v = get_speed([tr[0], tr[1]], [track[num-1][0], track[num-1][1]], dt)
                    if curr_v > v_min:
                        one_track_speed.append(curr_v)
                        curr_pts.append([tr[0], tr[1]])
            one_track_speed.insert(0, ind)
            speeds.append(one_track_speed)
    return speeds


def count_speed_stats(path, E = 0.018, q = 0.95):
    print("*************************СРЕДНЯЯ СКОРОСТЬ*************************")
    print(f"Точность: {E}, доверительный уровень: {q}")
    num_of_less = 0
    speeds = get_all_speed(path)
    desired_accuracy = E
    confidence_level = q
    new = []
    for i, sp in enumerate(speeds):
        std, required_frames = n_samples_required(np.array(sp[1:]), q=confidence_level, E=desired_accuracy)
        #print(f"Для расчета средней путевой скорости с точностью {desired_accuracy} м/с и доверительным уровнем {confidence_level * 100}% требуется {required_frames} кадров. Реально кадров: {len(sp[1:])}")
        if required_frames < len(sp[1:]):
            num_of_less += 1
        sp.append(std)
        sp.append(required_frames)
        #print("**********************************************************")
        new.append(sp)
    df = pd.DataFrame(new)
    folder = path[:path.rfind('tmp')]
    name = path[path.rfind('/'):path.rfind('_')]
    output_name_path = folder + 'tmp/' + name + '_stat.xlsx'
    df.to_excel(output_name_path, index=False, header=False)
    print(f"требуется больше кадров: {len(speeds) - num_of_less}\nтребуется меньше кадров: {num_of_less}")

def count_intensity_stats(E=0.06, q=0.99):
    print("*************************ИНТЕНСИВНОСТЬ ДВИЖЕНИЯ*************************")
    print(f"Точность: {E}, доверительный уровень: {q}")

    num_of_less = 0
    intensities = [[1, 2, 1, 0, 2, 2, 0, 0, 12, 12, 7, 2, 2, 1, 3, 5, 1, 0, 0, 0, 0, 1], [9, 2, 7, 11, 7, 6, 7, 4, 7, 7, 0]]  # список интенсивностей за каждую минуту
    desired_accuracy = E
    confidence_level = q
    new = []

    for i, intensity in enumerate(intensities):
        intensity_array = np.array(intensity)
        std, required_minutes = n_samples_required(intensity_array, q=confidence_level, E=round(desired_accuracy * sum(intensity_array)))

        if required_minutes < len(intensity_array):
            num_of_less += 1

    print(f"требуется больше минут: {len(intensities) - num_of_less}\nтребуется меньше минут: {num_of_less}")

def count_density_stats(E=0.06, q=0.99):
    print("*************************ПЛОТНОСТЬ*************************")
    print(f"Точность: {E}, доверительный уровень: {q}")

    num_of_less = 0
    densities = [[9, 1, 6, 9, 15, 4, 0, 5, 10, 6, 1], [1, 2, 2, 0, 2, 1, 0, 0, 12, 13, 7, 2, 3, 3, 3, 1, 0, 0, 1, 0, 0, 1]]  # список плотностей за каждую минуту
    desired_accuracy = E
    confidence_level = q
    new = []

    for i, density in enumerate(densities):
        density_array = np.array(density)
        std, required_minutes = n_samples_required(density_array, q=confidence_level, E=round(desired_accuracy * sum(density_array)))

        if required_minutes < len(density_array):
            num_of_less += 1

    print(f"требуется больше минут: {len(densities) - num_of_less}\nтребуется меньше минут: {num_of_less}")

def counter_per_track(track, line):
    #Функция, считающая количество пересечений в минуте
    all_crosses = 0
    if type(track[0]) == float:
        pass
    else:
        way = [side_of_point(point[0], point[1], line) for point in track]
        while 'o' in way:
            way.remove('o')
        short_way = replace(''.join(way), ['l', 'r'])
        all_crosses += len(short_way) - 1
    return all_crosses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--tracks_path', nargs='?', default="/home/ubuntu/yolo/problems/full_video/18.08.20_Fp2_плос2/tmp/18.08.20_Fp2_плос2_tracks.txt", help="Specify yaml track path", type=str)
    args = parser.parse_args()
    count_speed_stats(args.tracks_path)
    count_intensity_stats()
    count_density_stats()
