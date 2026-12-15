import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import yaml
import argparse
#from universal_RCNN_test import read_yaml
import matplotlib.pyplot as plt
from tools.cli import str2bool
import numpy as np
from tracking.ekf import multiEKF, set_velocity_reference, reset_ant_identifier, set_ant_size
#from ekf_linear_sum_assignment import multiEKF
import matplotlib.image as mpimg
import cv2
import shutil
import time
import gc
from analysis.from_pixels_to_real_coords import read_matrix
import math
from filterpy.common import Q_continuous_white_noise
from collections import OrderedDict
from analysis.from_pixels_to_real_coords import read_yaml, FrameReader, read_file_header

ARROW_LEN = 50
D_ANT_COLOR = 'w'
D_ANT_SYM = 'o'
MEKF = None
#R_diag = np.array([1.22, 1.75, 0.39])
#R_diag = np.array([0.0028, 0.0014, 0.31]) #angle = 0.6257
#R_diag = np.array([0.016, 0.012, 0.31]) #angle = 0.6257
#R_diag = np.array([1.96, 2.15, 0.38]) #yolo in pixels
R_diag = np.array([0.0917, 0.0592, 0.83]) #yolo in meters
l = 0.00001


#Модель “кусочного” белого шума
'''
Q = np.array([[0.001, 0, 0, 0.03, 0],
              [0.001, 0.001, 0, 0.03, 0],
              [0, 0, 0, 0, 0],
              [0.03, 0.03, 0, 1, 0],
              [0, 0, 0, 0, 0]])
'''

#TODO:Модель непрерывного белого шума
'''
Q = np.array([[0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0]])
'''

#Подобранная экспериментально

Q = np.array([[0.09, 0, 0, 0, 0],
              [0, 0.09, 0, 0, 0],
              [0, 0, 0.01, 0, 0],
              [0, 0, 0, 0.006, 0],
              [0, 0, 0, 0, 0.002]])
'''
Q = np.array([[10, 0, 0, 0, 0],
              [0, 10, 0, 0, 0],
              [0, 0, 10, 0, 0],
              [0, 0, 0, 7, 0],
              [0, 0, 0, 0, 7]])
'''
#Q_diag = np.array([l, l, l, l, l])
dt = 0.1
# коэфф для евклидова
#mh = 75
#коэфф для махалонобиса
#mh = 0.05
#коэфф для временного порога
mh = 2.5
P_limit = np.inf

def change_global_var(model_name, type_of_background):
    global R_diag
    global Q
    global dt
    global mh
    if model_name == "yolo":
        R_diag = np.array([0.0917, 0.0592, 0.83])
        Q = np.array([[0.09, 0, 0, 0, 0],
              [0, 0.09, 0, 0, 0],
              [0, 0, 0.01, 0, 0],
              [0, 0, 0, 0.006, 0],
              [0, 0, 0, 0, 0.002]])
        dt = 0.1
        mh = 1.5

    elif model_name == "resnet":
        R_diag = np.array([0.0028, 0.0014, 0.62])
        Q = np.array([[0.002, 0, 0, 0, 0],
              [0, 0.002, 0, 0, 0],
              [0, 0, 0.1, 0, 0],
              [0, 0, 0, 0.0001, 0],
              [0, 0, 0, 0, 0.0001]])
        dt = 0.1
        mh = 1.7

    if type_of_background == "natural":
        mh = 1.5
    else:
        mh = 1.7

#read data from yolo7 detector
'''
def read_txt(path):
    data = []
    name, fps, weight, height = 0, 0, 0, 0
    bb_one_frame, bs_one_frame, kp_one_frame = [], [], []
    last_frame = 1
    num_lines = 0
    with open(path, 'r') as f:
        num_lines = sum(1 for line in f)
    print(f"lines {num_lines}")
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
                if last_frame != frame:
                    data.append(OrderedDict({'frame': last_frame, 'bboxes': bb_one_frame, 'bboxes_scores': bs_one_frame, 'keypoints': kp_one_frame}))
                    bb_one_frame, bs_one_frame, kp_one_frame = [], [], []
                    last_frame = frame
                num_ants = (len(l) - 1) // 9
                bbox = list(map(int, l[1:num_ants * 4 + 1]))
                bbox_scores = list(map(float, l[num_ants * 4 + 1: num_ants * 5 + 1]))
                kps = list(map(int, l[num_ants * 5 + 1:]))
                bb_one_frame.append(bbox)
                bs_one_frame.append(bbox_scores[0])
                kp_one_frame.append([[kps[0], kps[1]],[kps[2], kps[3]]])
                if i == num_lines - 1:
                    data.append(OrderedDict({'frame': frame, 'bboxes': bb_one_frame, 'bboxes_scores': bs_one_frame, 'keypoints': kp_one_frame}))
    d = OrderedDict({'name': name, 'FPS': fps, 'weight': weight, 'height': height, 'frames': data})
    return d
'''
def read_txt(path):
    data = []
    name, fps, weight, height = 0, 0, 0, 0
    bb_one_frame, bs_one_frame, kp_one_frame = [], [], []
    last_frame = 1
    num_lines = 0
    with open(path, 'r') as f:
        num_lines = sum(1 for line in f)
    print(f"lines {num_lines}")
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
                if last_frame != frame:
                    data.append(OrderedDict({'frame': last_frame, 'bboxes': bb_one_frame, 'bboxes_scores': bs_one_frame, 'keypoints': kp_one_frame}))
                    bb_one_frame, bs_one_frame, kp_one_frame = [], [], []
                    last_frame = frame
                #num_ants = (len(l) - 1) // 9
                if len(l) > 1:
                    bbox = list(map(int, l[1:4 + 1]))
                    bbox_score = float(l[5])
                    kps = list(map(int, l[6:]))
                else:
                    bbox = [0, 0, 0, 0]
                    bbox_scores = 0.0
                    kps = [0, 0, 0, 0]
                bb_one_frame.append(bbox)
                bs_one_frame.append(bbox_score)
                kp_one_frame.append([[kps[0], kps[1]],[kps[2], kps[3]]])
                if i == num_lines - 1:
                    data.append(OrderedDict({'frame': frame, 'bboxes': bb_one_frame, 'bboxes_scores': bs_one_frame, 'keypoints': kp_one_frame}))
    d = OrderedDict({'name': name, 'FPS': fps, 'weight': weight, 'height': height, 'frames': data})
    return d

# Print iterations progress
def printProgressBar (iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '#', printEnd = "\r"):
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
        print()

# Функция обработки фрейма, для сохранения
def proceed_frame_cv2(frame, frame_v, W, H, dt, inv_matrix, check_status, ANT_SCORE_MIN, model_name):
    global MEKF
    ants = get_ants(ANT_SCORE_MIN, frame, dt)
    image = plot_ants_cv2(frame_v, ants)
    if MEKF is None:
        MEKF = multiEKF(ants, R_diag, Q, dt, mh, P_limit, W, H, int(frame['frame']), inv_matrix, check_status, model_name)
    else:
        MEKF.proceed(ants, dt, int(frame['frame']))
    #print("Траекторий построилось: ", len(MEKF.EKFS))
    image = MEKF.draw_tracks_cv2(image)
    return image


# Функция обработки фрейма, c визуализацией
def proceed_frame(frame, W, H, ax, dt, ANT_SCORE_MIN):
    global MEKF
    ants = get_ants(ANT_SCORE_MIN, frame, dt)
    #commit for no vis
    plot_ants(ax, ants, H, dt, ANT_SCORE_MIN)

    if MEKF is None:
        MEKF = multiEKF(ants, R_diag,  Q, dt, mh, P_limit, W, H, int(frame['frame']), None, None)
    else:
        MEKF.proceed(ants, dt, int(frame['frame']))
    #commit for no vis (2)
    MEKF.draw_tracks(H, ax, 'r')
    MEKF.draw_speed(ax)

# Функция обработки фрейма, без визуализации
def proceed_frame_nv(frame, W, H, dt, ANT_SCORE_MIN, model_name):
    global MEKF
    ants = get_ants(ANT_SCORE_MIN, frame, dt)
    if MEKF is None:
        MEKF = multiEKF(ants, R_diag,  Q, dt, mh, P_limit, W, H, int(frame['frame']), None, None, model_name)
    else:
        MEKF.proceed(ants, dt, int(frame['frame']))

def get_ants(ANT_SCORE_MIN, frame, dt):
    ants = []
    delta_t = dt
    '''
    for kp, score in zip(frame['keypoints'], frame['bboxes_scores']):
        if score < ANT_SCORE_MIN:
            continue
        cx = (kp[0][0] + kp[1][0])/2 # TODO use box center instead
        cy = (kp[0][1] + kp[1][1])/2
        a = np.arctan2(kp[1][1]-kp[0][1], kp[1][0]-kp[0][0])
        ant = [score, cx, cy, a, 0, 0]
        ants.append(ant)
    return np.array(ants)
    '''
    #print(f"frame num {frame['frame']}")
    for bb, kp, score in zip(frame['bboxes'], frame['keypoints'], frame['bboxes_scores']):
        if score < ANT_SCORE_MIN:
            continue
        cx = (bb[0] + bb[2])/2
        cy = (bb[1] + bb[3])/2
        a = np.arctan2(kp[1][1]-kp[0][1], kp[1][0]-kp[0][0])
        ant = [score, cx, cy, a, 0, 0]
        ants.append(ant)
    return np.array(ants)

'''
ants - [[p, x, y, a]]
'''
def plot_ants(ax, ants, H, dt, ANT_SCORE_MIN, color = D_ANT_COLOR):
    ants = get_ants(ANT_SCORE_MIN, frame, dt)
    for i in range(ants.shape[0]):
        ax.plot(ants[i,1], ants[i,2], color+D_ANT_SYM, alpha = ants[i,0])


def plot_ants_cv2(frame, ants, color = D_ANT_COLOR):
    image = frame
    for i in range(ants.shape[0]):
        image = cv2.circle(image, (int(ants[i, 1]), int(ants[i, 2])), radius=5, color=(255,255,255), thickness=-1)
    return image


def normalize_2d(matrix):
    norm = np.linalg.norm(matrix)
    matrix = matrix/norm  # normalized matrix
    return matrix

def quartile_filter(arr):
    new_mask = np.array([])
    for i, ar in enumerate(arr):
        Q1 = np.percentile(ar, 25)
        Q3 = np.percentile(ar, 75)
        IQR = Q3 - Q1
        upper_limit = Q3 + 1.5 * IQR
        lower_limit = Q1 - 1.5 * IQR
        a = np.where((ar > upper_limit) | (ar < lower_limit), None, ar)
        new_mask = np.append(new_mask, a)
    new_mask = np.asarray(new_mask).reshape(5, -1)
    withot_outliers = []
    for j in range(new_mask[0].shape[0]):
        if new_mask[0][j] != None and new_mask[1][j] != None and new_mask[2][j] != None and new_mask[3][j] != None and new_mask[4][j] != None:
            withot_outliers.append([new_mask[0][j], new_mask[1][j], new_mask[2][j], new_mask[3][j], new_mask[4][j]])

    withot_outliers = np.asarray(withot_outliers, dtype=np.float64)
    return withot_outliers.T


def plot_gist(d_mean_ants, d_mean_steps, d_ns_mean_ants, d_ns_mean_steps, path):
    lenth = max([len(d_mean_ants), len(d_mean_steps), len(d_ns_mean_ants), len(d_ns_mean_steps)])
    none_array = [None] * lenth
    #дополни массивы none тогда они будут одной длины, или попробуй список массивов
    data = [d_mean_ants, d_mean_steps, d_ns_mean_ants, d_ns_mean_steps]
    fig, ax = plt.subplots()
    ax.set_title('Распределение скоростей')
    parts = ax.violinplot(
        data, showmeans=False, showmedians=False,
        showextrema=False)

    for pc in parts['bodies']:
        pc.set_facecolor('#D43F3A')
        pc.set_edgecolor('black')
        pc.set_alpha(1)

    medians = np.percentile(data, [50], axis=1)

    ax.scatter([1, 2, 3, 4], medians, marker='o', color='white', s=30, zorder=3)

    labels = ['Ост./особи', 'Ост./шаги', 'Б.Ост/особи', 'Б.Ост/шаги']

    ax.xaxis.set_tick_params(direction='out')
    ax.xaxis.set_ticks_position('bottom')
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(labels)
    ax.set_xlim(0.25, len(labels) + 0.75)
    ax.set_xlabel('Sample name')
    plt.savefig(path)

def lenth_of_traj(traj, dt):
    first_p = traj[0]
    traj = traj[1:]
    all_speed = []
    for point in traj:
        l = math.dist(first_p, point)
        speed = l/dt
        all_speed.append(speed)
        first_p = point
    return all_speed, sum(all_speed)/len(all_speed)

def _first_frames(yaml_path, ant_data, max_frames=40):
    """Return the first frames of the detection file (for the speed estimate)."""
    if ant_data is not None:
        return ant_data['frames'][:max_frames]
    frames = []
    reader = FrameReader(yaml_path)
    try:
        for frame in reader.read_next_frame_block():
            frames.append(frame)
            if len(frames) >= max_frames:
                break
    finally:
        reader.close()
    return frames


def estimate_ant_size(frames):
    """Median diagonal of the detected boxes — the typical size of an ant."""
    sizes = []
    for frame in frames:
        for box in frame['bboxes']:
            sizes.append(math.hypot(box[2] - box[0], box[3] - box[1]))
    if not sizes:
        return None
    return float(np.median(sizes))


def estimate_velocity_reference(frames, dt, max_frames=40):
    """Typical displacement of an ant between frames, in units per second.

    The tracker parameters (R, Q, V0) are tuned for metres.  When a video has no
    perspective calibration, the coordinates stay in pixels; the default
    reference speed of a few millimetres per second is then thousands of times
    smaller than one pixel and the association gate rejects every neighbour, so
    no track can ever be confirmed.  The typical displacement measured here is
    used instead of V0, which makes the tracker work in any coordinate units.

    Consecutive frames are matched with the Hungarian algorithm: with several
    ants in the frame the nearest neighbour is often a different ant, which
    would overestimate the speed and make the association gate too wide.
    """
    try:
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
    except Exception:  # pragma: no cover - scipy is a project dependency
        linear_sum_assignment = None

    previous = None
    distances = []
    for index, frame in enumerate(frames):
        centers = np.array([[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in frame['bboxes']])
        if previous is not None and len(centers) and len(previous):
            if linear_sum_assignment is not None:
                matrix = cdist(centers, previous)
                rows, columns = linear_sum_assignment(matrix)
                distances.extend(matrix[rows, columns].tolist())
            else:
                for x, y in centers:
                    distances.append(min(math.hypot(x - px, y - py) for px, py in previous))
        previous = centers
        if index >= max_frames:
            break
    if not distances:
        return None
    return max(float(np.median(distances)) / dt, 1e-6)


def proseed_tracking(yaml_path, video_path, min_score, visualisation, check_status, model_name, type_of_background = "polygon", stop = False, progress_callback = None):
    global MEKF
    # The GUI runs several tasks in one process, so the tracker of the previous
    # video must not leak into the next one: without this reset the new video
    # continued the old trajectories (two tracks per ant in the rendered video).
    MEKF = None
    reset_ant_identifier()
    # Paths may come with backslashes (Windows), while the name splitting below
    # relies on forward slashes.
    video_path = str(video_path).replace('\\', '/')
    yaml_path = str(yaml_path).replace('\\', '/')
    change_global_var(model_name, type_of_background)
    if not stop:
        print('*****************************ПОСТРОЕНИЕ ТРАЕКТОРИЙ****************************')
        # Старт времени отсчета
        sec_start = time.time()
        struct_start = time.localtime(sec_start)
        start_time = time.strftime('%d.%m.%Y %H:%M', struct_start)
        # Пути сохранения и считывания
        name = video_path[video_path.rfind('/'):video_path.rfind('.')]

        save_dir = video_path[:video_path.rfind('/')] + name
        save_tmp_dir = save_dir + '/tmp'
        save_results_dir = save_dir + '/results'

        os.makedirs(save_tmp_dir, exist_ok=True)
        os.makedirs(save_results_dir, exist_ok=True)
        tracks_save_path = save_tmp_dir + name + '_tracks.txt'
        path_to_matrix = save_tmp_dir + name + "_matrix.yml"
        #tracks_save_path = video_path[:video_path.rfind('/')] + name + '_tracks' + '.txt'
        #path_to_matrix = video_path[:video_path.rfind('/')] + name + "_matrix.yml"
        print(f"INFO: matrix read at {path_to_matrix}")
        print(f"INFO: tracks saving path: {tracks_save_path}")
        if os.path.exists(path_to_matrix):
            # Если есть матрица преобразования - считать
            matrix = read_matrix(path_to_matrix)
            matrix = np.array(matrix, dtype=np.float32)
        else:
            matrix = np.eye(3, dtype=np.float32)
        inv_matrix = np.linalg.inv(matrix)
        if yaml_path[-3:] == 'txt':
            print(f"INFO: Loading data from {yaml_path}...")
            print("ЧИТАЮ TXT")
            ANT_DATA = read_txt(yaml_path)
            dt = 1/round(float(ANT_DATA['FPS']))
        else:
            header = read_file_header(yaml_path)
            print(header)
            dt = 1/round(float(header['FPS']))
            #ANT_DATA = read_yaml(yaml_path)
            #print(ANT_DATA['frames'])
            '''
            ANT_DATA = {'frames': []}
            for metadata, chunk in read_yaml_with_metadata_and_chunks(yaml_path):
                ANT_DATA['frames'].extend(chunk)  # Добавляем считанные данные в общий список
                # Обновляем метаданные
                ANT_DATA.update(metadata)
            '''
        # The tracker is tuned for metres: without a perspective calibration the
        # reference speed must be measured in pixels, otherwise nothing is tracked.
        first_frames = _first_frames(yaml_path, ANT_DATA if yaml_path[-3:] == 'txt' else None)
        set_ant_size(estimate_ant_size(first_frames))
        if np.allclose(matrix, np.eye(3)):
            reference_speed = estimate_velocity_reference(first_frames, dt)
            set_velocity_reference(reference_speed)
            if reference_speed is not None:
                print(f"INFO: no perspective calibration, reference speed = {reference_speed:.2f} units/s")
        else:
            set_velocity_reference(None)

        print(f"INFO: Loading video {video_path}...")
        cap = cv2.VideoCapture(video_path)
        while not cap.isOpened():
            cap = cv2.VideoCapture(video_path)
            cv2.waitKey(1000)
            print("Openning the file...")

        maxim_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = 1
        ax = None
        #new_filename = video_path[:video_path.rfind('/')] + name + '_real_tracks' + '.mp4'
        while not stop:
            new_filename = save_results_dir +  name + '_real_tracks.mp4'
            printProgressBar(0, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
            if visualisation:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fps = cap.get(cv2.CAP_PROP_FPS)
                w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                size = (int(w), int(h))
                out = cv2.VideoWriter(new_filename, fourcc, fps, size, True)
                if yaml_path[-3:] == 'txt':
                    for count, frame in enumerate(ANT_DATA['frames']):
                        printProgressBar(count, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
                        if progress_callback is not None:
                            progress_callback(count + 1, maxim_frames)
                        ret, frame_v = cap.read()
                        pred_im = proceed_frame_cv2(frame, frame_v, w, h, dt, inv_matrix, check_status, min_score, model_name)
                        out.write(pred_im)
                else:
                    printProgressBar(count, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
                    '''
                    print(len(ANT_DATA['frames']))
                    for count, frame in enumerate(ANT_DATA['frames']):
                        ret, frame_v = cap.read()
                        if ret:
                            pred_im = proceed_frame_cv2(frame, frame_v, w, h, dt, inv_matrix, check_status, min_score, model_name)
                            out.write(pred_im)
                        else:
                            print("ошибка чтения кадра")
                    '''
                    frame_reader = FrameReader(yaml_path)
                    try:
                        for frame in frame_reader.read_next_frame_block():
                            ret, frame_v = cap.read()
                            pred_im = proceed_frame_cv2(frame, frame_v, w, h, dt, inv_matrix, check_status, min_score, model_name)
                            out.write(pred_im)
                            printProgressBar(count, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
                            count += 1
                            if progress_callback is not None:
                                progress_callback(count, maxim_frames)
                    finally:
                        frame_reader.close()

                out.release()
                cap.release()
                del cap
                break
            else:
                # Detections may be stored either in the .txt dump or in the .yml
                # file produced by from_pixels_to_real_coords.py.
                if yaml_path[-3:] == 'txt':
                    frame_width, frame_height = ANT_DATA['weight'], ANT_DATA['height']
                    frames_iter = ANT_DATA['frames']
                    frame_reader = None
                else:
                    header = read_file_header(yaml_path)
                    frame_width = int(header.get('weight', 0))
                    frame_height = int(header.get('height', 0))
                    frame_reader = FrameReader(yaml_path)
                    frames_iter = frame_reader.read_next_frame_block()
                try:
                    for count, frame in enumerate(frames_iter):
                        printProgressBar(count, maxim_frames, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
                        proceed_frame_nv(frame, frame_width, frame_height, dt, min_score, model_name)
                        if progress_callback is not None:
                            progress_callback(count + 1, maxim_frames)
                finally:
                    if frame_reader is not None:
                        frame_reader.close()
                break

        #del ANT_DATA
        gc.collect()
        print('')
        if MEKF != None:
            print("INFO: Запись треков")
            MEKF.write_tracks(tracks_save_path)
        else:
            print("INFO: Не было построено ни одной траектории")

        sec_finish = time.time()
        struct_finish = time.localtime(sec_finish)
        finish_time = time.strftime('%d.%m.%Y %H:%M', struct_finish)
        print(f'Started {start_time} Finished {finish_time}')
        print('**************************КОНЕЦ ПОСТРОЕНИЯ ТРАЕКТОРИЙ*************************')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--yaml_path', nargs='?', default='', help="Full path to yaml-file with ant data", type=str)
    parser.add_argument('--video_path', nargs='?', default='', help="Full path to video file", type=str)
    parser.add_argument('--min_score', nargs='?', default=0.8, help="the minimum value to consider that it is an ant", type=float)
    parser.add_argument('--visualisation', nargs='?', default=True, help="Make visualization or file with tracks only", type=str2bool)
    parser.add_argument('--check_status', nargs='?', default=False, help="if True, will draw only green and read tracks, else with enuque color", type=str2bool)
    parser.add_argument('--model_name', nargs='?', default="yolo", help="yolo or resnet", type=str)
    parser.add_argument('--type_of_background', nargs='?', default="polygon", help="natural or polygon", type=str)

    args = parser.parse_args()

    ANT_SCORE_MIN = args.min_score
    proseed_tracking(args.yaml_path, args.video_path, args.min_score, args.visualisation, args.check_status, args.model_name, args.type_of_background)
