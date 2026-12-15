import cv2
import pandas as pd
from datetime import datetime
import argparse
import os
import shutil
import glob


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


def find_matching_frame(excel_path):
    df = pd.read_excel(excel_path)
    num_rows = df.shape[0]
    printProgressBar(0, num_rows, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
    for index, row in df.iterrows():
        video_path = row['video_path']
        if not "FILE0003.MOV" in video_path:
            #print(row['image_path'], row['video_path'])
            image = cv2.imread(row['image_path'])
            cap = cv2.VideoCapture(row['video_path'])
            start_video = row['start_video']
            first_frame = (time_diff(start_video, row['start_time']) - 3) * 30
            #print(first_frame)
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)

            #best_frame = None
            best_match_score = 0
            best_num_frame = 0
            #end_frame = first_frame + 30 * 2

            for i in range(6 * 30):
                ret, frame = cap.read()
                if ret:
                    match_score = compare_images(image, frame)

                    if match_score > best_match_score:
                        best_match_score = match_score
                        #best_frame = frame
                        best_num_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
            df.at[index, 'num_frame'] = best_num_frame
            cap.release()

        printProgressBar(index + 1, num_rows, prefix = 'Progress:', suffix = 'of frames processed', length = 50)
        #df.at[index, 'num_frame'] = best_num_frame

    df.to_excel(excel_path, index=False)

def compare_images(image1, image2):
    gray_image1 = cv2.cvtColor(cv2.resize(image1, (50, 50)) , cv2.COLOR_BGR2GRAY)
    gray_image2 = cv2.cvtColor(cv2.resize(image2, (50, 50)), cv2.COLOR_BGR2GRAY)
    result = cv2.matchTemplate(gray_image1, gray_image2, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    return max_val

def time_diff(time_str1, time_str2):
    time_format = "%H:%M:%S"
    time1 = datetime.strptime(time_str1, time_format)
    time2 = datetime.strptime(time_str2, time_format)

    time_diff = time2 - time1

    time_diff_seconds = time_diff.total_seconds()

    return time_diff_seconds

def create_data_by_compare(orig_root, new_root, excel_path):
    df = pd.read_excel(excel_path)
    train_image_path = new_root + "images/train/"
    val_image_path = new_root + "images/val/"
    train_label_path = new_root + "labels/train/"
    val_label_path = new_root + "labels/val/"
    if os.path.exists(new_root):
        shutil.rmtree(new_root)
    for path in [new_root, train_image_path, val_image_path, train_label_path, val_label_path]:
        if not os.path.exists(path):
            os.makedirs(path)

    for index, row in df.iterrows():
        frame_num = row['num_frame']
        if int(frame_num) != 0:
            image_path = row['image_path']
            num = image_path[image_path.rfind("/") + 1: image_path.rfind(".")]
            frame_num = row['num_frame']
            video_path = row['video_path']
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num-1)
            ret, frame = cap.read()
            if ret:
                if "val" in image_path:
                    cv2.imwrite(val_image_path + f"{num}-{frame_num}.png", frame)
                    shutil.copyfile(orig_root + f"labels/val/{num}.txt", val_label_path + f"{num}-{frame_num}.txt")
                elif "train" in image_path:
                    cv2.imwrite(train_image_path + f"{num}-{frame_num}.png", frame)
                    shutil.copyfile(orig_root + f"labels/train/{num}.txt", train_label_path + f"{num}-{frame_num}.txt")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--orig_root', nargs='?', default="", help="Specify the path to the folder, where are stored datset with images", type=str)
    parser.add_argument('--new_root', nargs='?', default="", help="Specify the path to the folder, where will be stored images with frames number", type=str)
    parser.add_argument('--excel_path', nargs='?', default="", help="Specify the path to the excel file", type=str)

    args = parser.parse_args()

    find_matching_frame(args.excel_path)
    print("-----found frame numbers-----")
    create_data_by_compare(args.orig_root, args.new_root, args.excel_path)
    print(f"-----create images data at {args.new_root}-----")
