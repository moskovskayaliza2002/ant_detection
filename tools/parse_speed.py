import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from analysis.speed_in_area import choose_polygon
from analysis.mean_speed import count_mean_speed
import argparse

def find_files_with_extension(directory, extension = "_speed.xlsx"):
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(extension):
                speed_path = os.path.join(root, file)
                video_path = speed_path[:speed_path.rfind("/results")] + ".mp4"
                if not os.path.exists(video_path):
                    video_path = speed_path[:speed_path.rfind("/results")] + ".MOV"
                if os.path.exists(video_path):
                    print(f"video {video_path}")
                    choose_polygon(video_path)

def recalculation(directory, extension = "_tracks.txt"):
    count = 0
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(extension):
                track_path = os.path.join(root, file)
                print(f"Calculating {track_path}...")
                count += 1
                count_mean_speed(track_path)
    print(f"ВСЕГО ВИДЕОЗАПИСЕЙ {count}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir_path', nargs='?', default="/media/ubuntu/Новый том/ant_detection/compute_files/speed_analysis/", help="path to root", type=str)
    parser.add_argument('--action', nargs='?', default=1, help="1 for area 2 for recalculation", type=int)
    args = parser.parse_args()
    if args.action == 1:
        find_files_with_extension(args.dir_path)
    elif args.action == 2:
        recalculation(args.dir_path)
