import sys

from ultralytics import YOLO
import torch
import cv2
import numpy as np
import time

def detect(image, model_path, conf_thresh, iou_thresh, device = None):
    if device == None:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = YOLO(model_path)
    results = model.predict(image, conf=conf_thresh, iou=iou_thresh, device=device, verbose=False)
    boxes = results[0].boxes.cpu().numpy()
    keypoints = results[0].keypoints.cpu().numpy()
    bb, kp, sc = [], [], []
    for i in range(len(boxes)):
        if len(boxes[i]) > 0:
            b = np.array(boxes[i].xyxy[0].astype(int))
            k = np.array(keypoints[i].xy[0].astype(int))
            c = np.array(boxes[i].conf[0])
            bb.append(b)
            kp.append(k)
            sc.append(c)
    bb = np.array(bb)
    kp = np.array(kp)
    sc = np.array(sc)
    d = {'bboxes': bb, 'keypoints': kp, 'scores': sc}
    return d


def visualize(image, predictions, show_flag=False):
    keypoints_classes_ids2names = {0: 'A', 1: 'H'}
    pred = image.copy()
    for idx, bbox in enumerate(predictions['bboxes']):
        start_point = (bbox[0], bbox[1])
        end_point = (bbox[2], bbox[3])
        pred = cv2.rectangle(pred.copy(), start_point, end_point, (0,0,255), 2)
        org = (bbox[0] - 3, bbox[1] - 3)
        pred = cv2.putText(pred.copy(), str(round(predictions['scores'][idx], 2)), org , cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
    for kps in predictions['keypoints']:
        for idx, kp in enumerate(kps):
            overlay = pred.copy()
            overlay = cv2.circle(overlay, tuple(kp), 2, (0,0,255), 10)
            alpha = 0.5
            pred = cv2.addWeighted(overlay, alpha, pred, 1 - alpha, 0)
            pred = cv2.putText(pred.copy(), " " + keypoints_classes_ids2names[idx], tuple(kp), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
    if show_flag:
        cv2.imshow("prediction", pred)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return pred


if __name__ == '__main__':
    # python detection/yolo/detect_single_image.py [image] [weights]
    image_path = sys.argv[1] if len(sys.argv) > 1 else "ant.png"
    model_path = sys.argv[2] if len(sys.argv) > 2 else "best_model/polygon_yolo/weights/best.pt"

    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f"Cannot read the image: {image_path}")
    predictions = detect(image, model_path, 0.5, 0.5)
    visualize(image, predictions, show_flag=True)
