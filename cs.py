from asone.utils.draw import draw_ui_box
import numpy as np
import cv2
import time
from asone import ASOne
import asone
import sys
import pyautogui
import mss
import subprocess
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
pyautogui.MINIMUM_DURATION = 0
pyautogui.MINIMUM_SLEEP = 0
pyautogui.PAUSE = 0


opt = {

    "weights": "best.pt",  # Path to weights file default weights are for nano model
    "conf-thres": 0.6,  # confidence threshold for inference.
    "iou-thres": 0.45,  # NMS IoU threshold for inference.
    "enemy": "CT"

}


def getwindowgeometry():
    while True:
        output = subprocess.getstatusoutput(
            f'xdotool search --name Counter-Strike: getwindowgeometry')
        # print(output) will print the following:
        # (0, 'Window 12345678\n Position: 1000,300 (screen: 0)\n Geometry: 800x600')
        if output[0] == 0:
            t1 = time.time()
            LIST = output[1].split("\n")
            Window = LIST[0][7:]
            Position = LIST[1][12:-12]
            x, y = Position.split(",")
            x, y = int(x), int(y)
            screen = LIST[1][-2]
            Geometry = LIST[2][12:]
            w, h = Geometry.split("x")
            w, h = int(w), int(h)

            outputFocus = subprocess.getstatusoutput(
                f'xdotool getwindowfocus')[1]
            if outputFocus == Window:
                return x, y, w, h
            else:
                subprocess.getstatusoutput(f'xdotool windowfocus {Window}')
                print("Waiting for window")
                time.sleep(5)
                continue


sct = mss.mss()
x, y, w, h = getwindowgeometry()

names = ['c', 'ch', 't', 'th']

filter_classes = None
if filter_classes:
    filter_classes = [filter_classes]

dt_obj = ASOne(
    tracker=asone.BYTETRACK,
    detector=asone.YOLOV8M_PYTORCH,
    weights=opt["weights"],
    use_cuda=True
)


while True:
    th_list = []
    t_list = []
    t1 = time.time()
    img0 = np.array(
        sct.grab({"top": y-30, "left": x, "width": w, "height": h, "mon": -1}))
    img0 = cv2.cvtColor(img0, cv2.COLOR_RGBA2RGB)

    temp_detection = []
    confidences = []
    detectionTracker = []
    detected = dt_obj.detect(source=img0,
                             conf_thres=opt["conf-thres"], iou_thres=opt["iou-thres"],
                             filter_classes=filter_classes)
    output_detected = detected[0]
    boxes_ids = []
    for results in output_detected:
        print(results)
        if len(results) > 0:
            label = names[int(results[5])]
            boxes_ids.append([results[0], results[1], results[2],
                             results[3], round(results[4], 2), label])

        for box_id in boxes_ids:
            x12, y12, w12, h12, id, label_ = box_id
            if opt["enemy"] == "CT":
                if label_ == "ch" or label_ == "c":
                    draw_ui_box([x12, y12, w12, h12], img0, label=str(
                        id)+" "+label_, color=(0, 0, 255, 0.5), line_thickness=3)
                else:
                    draw_ui_box([x12, y12, w12, h12], img0, label=str(
                        id)+" "+label_, color=(0, 255, 0, 0.5), line_thickness=3)

            if opt["enemy"] == "T":
                if label_ == "th" or label_ == "t":
                    draw_ui_box([x12, y12, w12, h12], img0, label=str(
                        id)+" "+label_, color=(0, 0, 255, 0.5), line_thickness=3)
                else:
                    draw_ui_box([x12, y12, w12, h12], img0, label=str(
                        id)+" "+label_, color=(0, 255, 0, 0.5), line_thickness=3)

            (cx1, cy1), (cx2, cy2) = (int(x12), int(y12)), (int(w12), int(h12))
            tx, ty = int(cx1+(cx2-cx1)/2), int(cy1+(cy2-cy1)/2)
            temp_detection.append([label_, tx, ty])

        for detection in temp_detection:
            diff_x = (int(w/2) - int(detection[1]))*-1
            diff_y = (int(h/2) - int(detection[2]))*-1
            if opt["enemy"] == "CT":
                if detection[0] == "ch":
                    th_list += [diff_x, diff_y]
                if detection[0] == "c":
                    t_list += [diff_x, diff_y]
            if opt["enemy"] == "T":
                if detection[0] == "th":
                    th_list += [diff_x, diff_y]
                if detection[0] == "t":
                    t_list += [diff_x, diff_y]
        if len(th_list) > 0:
            new = min(th_list[::2], key=abs)
            index = th_list.index(new)
            pyautogui.move(th_list[index], th_list[index+1])
            if abs(th_list[index]) < 12:
                pyautogui.click()

        if len(t_list) > 0:
            new = min(t_list[::2], key=abs)
            index = t_list.index(new)
            pyautogui.move(t_list[index], t_list[index+1])
            if abs(t_list[index]) < 12:
                pyautogui.click()
    cv2.imshow("OpenCV/Numpy normal", img0)
    if cv2.waitKey(25) & 0xFF == ord("q"):
        cv2.destroyAllWindows()
        break
