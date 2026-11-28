import cv2
import numpy as np
import torch

# The public ultralytics API was reorganised in v8.x:
#   ultralytics.yolo.data.augment -> ultralytics.data.augment
#   ultralytics.yolo.utils.ops   -> ultralytics.utils.ops / ultralytics.utils.nms
_IMPORT_ERROR = None
try:
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes
except ImportError:  # pragma: no cover - fallback for very old ultralytics
    try:
        from ultralytics.yolo.data.augment import LetterBox
        from ultralytics.yolo.utils import ops as _legacy_ops
    except ImportError as exc:
        raise ImportError(
            "yolov8 detector requires the 'ultralytics' package. "
            "Install it with `pip install ultralytics`."
        ) from exc

    non_max_suppression = _legacy_ops.non_max_suppression
    scale_boxes = _legacy_ops.scale_boxes


def prepare_input(image, input_shape, stride, pt):
    input_tensor = LetterBox(input_shape, auto=pt, stride=stride)(image=image)
    input_tensor = input_tensor.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
    input_tensor = np.ascontiguousarray(input_tensor).astype(np.float32)  # contiguous
    input_tensor /= 255.0  # 0 - 255 to 0.0 - 1.0
    input_tensor = input_tensor[None].astype(np.float32)
    return input_tensor


def process_output(detections, 
                   ori_shape, 
                   input_shape, 
                   conf_threshold, 
                   iou_threshold,
                   classes=None,
                   agnostic=False,
                   max_det=300,
                   ):
    detections = non_max_suppression(detections,
                                     conf_thres=conf_threshold,
                                     iou_thres=iou_threshold,
                                     classes=classes,
                                     agnostic=agnostic,
                                     max_det=max_det,
                                     )

    for i in range(len(detections)): 
        # Extract boxes from predictions
        detections[i][:, :4] = scale_boxes(input_shape, detections[i][:, :4], ori_shape).round()

    
    return detections[0].cpu().numpy()
