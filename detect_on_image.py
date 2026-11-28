"""
detect_on_image.py — run object detection on a single image and save an
annotated copy with every detection highlighted.

Usage:
    python detect_on_image.py <image_path> [options]

Examples:
    # defaults: YOLOv8n, CPU, draw + save next to the input
    python detect_on_image.py path/to/photo.jpg

    # pick a bigger model, run on GPU, only keep people & cars
    python detect_on_image.py photo.jpg --model YOLOV8S_PYTORCH --gpu \
        --classes person,car

    # custom trained weights + custom class names, custom output path
    python detect_on_image.py shot.png -w best.pt \
        --class-names c,ch,t,th -o out/annotated.png --no-display

Detection array layout returned by the detector:
    dets[:, 0:4] = [x1, y1, x2, y2]  (pixels, original image)
    dets[:, 4]   = confidence
    dets[:, 5]   = class id
"""

import argparse
import os
import sys

import cv2

import asone
from asone import ASOne
from asone.utils import get_names, draw_boxes


# Detector flags users can pass by name on the CLI.
ALLOWED_MODELS = {
    name: getattr(asone, name)
    for name in dir(asone)
    if name.endswith(("_PYTORCH", "_ONNX"))
}


def build_parser():
    p = argparse.ArgumentParser(
        description="Detect objects in an image and save an annotated result.")
    p.add_argument("image", help="Path to the input image.")
    p.add_argument("-o", "--output", default=None,
                   help="Output path for the annotated image. "
                        "Default: <input>_detected.<ext> next to the input.")
    p.add_argument("--model", default="YOLOV8N_PYTORCH",
                   choices=sorted(ALLOWED_MODELS),
                   help="Detector flag (default: YOLOV8N_PYTORCH).")
    p.add_argument("-w", "--weights", default=None,
                   help="Path to custom weights (.pt or .onnx). "
                        "If omitted, the default weights for --model are used.")
    p.add_argument("--gpu", action="store_true",
                   help="Use CUDA (default is CPU).")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold (default 0.25).")
    p.add_argument("--iou", type=float, default=0.45,
                   help="NMS IoU threshold (default 0.45).")
    p.add_argument("--classes", default=None,
                                      help="Comma-separated class names to keep, e.g. person,car. "
                        "Default: keep all.")
    p.add_argument("--class-names", dest="class_names", default=None,
                   help="Comma-separated custom class names for drawing, "
                        "e.g. c,ch,t,th (for a custom model).")
    p.add_argument("--no-display", action="store_true",
                   help="Do not open an OpenCV preview window.")
    return p


def default_output_path(image_path):
    """Build `<dir>/<stem>_detected<ext>` next to the input image."""
    root, ext = os.path.splitext(image_path)
    if not ext:
        ext = ".jpg"
    return f"{root}_detected{ext}"


def main(argv=None):
    args = build_parser().parse_args(argv)

    # ---- load the image --------------------------------------------------- #
    if not os.path.isfile(args.image):
        sys.exit(f"[error] input image not found: {args.image!r}")
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"[error] could not decode image: {args.image!r}")
    print(f"[info] image loaded: {img.shape[1]}x{img.shape[0]} ({img.shape[2]} ch)")

    # ---- parse class filters --------------------------------------------- #
    filter_classes = None
    if args.classes:
        filter_classes = [c.strip() for c in args.classes.split(",") if c.strip()]

    class_names = None
    if args.class_names:
        class_names = [c.strip() for c in args.class_names.split(",") if c.strip()]

    # ---- build the detector and run inference ---------------------------- #
    model_flag = ALLOWED_MODELS[args.model]
    print(f"[info] detector={args.model} use_cuda={args.gpu} "
          f"weights={args.weights or '<default>'}")

    detector = ASOne(detector=model_flag, weights=args.weights, use_cuda=args.gpu)

    dets, info = detector.detect(
        img,
        conf_thres=args.conf,
        iou_thres=args.iou,
        filter_classes=filter_classes,
    )

    print(f"[info] image_info={info}")

    # ---- draw + save ------------------------------------------------------ #
    result = img.copy()

    if dets is None or len(dets) == 0:
        print("[info] no detections above threshold.")
        annotated = result
    else:
        bbox_xyxy = dets[:, :4]
        scores = dets[:, 4]
        class_ids = dets[:, 5].astype(int)

        annotated = draw_boxes(
            result,
            bbox_xyxy,
            class_ids=class_ids,
            identities=None,
            draw_trails=False,
            class_names=class_names,
        )

        # ---- print a human-readable summary ----------------------------- #
        names = class_names if class_names else get_names()
        counts = {}
        for cid, conf in zip(class_ids, scores):
            label = names[cid] if 0 <= cid < len(names) else str(cid)
            counts[label] = counts.get(label, 0) + 1

        print(f"[info] {len(dets)} detection(s):")
        for label, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"        - {label}: {n}")

    # ---- write the annotated image --------------------------------------- #
    out_path = args.output or default_output_path(args.image)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)

    if not cv2.imwrite(out_path, annotated):
        sys.exit(f"[error] failed to write output image: {out_path!r}")
    print(f"[info] saved annotated image -> {out_path}")

    # ---- optional preview ------------------------------------------------ #
    if not args.no_display:
        try:
            cv2.imshow("detect_on_image", annotated)
            print("[info] press any key in the preview window to exit...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("[info] no GUI available; skipping preview.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
