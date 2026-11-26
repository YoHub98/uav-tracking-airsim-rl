"""Run YOLO over recorded tracker-camera videos and log the target drone's boxes.

Example:
    python scripts/detect.py data/sample/flight_fog.mp4 --out-dir data/sample

Writes <name>_detections.csv (Frame, ClassID, Conf, X1, Y1, X2, Y2) and, with
--save-video, an annotated <name>_yolo.mp4.

COCO has no "drone" class. A pretrained COCO model most often labels the AirSim
quadrotor as "airplane" (class 4), which is what the original project used, so
that is the default. Pass --weights with a drone-specific model and
--classes to override.
"""
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+", help="input .mp4 files")
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--classes", nargs="*", type=int, default=[4], help="class ids to keep (default: 4 = airplane)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None, help="e.g. cpu, 0 (default: auto)")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--save-video", action="store_true")
    args = p.parse_args()

    model = YOLO(args.weights)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for video in map(Path, args.videos):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"skip {video}: cannot open")
            continue
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = None
        if args.save_video:
            writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_yolo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        csv_path = out_dir / f"{video.stem}_detections.csv"
        n_frames = n_hits = 0
        with open(csv_path, "w", newline="") as fh:
            log = csv.writer(fh)
            log.writerow(["Frame", "ClassID", "Conf", "X1", "Y1", "X2", "Y2"])
            frame_id = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = model(frame, conf=args.conf, classes=args.classes, device=args.device, verbose=False)[0]
                if len(result.boxes):
                    n_hits += 1
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf)
                    log.writerow([frame_id, int(box.cls), round(conf, 4), x1, y1, x2, y2])
                    if writer is not None:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"UAV {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                if writer is not None:
                    writer.write(frame)
                frame_id += 1
                n_frames += 1
        cap.release()
        if writer is not None:
            writer.release()
        print(f"{video.name}: target found in {n_hits}/{n_frames} frames -> {csv_path}")


if __name__ == "__main__":
    main()
