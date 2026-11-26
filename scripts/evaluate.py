"""Run a trained agent over a video and compare its boxes with YOLO.

Example:
    python scripts/evaluate.py --model models/drone_tracker.zip \
        --video data/sample/flight_fog.mp4 --detections data/sample/flight_fog_detections.csv

Writes a side-by-side annotated video (PPO = blue, YOLO = green), a per-frame CSV,
and prints mean IoU and the fraction of detected frames with IoU >= 0.5.

The original submission fed the model differently normalized images at test time
than during training; this script steps the same environment used for training,
so preprocessing always matches.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uav_tracking import DroneTrackingEnv  # noqa: E402


def load_model(path, recurrent):
    if recurrent:
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(path)
    from stable_baselines3 import PPO
    return PPO.load(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--detections", required=True)
    p.add_argument("--recurrent", action="store_true", help="model was trained with --recurrent")
    p.add_argument("--out", default="results/eval")
    args = p.parse_args()

    recurrent = args.recurrent
    model = load_model(args.model, recurrent)
    env = DroneTrackingEnv(args.video, args.detections, episode_len=10**9)
    obs, _ = env.reset(options={"start": 0})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = env.width, env.height
    writer = cv2.VideoWriter(f"{out}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    scale = np.array([W, H, W, H])

    state, start = None, np.ones((1,), dtype=bool)
    ious, rows = [], []
    done = False
    while not done:
        ok, frame = cap.read()
        if not ok:
            break
        if recurrent:
            action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            start = np.zeros((1,), dtype=bool)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, _, done, info = env.step(action)

        pb = (info["box"] * scale).astype(int)
        cv2.rectangle(frame, tuple(pb[:2]), tuple(pb[2:]), (255, 80, 0), 2)
        cv2.putText(frame, "PPO", (pb[0], pb[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 80, 0), 2)
        gt = env.gt[info["frame"]]
        if gt is not None:
            gb = (gt * scale).astype(int)
            cv2.rectangle(frame, tuple(gb[:2]), tuple(gb[2:]), (0, 220, 0), 2)
            cv2.putText(frame, "YOLO", (gb[0], gb[3] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            ious.append(info["iou"])
        writer.write(frame)
        rows.append([info["frame"], *pb, info["iou"] if info["iou"] is not None else ""])

    cap.release()
    writer.release()
    with open(f"{out}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Frame", "X1", "Y1", "X2", "Y2", "IoU_vs_YOLO"])
        w.writerows(rows)

    if ious:
        ious = np.array(ious)
        print(f"frames with YOLO target: {len(ious)}/{len(rows)}")
        print(f"mean IoU: {ious.mean():.3f} | IoU>=0.5: {(ious >= 0.5).mean():.1%}")
    print(f"wrote {out}.mp4 and {out}.csv")


if __name__ == "__main__":
    main()
