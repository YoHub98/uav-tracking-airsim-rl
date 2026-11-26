# Tracking a Flying Drone from Another Drone (AirSim + YOLO + PPO)

Course project for **MAE 600 – Learning for Autonomous Systems**, University at Buffalo (Spring 2025).
Instructor: Prof. Souma Chowdhury. Author: **Yogeshwar Gopal**.

A tracker drone watches a second drone fly unpredictable patterns through fog, snow and
wind-blown debris in Microsoft AirSim. A YOLO detector labels the target in the camera feed,
and a PPO agent (optionally with an LSTM) learns to output the target's bounding box
frame by frame. The task is framed as a POMDP because the target is often blurred,
partly hidden or briefly lost.

<p align="center">
  <img src="media/uav-yolo-debris.jpg" width="49%" alt="YOLO box on the target drone during a debris storm">
  <img src="media/uav-airsim-setup.jpg" width="49%" alt="Two drones hovering in the AirSim neighborhood map">
</p>

Short clips: [YOLO detection in a debris storm](media/uav-yolo-debris.mp4) ·
[AirSim setup and random hovering](media/uav-airsim-setup.mp4)

Documents: [final report](docs/LAS_Final_Report.pdf) ·
[final presentation](docs/LAS_Final_Seminar.pdf) ·
[seminar 1](docs/LAS_Seminar_1.pdf) · [seminar 2](docs/LAS_Seminar_2.pdf)

## Pipeline

```
AirSim (Drone1 tracker, Drone2 target, weather on)
   │  airsim/target_flight.py   – randomized sine / figure-8 / square flights
   ▼
recorded tracker-camera video
   │  scripts/detect.py         – YOLO → per-frame target boxes (CSV)
   ▼
uav_tracking.DroneTrackingEnv   – Gymnasium env: 84×84 frame in, box out, IoU reward
   │  scripts/train.py          – PPO (CnnPolicy) or RecurrentPPO (CnnLstmPolicy)
   ▼
scripts/evaluate.py             – PPO vs YOLO overlay video + per-frame IoU CSV
```

**Reward:** IoU with the YOLO box, −0.3 when the agent loses the target (IoU < 0.05), and
−0.1 when the box jumps more than 15% of the frame between steps. Frames where YOLO found
nothing give no IoU reward.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# 1. label the included 32 s sample flight (downloads yolov8n.pt on first run)
python scripts/detect.py data/sample/flight_debris.mp4 --out-dir data/sample --conf 0.1

# 2. train (add --recurrent for the CNN+LSTM policy)
python scripts/train.py --video data/sample/flight_debris.mp4 \
    --detections data/sample/flight_debris_detections.csv --timesteps 200000

# 3. compare against YOLO (add --recurrent if you trained with it)
python scripts/evaluate.py --model models/drone_tracker.zip \
    --video data/sample/flight_debris.mp4 --detections data/sample/flight_debris_detections.csv
```

`data/sample/flight_debris_detections.csv` is already included, so you can skip step 1.
If torchvision complains about `nms` on CUDA, add `--device cpu` to step 1.

### Recording new flights in AirSim

1. Copy `airsim/settings.json` to `Documents\AirSim\settings.json` (two SimpleFlight drones, 1920×1440 cameras, Drone1's camera facing Drone2).
2. Start an AirSim environment (this project used the *AirSimNH* neighborhood map).
3. `python airsim/target_flight.py --duration 120` and record Drone1's camera. Turn on weather from the simulator (F10) for fog, snow, leaves and dust.
4. Optional: `python airsim/live_detection.py` shows AirSim's own ground-truth boxes for Drone2, which are useful for checking YOLO.

## What changed from the course submission

The original scripts are preserved in the project report. This version fixes the problems that stopped the agent from learning:

| Problem in the submitted code | Fix |
|---|---|
| Reward compared every frame to one hard-coded box `[20, 20, 64, 64]` | Ground truth is read per frame from the YOLO CSV |
| Actions `(x1, y1, x2, y2)` could form inverted or empty boxes | Actions are `(cx, cy, w, h)`, so every action is a valid box |
| One endless episode per video | Random start frame, 128-step episodes, 4 parallel envs |
| Test script normalized images differently from training | `evaluate.py` steps the same env used for training |
| Report describes PPO + LSTM, code used plain PPO | `--recurrent` trains `RecurrentPPO` with `CnnLstmPolicy` |
| Hard-coded `C:/Users/...` paths, logic at import time | Command-line arguments everywhere, `main()` functions |
| Target flight script used two clients and never landed on errors | Single client, `try/finally` landing, CLI options |

## Results and limitations

From the report: YOLO detected the target in snow with IoU 0.73, in heavy debris with IoU 0.42,
and at long range with 0.69 confidence. The PPO agent improved but had not converged. Entropy dropped early, and the agent lost the target in sharp turns and when it left the frame.

On the included sample, the stock COCO `yolov8n` model finds the drone in only 78 of 480 frames,
because COCO has no "drone" class and the target is small and blurred. That sparse labeling is
the main limit on what the RL agent can learn. A 30k-step smoke test of the fixed pipeline runs
end to end but is far from converged. Next steps:

- use AirSim's detection API (`airsim/live_detection.py`) to log exact ground-truth boxes while recording
- fine-tune YOLO on those labels, or swap in a drone-specific detector via `--weights`
- add a Kalman filter or frame stacking so the agent can coast through missed detections
- train much longer with `--recurrent` and an entropy schedule

## Repository layout

```
airsim/        target_flight.py, live_detection.py, settings.json
scripts/       detect.py, train.py, evaluate.py
uav_tracking/  DroneTrackingEnv and detection loading
data/sample/   32 s debris-storm flight + YOLO detections
docs/          report and presentation slides (PDF)
media/         demo clips
```
