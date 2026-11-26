"""Gymnasium environment for learning to localize a target UAV in camera frames.

Each step the agent sees one (downscaled) camera frame recorded from the tracker
drone and outputs a bounding box for the target drone. The reward is the IoU
between that box and the YOLO detection for the same frame, with penalties for
missing the target and for jittery boxes.

Changes from the original course submission:
  * ground truth now comes from per-frame YOLO detections (the original compared
    every frame against one hard-coded box, so the agent could not learn tracking);
  * actions are (cx, cy, w, h) in [0, 1], so every action is a valid box;
  * episodes start at a random frame and end after `episode_len` steps, which
    gives PPO many short episodes instead of a single endless one;
  * frames without a detection give zero reward instead of a misleading penalty.
"""
from __future__ import annotations

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .detections import load_detections


def box_from_action(action: np.ndarray) -> np.ndarray:
    """(cx, cy, w, h) in [0, 1] -> (x1, y1, x2, y2) in [0, 1]."""
    cx, cy, w, h = np.clip(action, 0.0, 1.0)
    w, h = max(w, 1e-3), max(h, 1e-3)
    return np.clip(np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]), 0.0, 1.0)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


class DroneTrackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, video_path: str, detections_csv: str, obs_size: int = 84,
                 episode_len: int = 128, jitter_threshold: float = 0.15, seed: int | None = None):
        super().__init__()
        self.video_path = video_path
        self.obs_size = obs_size
        self.episode_len = episode_len
        self.jitter_threshold = jitter_threshold

        self.frames, (self.width, self.height) = self._load_frames(video_path, obs_size)
        self.gt = load_detections(detections_csv, self.width, self.height, len(self.frames))
        if not any(b is not None for b in self.gt):
            raise ValueError(f"No detections in {detections_csv}; run scripts/detect.py first.")

        self.observation_space = spaces.Box(0, 255, (obs_size, obs_size, 3), dtype=np.uint8)
        self.action_space = spaces.Box(0.0, 1.0, (4,), dtype=np.float32)
        self._idx = 0
        self._steps = 0
        self._prev_box = None
        self.reset(seed=seed)

    @staticmethod
    def _load_frames(path, size):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video {path}")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
        cap.release()
        if not frames:
            raise IOError(f"No frames read from {path}")
        return np.stack(frames), (w, h)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        start = (options or {}).get("start")
        if start is None:
            start = int(self.np_random.integers(0, max(1, len(self.frames) - self.episode_len)))
        self._idx, self._steps, self._prev_box = start, 0, None
        return self.frames[self._idx], {"frame": self._idx}

    def step(self, action):
        box = box_from_action(np.asarray(action, dtype=np.float32))
        gt = self.gt[self._idx]

        if gt is None:
            reward, score = 0.0, None
        else:
            score = iou(box, gt)
            reward = score
            if score < 0.05:
                reward -= 0.3  # lost the target
        if self._prev_box is not None and np.abs(box - self._prev_box).max() > self.jitter_threshold:
            reward -= 0.1  # discourage jumpy boxes
        self._prev_box = box

        info = {"frame": self._idx, "iou": score, "box": box}
        self._idx += 1
        self._steps += 1
        truncated = self._steps >= self.episode_len or self._idx >= len(self.frames)
        obs = self.frames[min(self._idx, len(self.frames) - 1)]
        return obs, float(reward), False, truncated, info
