"""Train a PPO agent to predict the target drone's bounding box.

Example:
    python scripts/train.py --video data/sample/flight_fog.mp4 \
        --detections data/sample/flight_fog_detections.csv --timesteps 200000

--recurrent uses RecurrentPPO (CNN + LSTM, from sb3-contrib), which matches the
POMDP formulation in the report: the LSTM carries the target's motion across
frames when the detection is noisy or briefly missing.
"""
import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uav_tracking import DroneTrackingEnv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--detections", required=True)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--recurrent", action="store_true", help="use RecurrentPPO (CnnLstmPolicy)")
    p.add_argument("--out", default="models/drone_tracker")
    p.add_argument("--logdir", default="runs")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = make_vec_env(DroneTrackingEnv, n_envs=args.n_envs, seed=args.seed,
                       env_kwargs={"video_path": args.video, "detections_csv": args.detections})

    common = dict(verbose=1, tensorboard_log=args.logdir, seed=args.seed, n_steps=256, batch_size=256,
                  learning_rate=3e-4, ent_coef=0.01, gamma=0.9)
    if args.recurrent:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO("CnnLstmPolicy", env, **common)
    else:
        model = PPO("CnnPolicy", env, **common)

    model.learn(total_timesteps=args.timesteps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"saved {args.out}.zip")


if __name__ == "__main__":
    main()
