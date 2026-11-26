"""Fly the tracker (Drone1) and target (Drone2) through randomized patterns in AirSim.

Drone2 flies sine, figure-8 and square patterns whose centre jumps every minute;
Drone1 follows at a fixed offset with its camera facing the target (yaw 180 in
settings.json), so the recorded camera feed always contains the target while
its position in the image keeps changing. Record the Drone1 camera (or the
screen) while this runs to build training videos, and enable weather in AirSim
(F10 in the simulator, or client.simSetWeatherParameter) for fog/snow/debris.

    python airsim/target_flight.py --altitude 35 --duration 120
"""
import argparse
import random
import time

import airsim
import numpy as np

DRONES = ("Drone1", "Drone2")


def pattern_xy(mode, theta, center, square_idx):
    cx, cy = center
    if mode == "sine":
        return cx + 3 * theta, cy + 10 * np.sin(theta)
    if mode == "figure8":
        return cx + 30 * np.sin(theta), cy + 20 * np.sin(theta) * np.cos(theta)
    corners = [(0, 0), (40, 0), (40, 40), (0, 40)]
    x, y = corners[square_idx % 4]
    return cx + x, cy + y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--altitude", type=float, default=35.0, help="metres above ground")
    p.add_argument("--offset", type=float, default=10.0, help="target lead distance along x (m)")
    p.add_argument("--speed", type=float, default=5.0)
    p.add_argument("--mode-interval", type=float, default=30.0)
    p.add_argument("--center-interval", type=float, default=60.0)
    p.add_argument("--duration", type=float, default=0, help="seconds; 0 = until Ctrl+C")
    args = p.parse_args()

    client = airsim.MultirotorClient()
    client.confirmConnection()
    z = -abs(args.altitude)  # AirSim uses NED: negative z is up
    for d in DRONES:
        client.enableApiControl(True, vehicle_name=d)
        client.armDisarm(True, vehicle_name=d)
    for f in [client.takeoffAsync(vehicle_name=d) for d in DRONES]:
        f.join()
    for f in [client.moveToZAsync(z, 3, vehicle_name=d) for d in DRONES]:
        f.join()

    mode, theta, square_idx, center = "sine", 0.0, 0, (0.0, 0.0)
    t0 = last_mode = last_center = time.time()
    try:
        while not args.duration or time.time() - t0 < args.duration:
            now = time.time()
            if now - last_mode > args.mode_interval:
                mode, last_mode = random.choice(["sine", "figure8", "square"]), now
                print("pattern ->", mode)
            if now - last_center > args.center_interval:
                center, last_center = (random.uniform(-100, 100), random.uniform(-100, 100)), now

            x, y = pattern_xy(mode, theta, center, square_idx)
            f1 = client.moveToPositionAsync(x, y, z, args.speed, vehicle_name="Drone1")
            f2 = client.moveToPositionAsync(x + args.offset, y, z, args.speed, vehicle_name="Drone2")
            f1.join()
            f2.join()
            theta += 0.15
            square_idx += mode == "square"
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for d in DRONES:
            client.landAsync(vehicle_name=d).join()
            client.armDisarm(False, vehicle_name=d)
            client.enableApiControl(False, vehicle_name=d)


if __name__ == "__main__":
    main()
