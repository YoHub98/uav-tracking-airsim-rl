"""Show Drone1's camera with boxes from AirSim's built-in object detection API.

AirSim can report the 2D box of any mesh whose name matches a filter. This gives
simulator ground truth for Drone2, useful for checking YOLO's boxes. Press q to quit.

    python airsim/live_detection.py --radius 100
"""
import argparse

import airsim
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", default="0")
    p.add_argument("--radius", type=float, default=100.0, help="detection radius in metres")
    p.add_argument("--mesh", nargs="*", default=["Drone2*", "BP_FlyingPawn*"], help="mesh name filters")
    args = p.parse_args()

    client = airsim.MultirotorClient()
    client.confirmConnection()
    image_type = airsim.ImageType.Scene
    client.simSetDetectionFilterRadius(args.camera, image_type, int(args.radius * 100), vehicle_name="Drone1")
    for mesh in args.mesh:
        client.simAddDetectionFilterMeshName(args.camera, image_type, mesh, vehicle_name="Drone1")

    while True:
        resp = client.simGetImages([airsim.ImageRequest(args.camera, image_type, False, False)], vehicle_name="Drone1")
        if resp and resp[0].height:
            img = np.frombuffer(resp[0].image_data_uint8, dtype=np.uint8).reshape(resp[0].height, resp[0].width, 3).copy()
            for det in client.simGetDetections(args.camera, image_type, vehicle_name="Drone1") or []:
                p1 = int(det.box2D.min.x_val), int(det.box2D.min.y_val)
                p2 = int(det.box2D.max.x_val), int(det.box2D.max.y_val)
                cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
                cv2.putText(img, det.name, (p1[0], p1[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            cv2.imshow("Drone1 camera", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
