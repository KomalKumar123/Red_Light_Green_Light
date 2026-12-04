#!/usr/bin/env python3
"""Live movement-class predictions for everyone in view (classifier demo).

    python predict_webcam.py
    python predict_webcam.py --video some_clip.mp4
"""
import argparse

import cv2

from rlgl.camera import Camera, VideoCamera
from rlgl.classifier import LiveClassifier
from rlgl.config import DEFAULT_CLASSIFIER, DEFAULT_POSE_MODEL
from rlgl.features import pixel_motion_energy
from rlgl.pose import PoseEstimator, draw_skeleton

COLORS = {"still": (90, 220, 90), "micro_movement": (0, 220, 255),
          "limb_movement": (0, 140, 255), "locomotion": (60, 60, 240)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--model", default=str(DEFAULT_POSE_MODEL))
    ap.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    args = ap.parse_args()
    clf = LiveClassifier(args.classifier)
    pose = PoseEstimator(args.model)
    cam = VideoCamera(args.video) if args.video else Camera(args.camera)
    prev, last = None, -1
    try:
        while True:
            frame, stamp, n = cam.read()
            if n == last:
                if (cv2.waitKey(2) & 0xFF) in (27, ord("q")):
                    break
                continue
            last = n
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for p in pose(frame):
                label = clf.update(p.track_id, p, frame.shape, stamp,
                                   pixel_motion_energy(prev, gray, p.box))
                col = COLORS.get(label.split()[0], (255, 255, 255))
                x1, y1, x2, y2 = p.box.astype(int)
                draw_skeleton(frame, p.kpts, p.conf, col)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"#{p.track_id} {label}", (x1, max(24, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            prev = gray
            cv2.imshow("Movement classifier", frame)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
