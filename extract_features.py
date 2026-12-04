#!/usr/bin/env python3
"""Turn recorded clips into data/processed/movement_features.csv
(one row per frame with a detected person).

    python extract_features.py            # all clips (pose results are cached)
    python extract_features.py --force    # re-run pose on every clip
"""
import argparse
import csv
import time

import cv2

from rlgl.config import DEFAULT_POSE_MODEL, VIDEOS, PROCESSED
from rlgl.dataset import iter_frames, list_clips, pose_track
from rlgl.features import FeatureBuilder, feature_columns, pixel_motion_energy
from rlgl.pose import PoseEstimator

META = ["clip_id", "volunteer_id", "scenario", "variant", "frame_index", "time_s", "label"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_POSE_MODEL))
    ap.add_argument("--videos", default=str(VIDEOS), help="folder with the recorded clips")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(PROCESSED / "movement_features.csv"))
    ap.add_argument("--cache", default=None, help="pose cache folder (default data/processed/pose_cache)")
    ap.add_argument("--force", action="store_true", help="ignore the pose cache")
    args = ap.parse_args()

    clips = list_clips(args.videos)
    if not clips:
        raise SystemExit("No clips in data/videos/ - record some with collect_data.py first.")
    print(f"[extract] {len(clips)} clips")
    est = PoseEstimator(args.model, imgsz=args.imgsz, track=False)
    cols = META + feature_columns()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    n_rows, t0 = 0, time.perf_counter()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ci, clip in enumerate(clips, 1):
            tr = pose_track(clip, est, force=args.force, cache_dir=args.cache)
            fb = FeatureBuilder()
            prev = None
            kept = 0
            for i, frame in enumerate(iter_frames(clip)):
                if i >= len(tr["times"]):
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                t = float(tr["times"][i])
                label = clip.label_at(t)
                if tr["valid"][i] and label is not None:
                    pm = pixel_motion_energy(prev, gray, tr["boxes"][i])
                    feats = fb.update(tr["kpts"][i], tr["conf"][i], tr["boxes"][i],
                                      int(tr["width"]), int(tr["height"]), t, pm)
                    row = dict(clip_id=clip.clip_id, volunteer_id=clip.volunteer_id,
                               scenario=clip.scenario, variant=clip.variant, frame_index=i,
                               time_s=f"{t:.3f}", label=label)
                    row.update({k: f"{v:.5f}" for k, v in feats.items()})
                    w.writerow(row)
                    kept += 1
                prev = gray
            n_rows += kept
            miss = 1 - tr["valid"].mean() if len(tr["valid"]) else 1
            warn = "  <-- person missing in many frames, check this clip" if miss > 0.2 else ""
            print(f"[extract] {ci}/{len(clips)} {clip.clip_id}: {kept} rows{warn}")
    print(f"[extract] wrote {n_rows} rows to {args.out} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
