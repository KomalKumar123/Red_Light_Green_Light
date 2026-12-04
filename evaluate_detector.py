#!/usr/bin/env python3
"""Score the precise freeze detector (the one the game uses) on the recorded
clips, for every sensitivity preset, and recommend one.

    python evaluate_detector.py

Each clip is replayed as if RED LIGHT was called:
  still / micro / limb / locomotion clips  -> RED at t = 0
  freeze_cue clips                         -> RED at the cue beep
After the preset's grace period every frame is judged.

  still clips         any flag = FALSE ALARM (must be ~0)
  freeze_cue clips    any flag = alarm on a person who froze on cue
                      (tells you whether the grace period is long enough)
  micro/limb/locomotion clips  flag = DETECTED (higher is better)
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from rlgl.config import DEFAULT_POSE_MODEL, VIDEOS, MODELS, PRESETS
from rlgl.dataset import iter_frames, list_clips, pose_track
from rlgl.motion import MotionJudge, prep_gray
from rlgl.pose import Person, PoseEstimator


def replay(clip, tr, sens):
    """Returns (flagged: bool, seconds after judging started)."""
    judge = MotionJudge(sens)
    red_t = clip.cue_s if clip.scenario == "freeze_cue" else 0.0
    if red_t is None:
        return None, None
    judge.begin_red()
    for i, frame in enumerate(iter_frames(clip)):
        if i >= len(tr["times"]):
            break
        t = float(tr["times"][i])
        if t < red_t:
            continue
        p = (Person(1, tr["boxes"][i], tr["kpts"][i], tr["conf"][i]) if tr["valid"][i] else None)
        gray = prep_gray(frame)
        if t - red_t < sens.grace:
            judge.settle(gray, {1: p}, others=[p] if p else [])
            continue
        r = judge.judge(gray, {1: p}, [p] if p else [], t=t).get(1)
        if r is not None and r.triggered:
            return True, t - red_t - sens.grace
    return False, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_POSE_MODEL))
    ap.add_argument("--videos", default=str(VIDEOS), help="folder with the recorded clips")
    ap.add_argument("--cache", default=None, help="pose cache folder")
    ap.add_argument("--out", default=str(MODELS / "detector_evaluation.json"))
    ap.add_argument("--max-false-alarm", type=float, default=0.05,
                    help="acceptable share of still clips with a false flag")
    args = ap.parse_args()
    clips = list_clips(args.videos)
    if not clips:
        raise SystemExit("No clips in data/videos/ - record some with collect_data.py first.")
    est = PoseEstimator(args.model, track=False)
    tracks = {c.clip_id: pose_track(c, est, cache_dir=args.cache) for c in clips}

    results = {}
    for sens in PRESETS:
        stats = defaultdict(lambda: {"n": 0, "flagged": 0, "times": []})
        per_variant = defaultdict(lambda: [0, 0])
        for c in clips:
            flagged, dt = replay(c, tracks[c.clip_id], sens)
            if flagged is None:
                continue
            s = stats[c.scenario]
            s["n"] += 1
            s["flagged"] += int(flagged)
            if flagged and dt is not None:
                s["times"].append(dt)
            pv = per_variant[f"{c.scenario}/{c.variant}"]
            pv[0] += 1
            pv[1] += int(flagged)
        results[sens.name] = {
            k: {"clips": v["n"], "flag_rate": v["flagged"] / v["n"] if v["n"] else None,
                "median_detect_s": float(np.median(v["times"])) if v["times"] else None}
            for k, v in stats.items()}
        results[sens.name]["by_variant"] = {k: v[1] / v[0] for k, v in per_variant.items()}

    order = ["still", "freeze_cue", "micro_movement", "limb_movement", "locomotion"]
    print("\nflag rate per scenario (still/freeze_cue = false alarms, others = detections)\n")
    print(f"{'preset':<10}" + "".join(f"{o:>17}" for o in order))
    for name, r in results.items():
        row = f"{name:<10}"
        for o in order:
            v = r.get(o)
            row += f"{'-' if not v or v['flag_rate'] is None else f'{v['flag_rate'] * 100:5.1f}%':>17}"
        print(row)

    rec = None
    for name in [p.name for p in PRESETS]:
        still = results[name].get("still", {}).get("flag_rate")
        if still is None or still <= args.max_false_alarm:
            rec = name
    print(f"\nRecommended preset (most sensitive with still false alarms <= "
          f"{args.max_false_alarm * 100:.0f}%): {rec}")
    fc = results.get(rec or "", {}).get("freeze_cue", {}).get("flag_rate")
    if fc and fc > 0.15:
        print("  Note: many alarms right after the freeze cue - consider a longer grace period.")
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"results": results, "recommended": rec}, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
