#!/usr/bin/env python3
"""Record labelled movement clips for one volunteer.

    python collect_data.py --volunteer P001

Keys (in the camera window):
    1 still   2 micro_movement   3 limb_movement   4 locomotion   5 freeze_cue
    V        next variant for the chosen class (what exactly to perform)
    SPACE    3-2-1 countdown, then record one clip
    P        replay last clip          X   delete last clip
    Q / Esc  quit

freeze_cue clips: the volunteer walks (or jogs) normally; a beep sounds at a
random moment; they freeze until the clip ends. The cue time is saved to
data/manifest.csv so frames can be labelled locomotion -> settling -> still.
"""
import argparse
import csv
import random
import re
import sys
import time
from datetime import datetime

import cv2

from rlgl.audio import Audio
from rlgl.camera import Camera
from rlgl.config import CLASSES, DATA, DEFAULT_POSE_MODEL, VARIANTS, VIDEOS

SCENARIOS = CLASSES + ["freeze_cue"]
MANIFEST = DATA / "manifest.csv"
CONSENT_LOG = DATA / "consent_log.csv"
MANIFEST_COLS = ["clip_file", "clip_id", "volunteer_id", "label", "variant", "fps", "frames",
                 "duration_s", "cue_s", "recorded_at"]

INSTRUCTIONS = {
    "still": "Hold the pose completely still. Breathe and blink normally.",
    "micro_movement": "Stay still, then make SMALL movements (1-3 cm) of the variant body part.",
    "limb_movement": "Feet stay planted. Make clear movements of the variant.",
    "locomotion": "Move your feet: the variant (stay inside the safe area).",
    "freeze_cue": "Walk/jog normally. FREEZE the instant you hear the beep.",
}


def append_csv(path, row, cols):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)


def counts_for(vid):
    c = {s: 0 for s in SCENARIOS}
    for s in SCENARIOS:
        d = VIDEOS / s
        if d.exists():
            c[s] = len(list(d.glob(f"{vid}_*.mp4")))
    return c


def remove_from_manifest(clip_file):
    if not MANIFEST.exists():
        return
    with open(MANIFEST, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["clip_file"] != clip_file]
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volunteer", required=True, help="anonymous ID like P001")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seconds", type=float, default=5.0, help="clip length")
    ap.add_argument("--cue-seconds", type=float, default=7.0, help="freeze_cue clip length")
    ap.add_argument("--no-pose-check", action="store_true", help="skip the full-body check")
    ap.add_argument("--consent-given", action="store_true", help="skip the consent prompt")
    args = ap.parse_args()

    vid = args.volunteer.upper()
    if not re.fullmatch(r"P\d{3}", vid):
        sys.exit("Volunteer ID must look like P001 (no names or student IDs).")
    if not args.consent_given:
        ans = input(f"Has volunteer {vid} been told about the project and given informed consent? [y/N] ")
        if ans.strip().lower() != "y":
            sys.exit("No consent - not recording.")
    append_csv(CONSENT_LOG, {"volunteer_id": vid, "date": datetime.now().strftime("%Y-%m-%d"),
                             "consent": "yes"}, ["volunteer_id", "date", "consent"])

    pose = None
    if not args.no_pose_check and DEFAULT_POSE_MODEL.exists():
        from rlgl.pose import PoseEstimator
        pose = PoseEstimator(DEFAULT_POSE_MODEL, imgsz=480, track=False)
    audio = Audio()
    cam = Camera(args.camera, args.width, args.height)
    fps = cam.measure_fps(1.0)
    print(f"[collect] camera {cam.size} at ~{fps:.0f} fps")

    scen_i, var_i = 0, 0
    last_clip = None
    body_msg, body_ok = "", True
    win = "Collect data"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    n_last, tick = -1, 0
    try:
        while True:
            frame, _, n = cam.read()
            if n == n_last:
                key = cv2.waitKey(2) & 0xFF
            else:
                n_last = n
                tick += 1
                if pose is not None and tick % 6 == 0:
                    people = pose(frame)
                    if not people:
                        body_ok, body_msg = False, "NO PERSON DETECTED"
                    elif len(people) > 1:
                        body_ok, body_msg = False, "MORE THAN ONE PERSON IN VIEW"
                    else:
                        c = people[0].conf
                        need = [0, 5, 6, 11, 12, 15, 16]
                        body_ok = bool((c[need] > 0.5).all())
                        body_msg = "full body visible" if body_ok else "HEAD-TO-TOE NOT VISIBLE"
                scen = SCENARIOS[scen_i]
                variant = VARIANTS[scen][var_i % len(VARIANTS[scen])]
                view = frame.copy()
                counts = counts_for(vid)
                cv2.rectangle(view, (0, 0), (view.shape[1], 150), (25, 25, 25), -1)
                cv2.putText(view, f"{vid}   class: {scen}   variant: {variant}", (16, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(view, INSTRUCTIONS[scen], (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (200, 200, 200), 1, cv2.LINE_AA)
                cv2.putText(view, "  ".join(f"{s}:{counts[s]}" for s in SCENARIOS), (16, 106),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 220, 255), 1, cv2.LINE_AA)
                cv2.putText(view, "1-5 class  V variant  SPACE record  P replay  X delete  Q quit",
                            (16, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
                if body_msg:
                    cv2.putText(view, body_msg, (16, view.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (60, 220, 60) if body_ok else (0, 0, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, view)
                key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if ord("1") <= key <= ord(str(len(SCENARIOS))):
                scen_i, var_i = key - ord("1"), 0
            elif key == ord("v"):
                var_i += 1
            elif key == ord("x") and last_clip and last_clip.exists():
                last_clip.unlink()
                remove_from_manifest(str(last_clip.relative_to(DATA)))
                print(f"[collect] deleted {last_clip.name}")
                last_clip = None
            elif key == ord("p") and last_clip and last_clip.exists():
                replay(last_clip, win)
            elif key == ord(" "):
                scen = SCENARIOS[scen_i]
                variant = VARIANTS[scen][var_i % len(VARIANTS[scen])]
                last_clip = record(cam, audio, win, vid, scen, variant, fps, args)
    finally:
        cam.release()
        cv2.destroyAllWindows()


def record(cam, audio, win, vid, scen, variant, fps, args):
    for k in (3, 2, 1):
        t0 = time.perf_counter()
        audio.sfx("beep")
        while time.perf_counter() - t0 < 1.0:
            f, _, _ = cam.read()
            cv2.putText(f, str(k), (f.shape[1] // 2 - 40, f.shape[0] // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 220, 255), 8, cv2.LINE_AA)
            cv2.imshow(win, f)
            cv2.waitKey(10)
    seconds = args.cue_seconds if scen == "freeze_cue" else args.seconds
    cue = round(random.uniform(2.0, seconds - 2.5), 2) if scen == "freeze_cue" else None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    clip_id = f"{vid}_{scen}_{variant}_{stamp}"
    out_dir = VIDEOS / scen
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{clip_id}.mp4"
    w, h = cam.size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t0 = time.perf_counter()
    last, frames, cued = -1, 0, False
    while time.perf_counter() - t0 < seconds:
        f, _, n = cam.read()
        if n == last:
            time.sleep(0.002)
            continue
        last = n
        writer.write(f)
        frames += 1
        el = time.perf_counter() - t0
        if cue is not None and not cued and el >= cue:
            audio.sfx("red")
            cued = True
        view = f.copy()
        cv2.circle(view, (40, 40), 16, (0, 0, 255), -1)
        cv2.putText(view, f"REC {el:4.1f}/{seconds:.0f}s", (66, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (0, 0, 255), 2, cv2.LINE_AA)
        if cued:
            cv2.putText(view, "FREEZE!", (w // 2 - 160, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 3,
                        (0, 0, 255), 6, cv2.LINE_AA)
        cv2.imshow(win, view)
        cv2.waitKey(1)
    writer.release()
    dur = time.perf_counter() - t0
    real_fps = frames / dur
    if abs(real_fps - fps) > 1.5:   # rewrite header fps so playback time is real time
        fix(path, real_fps)
    audio.sfx("green")
    append_csv(MANIFEST, {"clip_file": str(path.relative_to(DATA)), "clip_id": clip_id,
                          "volunteer_id": vid, "label": scen, "variant": variant,
                          "fps": f"{real_fps:.2f}", "frames": frames, "duration_s": f"{dur:.2f}",
                          "cue_s": "" if cue is None else cue,
                          "recorded_at": datetime.now().isoformat(timespec="seconds")}, MANIFEST_COLS)
    print(f"[collect] saved {path.name}  ({frames} frames, {real_fps:.1f} fps)")
    return path


def fix(path, fps):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        wr.write(f)
    wr.release()


def replay(path, win):
    cap = cv2.VideoCapture(str(path))
    delay = int(1000 / max(1.0, cap.get(cv2.CAP_PROP_FPS) or 30))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        cv2.putText(f, "REPLAY", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
        cv2.imshow(win, f)
        if (cv2.waitKey(delay) & 0xFF) in (27, ord("q")):
            break
    cap.release()


if __name__ == "__main__":
    main()
