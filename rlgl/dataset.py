"""Clip discovery, frame labelling and cached pose tracks for recorded data."""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, DATA, PROCESSED, SETTLING, V1_TO_V2, VIDEOS

SCENARIOS = CLASSES + ["freeze_cue"]
POSE_CACHE = PROCESSED / "pose_cache"
SETTLE_S = 0.8     # after the freeze cue, frames are "settling" for this long


@dataclass
class Clip:
    path: Path
    clip_id: str
    volunteer_id: str
    scenario: str          # one of SCENARIOS
    variant: str = ""
    cue_s: float = None    # freeze_cue only

    def label_at(self, t):
        """Ground-truth label for a frame at time t (s from clip start)."""
        if self.scenario != "freeze_cue":
            return self.scenario
        if self.cue_s is None:
            return None
        if t < self.cue_s:
            return "locomotion"
        if t < self.cue_s + SETTLE_S:
            return SETTLING
        return "still"


def _manifest():
    m = {}
    p = DATA / "manifest.csv"
    if p.exists():
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                m[Path(r["clip_file"]).name] = r
    return m


def parse_name(name):
    """P001_<scenario>_<variant>_<timestamp>.mp4 (v2) or
    P001_<v1class>_<timestamp>.mp4 (v1 spec)."""
    stem = Path(name).stem
    m = re.match(r"(P\d{3})_(.+)$", stem)
    if not m:
        return None
    vid, rest = m.groups()
    for s in sorted(SCENARIOS, key=len, reverse=True):
        if rest.startswith(s + "_"):
            tail = rest[len(s) + 1:]
            variant = re.sub(r"_?\d{8}_\d{6}.*$", "", tail)
            return vid, s, variant
    for old, new in V1_TO_V2.items():
        if rest.startswith(old + "_"):
            return vid, new, old
    return None


def list_clips(root=VIDEOS):
    man = _manifest()
    clips = []
    for p in sorted(Path(root).rglob("*.mp4")):
        parsed = parse_name(p.name)
        if parsed is None:
            print(f"[dataset] skipping unrecognised file name: {p.name}")
            continue
        vid, scen, variant = parsed
        row = man.get(p.name, {})
        cue = row.get("cue_s") or None
        clips.append(Clip(p, p.stem, vid, scen, row.get("variant") or variant,
                          float(cue) if cue else None))
    return clips


def pose_track(clip, estimator, force=False, cache_dir=None):
    """Largest person per frame, cached as .npz next to the CSV.

    Returns dict(times, boxes (T,4), kpts (T,17,2), conf (T,17), valid (T,),
    width, height, fps).
    """
    root = Path(cache_dir) if cache_dir else POSE_CACHE
    root.mkdir(parents=True, exist_ok=True)
    cache = root / f"{clip.clip_id}.npz"
    if cache.exists() and not force and cache.stat().st_mtime >= clip.path.stat().st_mtime:
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    cap = cv2.VideoCapture(str(clip.path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times, boxes, kpts, conf, valid = [], [], [], [], []
    w = h = 0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        people = estimator(frame)
        times.append(i / fps)
        if people:
            p = max(people, key=lambda q: q.area)
            boxes.append(p.box)
            kpts.append(p.kpts)
            conf.append(p.conf)
            valid.append(True)
        else:
            boxes.append(np.zeros(4, np.float32))
            kpts.append(np.zeros((17, 2), np.float32))
            conf.append(np.zeros(17, np.float32))
            valid.append(False)
        i += 1
    cap.release()
    d = dict(times=np.array(times, np.float32), boxes=np.array(boxes, np.float32).reshape(-1, 4),
             kpts=np.array(kpts, np.float32).reshape(-1, 17, 2),
             conf=np.array(conf, np.float32).reshape(-1, 17), valid=np.array(valid, bool),
             width=np.array(w), height=np.array(h), fps=np.array(fps))
    np.savez_compressed(cache, **d)
    return d


def iter_frames(clip):
    cap = cv2.VideoCapture(str(clip.path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()
