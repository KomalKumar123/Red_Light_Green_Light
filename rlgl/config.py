"""Paths and sensitivity presets.

All movement thresholds are expressed in *real-world* units (centimetres)
and converted to pixels per player using the player's torso length, so a
player 2 m from the camera and one 6 m away are judged by the same rule.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"
SNAPSHOTS = ROOT / "snapshots"
DATA = ROOT / "data"
VIDEOS = DATA / "videos"
PROCESSED = DATA / "processed"

DEFAULT_POSE_MODEL = MODELS / "yolov8s-pose.pt"
DEFAULT_CLASSIFIER = MODELS / "movement_classifier.joblib"

# Movement taxonomy v2 (ordered from least to most movement). See
# docs/DATASET_SPEC.md for why this replaces the v1 classes
# (standing_still / walking / running / body_movement).
CLASSES = ["still", "micro_movement", "limb_movement", "locomotion"]
# `settling` frames (the moment between "RED LIGHT" and a full stop) only
# come from freeze_cue recordings; they are kept in the CSV but excluded
# from training by default.
SETTLING = "settling"
VARIANTS = {
    "still": ["upright", "mid_stride", "arms_up", "crouch", "one_leg", "leaning"],
    "micro_movement": ["finger", "hand_flick", "head_nod", "head_turn", "shoulder_shrug", "toe_tap"],
    "limb_movement": ["arm_swing", "arm_raise", "lean", "torso_turn", "weight_shift", "foot_lift"],
    "locomotion": ["step", "walk", "side_step", "walk_back", "jog"],
    "freeze_cue": ["walk_then_freeze", "jog_then_freeze"],
}
# v1 -> v2 mapping, for anyone with clips recorded under the old spec
V1_TO_V2 = {"standing_still": "still", "walking": "locomotion",
            "running": "locomotion", "body_movement": "limb_movement"}

# Average adult torso (mid-shoulder to mid-hip) length. Used only to turn
# pixels into approximate centimetres; it does not need to be exact.
TORSO_CM = 50.0


@dataclass(frozen=True)
class Sensitivity:
    name: str
    min_move_cm: float   # pixel channel: smallest displacement that counts
    blob_cm2: float      # pixel channel: smallest moving area that counts
    pixel_k: float       # pixel channel: brightness change, in camera-noise sigmas
    pose_cm: float       # pose channel: keypoint displacement floor
    pose_z: float        # pose channel: displacement, in calibrated jitter sigmas
    confirm_s: float     # movement must persist this long (and >= 2 samples)
    grace: float         # seconds after RED is called before judging starts


PRESETS = [
    #             name       move  blob   k    pose  z    confirm grace
    Sensitivity("relaxed",  3.0,  60.0, 7.0,  9.0, 8.0, 0.35,   0.70),
    Sensitivity("normal",   1.5,  18.0, 6.0,  5.0, 6.0, 0.20,   0.50),
    Sensitivity("strict",   1.0,   8.0, 5.0,  3.5, 5.0, 0.12,   0.40),
    Sensitivity("extreme",  0.6,   3.0, 4.5,  2.5, 4.0, 0.06,   0.30),
]
PRESET_NAMES = [p.name for p in PRESETS]


def preset(name: str) -> Sensitivity:
    for p in PRESETS:
        if p.name == name:
            return p
    raise ValueError(f"unknown sensitivity {name!r}; choose from {PRESET_NAMES}")
