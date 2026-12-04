# Red Light / Green Light: Dataset Specification v2

GITAM Shore Fest, GUSAC. This replaces v1 (the Word document
`GITAM_ShoreFest_RedLightGreenLight_Dataset_Documentation.docx`). The goal,
consent rules and privacy rules from v1 are unchanged. The movement classes,
recording protocol and evaluation have been revised for the game's real
question: **did this player move when they had to freeze?**

## 1. Why the classes changed

| v1 class | Problem for this game | v2 |
|---|---|---|
| `standing_still` | Implies an upright pose. RED catches people mid-step, leaning or arms up, and those poses must also count as still, or the model learns "unusual pose = moving". | `still`, recorded in several poses |
| `walking`, `running` | The game treats both the same (both banned in RED, both fine in GREEN). Running indoors is also a safety risk. | merged into `locomotion` (speed kept as a *variant*) |
| `body_movement` | Mixes a finger twitch with an arm swing. Catching **very small** movements is the main requirement, so they need their own class. | split into `micro_movement` and `limb_movement` |
| (none) | Nothing captured the moment of stopping, which is where most false eliminations come from. | new `freeze_cue` recording → `settling` frames |

## 2. Classes (ordered from least to most movement)

| Label | Definition | Variants (record each) |
|---|---|---|
| `still` | Frozen in any pose. Only involuntary motion: breathing, blinking, natural balance sway (< ~1 cm). | `upright`, `mid_stride`, `arms_up`, `crouch`, `one_leg`, `leaning` |
| `micro_movement` | Small **deliberate** movement of one body part, about 0.5–3 cm. Feet planted. | `finger`, `hand_flick`, `head_nod`, `head_turn`, `shoulder_shrug`, `toe_tap` |
| `limb_movement` | Clear deliberate movement in place. Feet stay planted. | `arm_swing`, `arm_raise`, `lean`, `torso_turn`, `weight_shift`, `foot_lift` |
| `locomotion` | Feet move to a new place. | `step`, `walk`, `side_step`, `walk_back`, `jog` |
| `settling` *(derived)* | First 0.8 s after a freeze cue. Kept in the CSV, excluded from training by default. | — |

Labelling rules:
- Breathing, blinking and natural sway are **still**. If you're unsure whether a movement was deliberate, re-record the clip.
- A foot that lifts and comes back down in the same spot is `limb_movement/foot_lift`. A foot that lands somewhere new is `locomotion/step`.
- `micro_movement` clips: start still, then make 3–5 small movements during the clip.

## 3. Recording protocol

1. Explain the project and get informed consent. `collect_data.py` asks for this and logs only the anonymous ID and date to `data/consent_log.csv`.
2. Use anonymous IDs only (`P001`, `P002`, …). No names, phone numbers or roll numbers anywhere.
3. Fix the camera on a tripod at chest height or higher, about 3–6 m away. Frame the volunteer head to toe. The tool warns when the full body isn't visible or when more than one person is in view.
4. Per volunteer, the target is about **27 clips (~5 minutes of recording)**:

   | Scenario | Clips | Length |
   |---|---|---|
   | `still` | 6 (one per variant) | 5 s |
   | `micro_movement` | 6 | 5 s |
   | `limb_movement` | 6 | 5 s |
   | `locomotion` | 5 | 5 s |
   | `freeze_cue` | 4 (walk ×3, jog ×1) | 7 s |

   With 10–20 volunteers that's about 270–540 clips.
5. **freeze_cue:** the volunteer walks or jogs normally. A beep sounds at a random time between 2 s and 4.5 s, and they freeze until the clip ends. The cue time is saved in `data/manifest.csv`. Frames are labelled automatically: `locomotion` before the cue, `settling` for 0.8 s, then `still`.
6. Vary the distance a little (near, middle, far), the clothing, and the angle (facing the camera, side-on). Keep the camera itself fixed within a session.
7. Lighting: even and bright. Avoid strong backlight. Nobody should walk behind or in front of the volunteer.
8. Safety: jog only inside a marked, clear area, never towards the camera or other people.
9. Review clips with **P** (replay) and remove bad ones with **X** (delete).
10. Raw video stays on the project laptop, accessible only to the team. Agree a deletion date and record it in the team's notes.

## 4. Files and naming

```
data/
├── videos/<scenario>/<ID>_<scenario>_<variant>_<YYYYMMDD_HHMMSS_micro>.mp4
├── manifest.csv           clip_file, clip_id, volunteer_id, label, variant, fps,
│                          frames, duration_s, cue_s, recorded_at
├── consent_log.csv        volunteer_id, date, consent
└── processed/
    ├── pose_cache/*.npz   cached pose results per clip
    └── movement_features.csv
```

Example: `P001_micro_movement_finger_20261205_143015_123456.mp4`.
v1 file names (`P001_walking_<timestamp>.mp4`) are still read and mapped
(`walking`/`running` → `locomotion`, `body_movement` → `limb_movement`).

## 5. Feature CSV schema

One row per frame with a detected person. Pose comes from YOLO pose (COCO-17), which includes the 13 landmarks from v1.

| Column | Meaning |
|---|---|
| `clip_id`, `volunteer_id`, `scenario`, `variant`, `frame_index`, `time_s`, `label` | metadata |
| `<lm>_x`, `<lm>_y` | image-normalised position (kept for compatibility, **not** used for training because they encode where someone stood) |
| `<lm>_visibility` | keypoint confidence |
| `<lm>_rx`, `<lm>_ry` | position relative to the hip centre, in torso lengths (pose shape) |
| `<lm>_delta` | body-relative speed of the landmark (torso lengths / s) |
| `mean_/upper_body_/lower_body_displacement` | as in v1, in torso lengths / s |
| `hand_`, `head_`, `foot_displacement` | fastest hand, head and foot |
| `hip_speed`, `hip_dy`, `box_height_change` | whole-body travel, bounce, approach |
| `pixel_motion` | share of the person's box whose pixels changed since the last frame |
| `w05_*`, `w15_*` | statistics over the last 0.5 s and 1.5 s (mean/max motion, hip travel, bounce, step rhythm) |

Changes from v1:
- **No `z`.** YOLO pose is 2D. MediaPipe has no build for the Python version on the club laptop, and its z value is unreliable from a single camera anyway.
- Speeds are per second and in torso lengths, so they don't depend on frame rate or distance.

## 6. Evaluation

There are two separate pieces:

1. **The freeze detector** (`evaluate_detector.py`): the measurement-based judge the game actually uses. Every clip is replayed as if RED were called, for each sensitivity preset. Reported:
   - false-alarm rate on `still` clips (target ≤ 5%)
   - alarm rate right after a freeze cue (tells you whether the grace period is long enough)
   - detection rate for micro, limb and locomotion clips
   
   It then recommends a preset.
2. **The movement classifier** (`train_model.py`): Random Forest (or the built-in fallback). Reported:
   - clip-wise hold-out (development baseline)
   - **volunteer-wise cross-validation** (whole people held out; use this for decisions)
   - per-class precision, recall and F1
   - confusion matrix
   - false movement alerts on still frames
   - time to detect movement
   - time to confirm a freeze

Don't rely on accuracy alone. Before the event, check false alarms on the real fest camera setup.

## 7. Checklist

- [ ] Consent logged for every volunteer; anonymous IDs only
- [ ] All 5 scenarios recorded per volunteer, every variant covered
- [ ] Still clips include unusual poses (mid-stride, arms up, crouch)
- [ ] Classes reasonably balanced (`train_model.py` prints the counts)
- [ ] Full body visible; one person per clip; clips replayed and checked
- [ ] No unsafe running
- [ ] Raw video access restricted; deletion date agreed
- [ ] Test results use volunteers who were not in training
- [ ] `evaluate_detector.py` run on footage from the **actual** event camera before live games
