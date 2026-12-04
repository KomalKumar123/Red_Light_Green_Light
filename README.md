# Red Light / Green Light

A webcam movement game for GITAM Shore Fest (GUSAC). Players move during
GREEN LIGHT and freeze on RED LIGHT. The camera catches anyone who moves,
**down to about 1 cm on the strict setting**, and shows evidence of
what moved and by how much.

## How the detection works

```
camera (30 fps) ─┬─► pose thread (YOLO pose + tracker) ─► who is where, skeletons
                 │
                 └─► freeze judge, every frame, per player:
                       1. POSE channel   keypoints vs. the frozen reference pose,
                                         in units of each player's measured jitter
                       2. PIXEL channel  inside the player's own body outline:
                                         brightness change (vs. camera noise)
                                         AND optical-flow displacement >= N cm
                     ─► flagged if either channel stays over its threshold
```

- **Thresholds are in centimetres.** They're converted per player using their torso length, so near and far players face the same rule.
- **A calibration freeze at the start** measures the camera's noise and each player's keypoint jitter.
- **Things that should not count are ignored:** natural sway (thanks to optical flow), auto-exposure and lighting drift (corrected from the background), neighbours moving, people walking in front, and eliminated players walking away.
- **Operator review:** a flag shows a photo with the moving pixels in red ("right hand moved ~1.8 cm"). The operator presses Y (out) or N (forgive). Evidence photos are saved in `snapshots/`.

## Setup

```powershell
pip install -r requirements.txt
```

The pose model is already in `models/yolov8s-pose.pt`.

## Play

```powershell
python play.py                       # operator calls RED with SPACE
python play.py --mode smart          # AI caller (see below)
python play.py --mode random         # random timings
python play.py --music my_songs/     # your own song or folder (mp3/wav)
python play.py --sensitivity strict  # relaxed | normal | strict | extreme
python play.py --fullscreen --lock-exposure
```

Game flow:
1. **LOBBY:** players stand in view, full body visible. Press **S**.
2. **CALIBRATE:** everyone holds still for 3 s.
3. **GET READY:** 3-2-1 countdown.
4. **GREEN / RED** rounds until everyone is out or finished.

### Who calls RED LIGHT (press **A** to switch live)

| Mode | Behaviour |
|---|---|
| MANUAL | The operator presses SPACE. Best with a live host on a mic. |
| RANDOM | Random green and red durations (`--green-min/max`, `--red-min/max`). |
| SMART | AI caller. It watches how fast players are moving and is more likely to stop while they're mid-stride. Never earlier than `--green-min`, always by `--green-max`, and still random, so players can't learn the pattern. |

SPACE always works as an override.

### Music
Put songs in `assets/music/` or pass `--music file_or_folder`. Press **M** for the next song.
RED **pauses** the song and GREEN **resumes** it from the same spot.
On Windows, mp3 and wav play without any extra install.

### Sensitivity presets (press `[` `]` live)

| Preset | Smallest movement caught | Grace after RED | Use for |
|---|---|---|---|
| relaxed | ~3 cm, larger area | 0.7 s | kids, big crowds, poor light |
| normal | ~1.5 cm (a hand shift) | 0.5 s | default |
| strict | ~1 cm (a finger or hand twitch) | 0.4 s | finals |
| extreme | ~0.6 cm | 0.3 s | demo / show-off; may catch heavy breathing |

### Operator keys

| Key | Action |
|---|---|
| S | register players / new game |
| SPACE | call red ↔ green |
| A | caller mode: manual / random / smart |
| M | next song |
| [ ] | sensitivity down / up |
| Y / N | confirm / forgive the flagged player |
| 1–9 then E / V / F | select player → eliminate / revive / finished |
| R | operator review on/off (off = instant elimination) |
| C | recalibrate |
| D | debug view (moving pixels in red, body outline in cyan) |
| G | end game now |
| L | back to lobby |
| H | hide help |
| Q | quit |

## Event setup tips
- Camera on a **tripod**, chest height or higher, at the finish line facing the players, about 4–8 m back. Any bump to the camera is detected and the reference re-locks.
- Even, bright light. Avoid windows behind the players. Use `--lock-exposure` if the image keeps changing brightness.
- Space players at least an arm's length apart. Up to 6 by default (`--players`).
- The finish is judged by the operator: select a player's number, then press **F**.
- CPU only: pose runs at about 4–5 fps, while the pixel judge runs at the full 30 fps. A GPU (`--device 0`) or `--imgsz 480` speeds up pose.
- Run a test round on the real setup and check the debug view (**D**).

## Testing without a crowd

```powershell
python tests/test_motion.py        # single player: sway, lights, 1-2 cm hand, finger, step
python tests/test_multiplayer.py   # neighbour moves, neighbour walks off, someone walks in front
python play.py --video friends.mp4 # run the whole game on a recorded video
```

## Dataset and ML (see `docs/DATASET_SPEC.md`)

```powershell
python collect_data.py --volunteer P001   # record labelled clips
python extract_features.py                # -> data/processed/movement_features.csv
python train_model.py                     # -> models/movement_classifier.joblib + training_report.md
python evaluate_detector.py               # score each sensitivity preset on your clips
python predict_webcam.py                  # live classifier demo
python play.py --ml                       # show class labels in the game
```

Classes: `still`, `micro_movement`, `limb_movement`, `locomotion`, plus `freeze_cue` recordings for reaction time. The spec explains why these replace the v1 classes.

The **freeze decision is measured, not learned.** No classifier trained on a few hundred clips can measure a 1 cm movement reliably, but a calibrated reference comparison can, and it explains every elimination. The recorded dataset is used to (a) train the movement-type classifier your spec asked for and (b) tune and verify the detector's sensitivity presets with `evaluate_detector.py`.

> **Windows Smart App Control** can block recently installed compiled
> modules (it blocked `lap` and parts of scikit-learn on the dev laptop).
> The project avoids `lap` with its own tracker, and `train_model.py` falls
> back to a built-in NumPy tree ensemble if scikit-learn can't load.

## Project layout

```
play.py                 the game
collect_data.py         record volunteer clips
extract_features.py     clips -> feature CSV
train_model.py          classifier + evaluation report
evaluate_detector.py    tune / verify the freeze detector on clips
predict_webcam.py       classifier live demo
rlgl/
  motion.py             precise freeze judge (pose + pixel channels)
  pose.py               YOLO pose, tracker, background pose thread
  game.py               game state machine, review, rendering
  audio.py              music playlist (pause/resume) + sound effects
  features.py           shared feature extraction (offline == live)
  dataset.py            clip discovery, labels, pose cache
  mlkit.py              NumPy fallback model, splits, metrics
  config.py             paths, classes, sensitivity presets
tests/                  synthetic single- and multi-player tests
docs/DATASET_SPEC.md    dataset specification v2
redlight_greenlight/    earlier prototype (kept for reference)
```
