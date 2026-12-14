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
python play.py --sensitivity strict  # relaxed (default) | normal | strict | extreme
python play.py --fullscreen --lock-exposure
```

The camera image fills the whole window (16:9, no side panel). Press **W** for
fullscreen, **H** for the key list, and **TAB** for the details panel.

Game flow:
1. **LOBBY:** everyone the camera sees gets a number. Press that number (or
   click the person, or tap them on the phone) to switch them between
   **player** and **watcher**. **0** picks everyone.
2. **LOCK:** press **L** (or just **S**, which locks and starts). From then on only
   the locked players are followed and judged. People walking by, watchers,
   posters and photos are ignored, and a newcomer can never take over a player's spot.
   **L** again unlocks so you can change the picks.
3. **CALIBRATE:** everyone holds still for 3 s.
4. **GET READY:** 3-2-1 countdown.
5. **GREEN / RED** rounds until everyone is out or finished.
6. **GAME OVER:** **S** plays again with the same locked players, and **B** goes back to the lobby.

The bottom of the screen always shows the two or three keys that matter at that moment.

### Who calls RED LIGHT (press **A** to switch live)

| Mode | Behaviour |
|---|---|
| MANUAL | The operator presses SPACE. Best with a live host on a mic. |
| RANDOM | Random green and red durations (`--green-min/max`, `--red-min/max`). |
| SMART | AI caller. It watches how fast players are moving and is more likely to stop while they're mid-stride. Never earlier than `--green-min`, always by `--green-max`, and still random, so players can't learn the pattern. |

SPACE always works as an override.

### Phone remote
The game runs a small web page on the laptop. Connect your phone to the
**same Wi-Fi or hotspot**, press **H** in the game, open the address it shows
(for example `192.168.1.13:8765`) in the phone browser, and type the 4-digit PIN.
There's no app to install.

- In the lobby, tap each person to make them a player, then **Lock & start**.
- Tap the **red / green lamp** to call it.
- When a player is flagged, the phone vibrates and shows the camera's evidence photo with **Out** and **Let off** buttons.
- The page also has per-player out / back in / safe, the caller mode, strictness, the music picker, start / end / recalibrate, and a review on/off toggle.

The first time, Windows Firewall asks whether Python may use the network: allow
it on **private** networks. A new PIN is made every run (`--pin 1234` to fix
it, `--no-remote` to turn it off). After 8 wrong PINs a phone is locked out
for a minute. Venue Wi-Fi often blocks phone-to-laptop traffic, so a phone
hotspot with the laptop joined to it is the most reliable setup.

### Music
The club's own game song, `assets/music/red_light_green_light.mp3`, comes with
the repo and plays first. Four original tracks are also built in and made on the
first run:

| Track | Feel |
|---|---|
| neon sprint | 128 BPM bright chiptune-pop, the default |
| tiptoe | 104 BPM sneaky pizzicato, builds suspense |
| final dash | 150 BPM driving arcade, for the last rounds |
| island groove | 116 BPM light marimba, beach-fest feel |

Your own songs: put mp3/wav files in `assets/music/` (they're never committed)
or pass `--music file_or_folder`. They come first in the list, before the
built-ins. Pick any track from the phone, or press **M** for the next one.

- RED **pauses** the song and GREEN **resumes** it from the same spot.
- Every round the music gets 4% faster, up to 1.4x (`--speedup 0`
  turns this off).
- A Windows voice calls out "Red light!", "Green light!",
  "Player 3, did you move?" and "Player 3 is out!" (`--no-voice` for tones only).

Commercial songs (film or series soundtracks, chart hits) need a public-performance licence
for a public event. In India that's IPRS / PPL, usually arranged by the venue.
Royalty-free sources: YouTube Audio Library, Pixabay Music, and Kevin MacLeod
(incompetech.com, CC-BY, credit required).

### Sensitivity presets (press `[` `]` live)

| Preset | Smallest movement caught | Grace after RED | Use for |
|---|---|---|---|
| relaxed | ~3 cm, larger area | 0.7 s | default; kids, big crowds, poor light |
| normal | ~1.5 cm (a hand shift) | 0.5 s | experienced players |
| strict | ~1 cm (a finger or hand twitch) | 0.4 s | finals |
| extreme | ~0.6 cm | 0.3 s | demo / show-off; may catch heavy breathing |

### Operator keys

| Key | Action |
|---|---|
| 1–9 / click (lobby) | person is player / watcher |
| 0 (lobby) | everyone / no one |
| L | lock / unlock the picked players |
| S | start (locks first if needed); after game over, play again |
| SPACE | call red ↔ green |
| A | caller mode: manual / random / smart |
| M | next song |
| [ ] | sensitivity down / up |
| Y / N | flagged player: out / let off |
| 1–9 then E / V / F (in game) | select player → eliminate / revive / finished |
| R | operator review on/off (off = instant elimination) |
| C | recalibrate |
| D | debug view (moving pixels in red, body outline in cyan) |
| G | end game now |
| B | back to lobby (players stay locked) |
| H | show / hide the key list (also shows the phone address and PIN) |
| TAB | details panel |
| W | fullscreen on / off |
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
  audio.py              music playlist (pause/resume/speed), effects, voice callouts
  music_gen.py          original built-in background tracks (NumPy synth)
  remote.py             phone remote web server (PIN, command queue)
  remote_page.html      the phone control page
  ui.py                 signage-style drawing helpers
  features.py           shared feature extraction (offline == live)
  dataset.py            clip discovery, labels, pose cache
  mlkit.py              NumPy fallback model, splits, metrics
  config.py             paths, classes, sensitivity presets
tests/                  synthetic single- and multi-player tests
docs/DATASET_SPEC.md    dataset specification v2
redlight_greenlight/    earlier prototype (kept for reference)
```
