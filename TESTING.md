# Testing guide for club members

Thanks for testing! The goal is to find out where the game is **unfair**:
people flagged while frozen (false alarm), or people moving without being
caught (miss). About 20 minutes is enough.

## 1. Setup (once)

You need Python 3.10 or newer and a webcam.

```powershell
git clone <repo-url>
cd Red_Light_Green_Light
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python tests/test_motion.py     # should end with  FAILURES: 0
python tests/test_multiplayer.py
```

On Windows, if `pip` is blocked, use `python -m pip install -r requirements.txt`.

## 2. Camera setup

- The laptop or webcam on a table, chest height or higher, **3–6 m** from the players.
- Every player's **whole body, head to feet**, must be visible.
- Good light, with no bright window behind the players.

## 3. Run

```powershell
python play.py --start-delay 8          # press S, then 8 s to get into position
python play.py --mode smart --start-delay 8
```

Press **S** to register players. Everyone holds still for the 3 s calibration,
then play. **D** shows the debug view (moving pixels in red). **Q** quits.

## 4. Test checklist

Try each one and note what happened:

| # | Test | Expected |
|---|---|---|
| 1 | 1 player freezes properly for a whole RED | not flagged |
| 2 | Freeze mid-stride or with arms up | not flagged |
| 3 | During RED, slowly turn your head | flagged on normal |
| 4 | During RED, twitch one hand | flagged on strict (`]` key) |
| 5 | During RED, wiggle one finger | flagged on strict / extreme |
| 6 | 2–4 players; only ONE moves during RED | only that player flagged |
| 7 | An "out" player walks past behind or in front of frozen players | nobody else flagged |
| 8 | Lights switched on or off during RED | no flags ("scene changed" message is fine) |
| 9 | SMART mode (A key): does RED feel unpredictable? | yes |
| 10 | Your own music: put an mp3 in `assets/music/`, then **M** | plays, pauses on RED, resumes on GREEN |

## 5. Report

Open a GitHub issue with the **Test feedback** template, or send the
organiser:
- the test number, what happened, and what you expected
- sensitivity preset, number of players, distance to camera, lighting
- the evidence photo from `snapshots/` (only with the permission of the person in it)
- the FPS shown in the side panel, and your laptop model

Please don't upload videos or photos of people without their consent.
