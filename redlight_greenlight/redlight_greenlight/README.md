# Red Light / Green Light – Squid Game movement detector

YOLO pose tracks up to 5 players through a webcam. When the music stops (RED),
anyone whose body moves is OUT.

## Setup (once, needs internet to download packages + the YOLO model)

```bash
python -m venv venv
# Windows:   venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py            # manual mode (you press SPACE)
python main.py --auto     # automatic random start/stop
```

If the camera doesn't open: `python main.py --camera 1`
If it's laggy (no GPU): `python main.py --model yolov8n-pose.pt`

## How to play

1. Everyone stands in view of the camera, **full body visible**, spread apart.
2. Press **S** – the people seen at that moment (max 5) become P1..P5 (left to right).
3. GREEN: music plays, players move. RED: music stops, players freeze.
4. Moving during RED = OUT (red box). A photo is saved in `snapshots/` as proof.

| Key | Action |
|-----|--------|
| S | start game (from lobby) / back to lobby after game over |
| SPACE | switch green <-> red (works in both modes) |
| M | switch AUTO <-> MANUAL |
| D | debug: show each player's movement score during RED |
| L | back to lobby |
| Q / Esc | quit |

## Auto mode
Green lasts a random 2–6 s, red a random 2–5 s (change with
`--green-min --green-max --red-min --red-max`). No countdown is shown, so it's unpredictable.

## Tuning (do a test round before the event!)
Press **D** during RED to see `score/threshold` per player.

| Problem | Fix |
|---------|-----|
| People get OUT while standing still | `--sensitivity 0.18` (higher = more forgiving), `--confirm-frames 3`, `--no-head` |
| Real movement is missed | `--sensitivity 0.08`, `--grace 0.1` |
| Too harsh right after the stop | raise `--grace 0.5` (time to settle). `--grace 0` = strict from the instant of stop |

Movement is measured on shoulders, elbows, wrists, hips, knees, ankles and (nose/ears),
relative to body size. Fine finger movement and facial expressions are **not** detected.

## Your own music
Put `music.mp3` (or `.wav` / `.ogg`) in `assets/`, or use `--music path/to/file`.
Without one, a simple built-in tune is generated.

## Tips
- Camera at chest height or higher, 3–5 m back, even bright lighting, plain background.
- Plain, non-baggy clothes track better. Keep players from overlapping.
- If YOLO swaps someone's ID, the game re-links them to the nearest lost player.
