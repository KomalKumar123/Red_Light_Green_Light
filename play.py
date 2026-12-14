#!/usr/bin/env python3
"""Red Light / Green Light - run the game.

    python play.py                          # operator presses SPACE to call RED
    python play.py --mode smart             # AI caller: stops when players move fast
    python play.py --mode random            # random green/red timings
    python play.py --music my_songs/       # your own song or folder (mp3/wav)
    python play.py --sensitivity strict     # relaxed | normal | strict | extreme

Phone remote: the game prints (and shows on the H help screen) a URL and a
4-digit PIN. Open it on a phone on the same Wi-Fi / hotspot.
"""
import argparse
import time

import cv2

from rlgl.audio import Audio
from rlgl.camera import Camera, VideoCamera
from rlgl.config import DEFAULT_CLASSIFIER, DEFAULT_POSE_MODEL, PRESET_NAMES
from rlgl.game import Game
from rlgl.pose import PoseEstimator, PoseWorker

WIN = "Red Light / Green Light"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", default=None, help="play a recorded video instead of the webcam (testing)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--model", default=str(DEFAULT_POSE_MODEL), help="YOLO pose weights")
    p.add_argument("--imgsz", type=int, default=640, help="pose input size (480 = faster)")
    p.add_argument("--device", default=None, help="cpu, 0 (GPU) ...")
    p.add_argument("--players", type=int, default=6, help="max players to register")
    p.add_argument("--sensitivity", default="relaxed", choices=PRESET_NAMES,
                   help="start level; change live with [ and ]")
    p.add_argument("--mode", default="manual", choices=["manual", "random", "smart"],
                   help="who calls RED LIGHT (switch live with A)")
    p.add_argument("--auto", action="store_const", const="random", dest="mode",
                   help="same as --mode random")
    p.add_argument("--green-min", type=float, default=3.0)
    p.add_argument("--green-max", type=float, default=7.0)
    p.add_argument("--red-min", type=float, default=3.0)
    p.add_argument("--red-max", type=float, default=6.0)
    p.add_argument("--time-limit", type=float, default=0, help="seconds, 0 = no limit")
    p.add_argument("--start-delay", type=float, default=0,
                   help="seconds between pressing S and registering (solo testing)")
    p.add_argument("--calibrate", type=float, default=3.0, help="calibration freeze seconds (0 = skip)")
    p.add_argument("--no-review", action="store_true", help="eliminate instantly, no operator check")
    p.add_argument("--lock-exposure", action="store_true", help="disable camera auto-exposure")
    p.add_argument("--ml", action="store_true", help="show movement-class labels from the trained classifier")
    p.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    p.add_argument("--music", default=None,
                   help="song file or folder of songs (mp3/wav); default assets/music/")
    p.add_argument("--mute", action="store_true")
    p.add_argument("--no-voice", action="store_true", help="tones only, no spoken callouts")
    p.add_argument("--speedup", type=float, default=0.04,
                   help="music gets this much faster each round (0 = off, max 1.4x)")
    p.add_argument("--fullscreen", action="store_true", help="start fullscreen (toggle live with W)")
    p.add_argument("--no-remote", action="store_true", help="disable the phone remote")
    p.add_argument("--remote-port", type=int, default=8765)
    p.add_argument("--pin", default=None, help="fixed 4-digit phone PIN (default: random each run)")
    return p.parse_args(argv)


def main():
    args = parse_args()
    print("[init] loading pose model...")
    pose = PoseEstimator(args.model, imgsz=args.imgsz, device=args.device)
    classifier = None
    if args.ml:
        from rlgl.classifier import LiveClassifier
        classifier = LiveClassifier(args.classifier)
    if args.video:
        cam = VideoCamera(args.video)
    else:
        cam = Camera(args.camera, args.width, args.height, lock_exposure=args.lock_exposure)
    print(f"[init] camera {cam.size[0]}x{cam.size[1]}")
    game = Game(args, Audio(not args.mute, args.music, voice=not args.no_voice), classifier)
    remote = None
    if not args.no_remote:
        try:
            from rlgl.remote import Remote
            remote = Remote(args.remote_port, args.pin)
            game.remote_url, game.remote_pin = remote.url, remote.pin
        except OSError as e:
            print(f"[remote] disabled: port {args.remote_port} unavailable ({e})")
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    fullscreen = args.fullscreen

    def set_fullscreen(on):
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)

    if fullscreen:
        set_fullscreen(True)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            game.click(x, y)

    cv2.setMouseCallback(WIN, on_mouse)

    def handle(key):
        nonlocal fullscreen
        if key > 0 and key < 256 and chr(key).lower() == "w":
            fullscreen = not fullscreen
            set_fullscreen(fullscreen)
            return True
        return game.handle_key(key)

    worker = PoseWorker(pose, cam)
    t_pub = 0.0
    last, last_seq, t_prev = -1, -1, time.perf_counter()
    try:
        while True:
            frame, stamp, n = cam.read()
            if frame is None or n == last:
                if not handle(cv2.waitKey(2)):
                    break
                continue
            last = n
            people, seq = worker.latest()
            game.update(frame, people, stamp, pose_fresh=seq != last_seq)
            last_seq = seq
            game.pose_fps = 1000.0 / worker.ms if worker.ms else 0.0
            now = time.perf_counter()
            game.fps = 0.9 * game.fps + 0.1 / max(1e-3, now - t_prev)
            t_prev = now
            if remote is not None:
                for cmd, pid, value in remote.drain():
                    game.command(cmd, pid, value)
                if now - t_pub > 0.2:
                    remote.publish(game.state(), game.evidence_jpeg())
                    t_pub = now
            cv2.imshow(WIN, game.draw(frame))
            if not handle(cv2.waitKey(1)):
                break
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        worker.stop()
        if remote is not None:
            remote.close()
        game.audio.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
