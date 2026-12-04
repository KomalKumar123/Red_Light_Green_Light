"""Sound for the game.

Music (customisable): pass a file or a folder of .mp3/.wav files, or drop
them into assets/music/. On Windows the built-in MCI player is used (no
extra installs, mp3 + wav, real pause/resume so RED LIGHT pauses the song
and GREEN LIGHT resumes it). Elsewhere pygame is used if installed.
Sound effects are short generated tones.
"""
import math
import random
import struct
import sys
import wave
from pathlib import Path

from .config import ASSETS

RATE = 22050
MUSIC_DIR = ASSETS / "music"
MUSIC_EXT = {".mp3", ".wav", ".wma", ".m4a", ".aac", ".ogg"}


def _tone_file(path, notes, volume=0.4):
    samples = []
    for freq, dur in notes:
        n = int(RATE * dur)
        for i in range(n):
            env = max(0.0, min(1.0, i / (0.01 * RATE), (n - i) / (0.04 * RATE)))
            if freq <= 0:
                v = 0.0
            else:
                t = i / RATE
                v = 0.6 * math.sin(2 * math.pi * freq * t) + 0.25 * math.sin(4 * math.pi * freq * t)
            samples.append(int(32767 * volume * env * v))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(struct.pack("<%dh" % len(samples), *samples))


SOUNDS = {
    # original upbeat loop, used only when no music is supplied
    "music": [(523, .18), (659, .18), (784, .18), (659, .18), (587, .18), (698, .18),
              (880, .18), (698, .18), (523, .18), (659, .18), (784, .18), (1047, .36),
              (988, .18), (784, .18), (880, .18), (698, .18), (784, .36), (0, .18)] * 4,
    "red": [(880, .12), (0, .04), (440, .35)],
    "green": [(523, .1), (784, .16)],
    "out": [(220, .18), (165, .45)],
    "beep": [(1000, .12)],
    "win": [(523, .15), (659, .15), (784, .15), (1047, .5)],
}


def find_tracks(music=None):
    """Resolve --music (file or folder) or assets/music/ to a track list."""
    src = Path(music) if music else MUSIC_DIR
    if src.is_file():
        return [src]
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in MUSIC_EXT)
    if music:
        print(f"[audio] music path not found: {music}")
    return []


class _MciPlayer:
    """Windows MCI via ctypes: mp3/wav playback with pause/resume."""

    def __init__(self):
        import ctypes

        self._mci = ctypes.windll.winmm.mciSendStringW
        self._buf = ctypes.create_unicode_buffer(256)
        self.alias = None

    def cmd(self, s):
        err = self._mci(s, self._buf, 255, 0)
        if err:
            raise RuntimeError(f"MCI error {err} for: {s}")
        return self._buf.value

    def open(self, path):
        self.close()
        self.alias = "rlglmusic"
        kind = "waveaudio" if str(path).lower().endswith(".wav") else "mpegvideo"
        self.cmd(f'open "{path}" type {kind} alias {self.alias}')

    def play(self):
        self.cmd(f"play {self.alias}")

    def pause(self):
        self.cmd(f"pause {self.alias}")

    def resume(self):
        self.cmd(f"resume {self.alias}")

    def mode(self):
        return self.cmd(f"status {self.alias} mode") if self.alias else ""

    def close(self):
        if self.alias:
            try:
                self.cmd(f"close {self.alias}")
            except RuntimeError:
                pass
            self.alias = None


class Audio:
    def __init__(self, enabled=True, music=None, shuffle=True):
        self.enabled = enabled
        self.backend = None
        self.sfx_files = {}
        self.tracks = []
        self.track_i = 0
        self.state = "stopped"      # stopped | playing | paused
        if not enabled:
            return
        ASSETS.mkdir(parents=True, exist_ok=True)
        MUSIC_DIR.mkdir(parents=True, exist_ok=True)
        for name, notes in SOUNDS.items():
            p = ASSETS / f"{name}.wav"
            if not p.exists():
                _tone_file(p, notes)
            self.sfx_files[name] = str(p)
        self.tracks = find_tracks(music) or [ASSETS / "music.wav"]
        if shuffle and len(self.tracks) > 1:
            random.shuffle(self.tracks)
        if sys.platform == "win32":
            import winsound
            self.ws = winsound
            try:
                self.mci = _MciPlayer()
                self.mci.open(self.tracks[0])
                self.backend = "mci"
            except Exception as e:
                print(f"[audio] MCI unavailable ({e}); using winsound (wav only, no resume)")
                self.backend = "winsound"
        else:
            try:
                import pygame
                pygame.mixer.init()
                self.pg = pygame
                self.backend = "pygame"
                self._sfx = {k: pygame.mixer.Sound(v) for k, v in self.sfx_files.items()}
            except Exception as e:
                print(f"[audio] disabled: {e}")
        print(f"[audio] {self.backend}; music: {', '.join(p.name for p in self.tracks)}")

    @property
    def track_name(self):
        return self.tracks[self.track_i].stem if self.tracks else ""

    # ---------------------------------------------------------- music
    def music(self, on=True):
        """on=True: start or resume; on=False: pause (RED LIGHT)."""
        if not self.enabled or self.backend is None:
            return
        if self.backend == "mci":
            try:
                if on:
                    if self.state == "paused":
                        self.mci.resume()
                    else:
                        self.mci.play()
                    self.state = "playing"
                elif self.state == "playing":
                    self.mci.pause()
                    self.state = "paused"
            except RuntimeError as e:
                print(f"[audio] {e}")
        elif self.backend == "winsound":
            if on:
                self.ws.PlaySound(str(self.tracks[self.track_i]),
                                  self.ws.SND_FILENAME | self.ws.SND_ASYNC | self.ws.SND_LOOP)
                self.state = "playing"
            else:
                self.ws.PlaySound(None, self.ws.SND_PURGE)
                self.state = "stopped"
        elif self.backend == "pygame":
            if on:
                if self.state == "paused":
                    self.pg.mixer.music.unpause()
                else:
                    self.pg.mixer.music.load(str(self.tracks[self.track_i]))
                    self.pg.mixer.music.play(-1)
                self.state = "playing"
            elif self.state == "playing":
                self.pg.mixer.music.pause()
                self.state = "paused"

    def tick(self):
        """Call regularly: loops the playlist when a song ends."""
        if self.backend == "mci" and self.state == "playing":
            try:
                if self.mci.mode() == "stopped":
                    self.next_track(autoplay=True)
            except RuntimeError:
                pass

    def next_track(self, autoplay=None):
        if not self.tracks or self.backend is None:
            return
        playing = self.state == "playing" if autoplay is None else autoplay
        self.track_i = (self.track_i + 1) % len(self.tracks)
        if self.backend == "mci":
            self.mci.open(self.tracks[self.track_i])
            self.state = "stopped"
        elif self.backend == "pygame":
            self.pg.mixer.music.stop()
            self.state = "stopped"
        if playing:
            self.music(True)

    # ---------------------------------------------------------- effects
    def sfx(self, name):
        if not self.enabled or self.backend is None:
            return
        if self.backend == "pygame":
            self._sfx[name].play()
        elif self.backend == "mci":
            # MCI music and PlaySound effects mix fine
            self.ws.PlaySound(self.sfx_files[name], self.ws.SND_FILENAME | self.ws.SND_ASYNC)
        elif self.backend == "winsound" and self.state != "playing":
            self.ws.PlaySound(self.sfx_files[name], self.ws.SND_FILENAME | self.ws.SND_ASYNC)

    def stop(self):
        if self.backend == "mci":
            try:
                self.mci.cmd(f"stop {self.mci.alias}")
                self.mci.cmd(f"seek {self.mci.alias} to start")
            except RuntimeError:
                pass
            self.state = "stopped"
        else:
            self.music(False)
            self.state = "stopped"

    def close(self):
        self.stop()
        if self.backend == "mci":
            self.mci.close()
