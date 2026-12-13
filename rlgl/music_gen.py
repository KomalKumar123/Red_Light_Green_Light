"""Original built-in background tracks, synthesised with NumPy.

No samples, no downloads, no licensing questions: every note is generated
here, so the club can play them anywhere (fest stage, YouTube recap, ...).
Each track is a ~40 s loop written to assets/builtin/ on first run.

    neon_sprint     128 BPM bright chiptune-pop, major key - the default
    tiptoe          104 BPM sneaky pizzicato in a minor key - builds suspense
    final_dash      150 BPM driving arcade track - for the last rounds
    island_groove   116 BPM light tropical/marimba feel - beach fest vibe
"""
import wave
from pathlib import Path

import numpy as np

from .config import ASSETS

RATE = 22050
BUILTIN_DIR = ASSETS / "builtin"
NOTE = {n: i for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}


def hz(name):
    """'A4' -> 440.0, 'C#5' etc."""
    n, octave = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((NOTE[n] + 12 * (octave - 4) - 9) / 12)


def chord(root, kind="maj", octave=4):
    steps = {"maj": (0, 4, 7), "min": (0, 3, 7), "sus": (0, 5, 7)}[kind]
    base = NOTE[root] + 12 * (octave - 4) - 9
    return [440.0 * 2 ** ((base + s) / 12) for s in steps]


# ------------------------------------------------------------------ voices
def _env(n, attack=0.005, decay=0.15, sustain=0.0):
    t = np.arange(n) / RATE
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = sustain + (1 - sustain) * np.exp(-t / max(decay, 1e-4))
    e = a * d
    rel = min(n, int(0.01 * RATE))
    e[-rel:] *= np.linspace(1, 0, rel)
    return e


def square(f, n, duty=0.5):
    t = np.arange(n) / RATE
    return np.where((t * f) % 1.0 < duty, 1.0, -1.0) * 0.5


def tri(f, n):
    t = np.arange(n) / RATE
    return 2 * np.abs(2 * ((t * f) % 1.0) - 1) - 1


def sine(f, n):
    return np.sin(2 * np.pi * f * np.arange(n) / RATE)


def kick(n):
    t = np.arange(n) / RATE
    f = 45 + 110 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.exp(-t * 9)


def snare(n, rng):
    t = np.arange(n) / RATE
    return (rng.standard_normal(n) * 0.6 + 0.4 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 22)


def hat(n, rng, open_=False):
    t = np.arange(n) / RATE
    x = rng.standard_normal(n)
    x = np.diff(x, prepend=0)                      # crude high-pass
    return x * np.exp(-t * (14 if open_ else 60)) * 0.35


def marimba(f, n):
    return (sine(f, n) + 0.35 * sine(4 * f, n) * np.exp(-np.arange(n) / RATE * 30)) * _env(n, 0.002, 0.22)


def pluck(f, n):
    return (tri(f, n) * 0.7 + 0.3 * sine(2 * f, n)) * _env(n, 0.002, 0.09)


# ------------------------------------------------------------------ arranger
class Song:
    def __init__(self, bpm, bars, seed=1):
        self.beat = 60.0 / bpm
        self.n = int(bars * 4 * self.beat * RATE)
        self.mix = np.zeros(self.n + RATE)
        self.rng = np.random.default_rng(seed)

    def at(self, beat_pos):
        return int(beat_pos * self.beat * RATE)

    def put(self, start_beat, sig, gain):
        i = self.at(start_beat)
        j = min(len(self.mix), i + len(sig))
        self.mix[i:j] += gain * sig[: j - i]

    def note(self, start, length, fn, gain):
        n = int(length * self.beat * RATE)
        self.put(start, fn(n), gain)

    def drums(self, bars, pattern, gain=1.0, offset=0):
        """pattern: 16-step strings per instrument, 'x' hit, 'o' open hat."""
        for b in range(bars):
            for step in range(16):
                pos = offset + b * 4 + step / 4
                if pattern.get("k", "")[step:step + 1] == "x":
                    self.note(pos, 0.5, kick, 0.9 * gain)
                if pattern.get("s", "")[step:step + 1] == "x":
                    self.note(pos, 0.5, lambda n: snare(n, self.rng), 0.45 * gain)
                h = pattern.get("h", "")[step:step + 1]
                if h in ("x", "o"):
                    self.note(pos, 0.5, lambda n, o=(h == "o"): hat(n, self.rng, o), 0.5 * gain)

    def render(self):
        y = self.mix[: self.n]
        y = np.tanh(1.4 * y / (np.abs(y).max() + 1e-9)) * 0.85     # soft limiter
        fade = int(0.02 * RATE)
        y[:fade] *= np.linspace(0, 1, fade)
        y[-fade:] *= np.linspace(1, 0, fade)
        return y


def _neon_sprint():
    s = Song(128, 20, seed=11)
    prog = [("C", "maj"), ("G", "maj"), ("A", "min"), ("F", "maj")]
    beat = {"k": "x...x...x...x...", "s": "....x.......x...", "h": "x.x.x.x.x.x.x.xo"}
    s.drums(20, beat)
    lead = ["E5", "G5", "C6", "G5", "D5", "G5", "B5", "G5", "C5", "E5", "A5", "E5", "C5", "F5", "A5", "C6"]
    hook = ["G5", "G5", "E5", "C5", "D5", "E5", "G5", "A5"]
    for bar in range(20):
        root, kind = prog[bar % 4]
        r = chord(root, kind, 2)[0]
        for e in range(8):                                    # octave bass in 8ths
            f = r * (2 if e % 2 else 1)
            s.note(bar * 4 + e / 2, 0.45, lambda n, f=f: square(f, n, 0.25) * _env(n, 0.003, 0.12, 0.3), 0.35)
        for k in range(16):                                   # arpeggio
            f = chord(root, kind, 5)[k % 3]
            s.note(bar * 4 + k / 4, 0.24, lambda n, f=f: square(f, n, 0.125) * _env(n, 0.002, 0.07), 0.12)
        if 4 <= bar < 16:                                     # hook melody
            for k, name in enumerate(hook if bar % 2 == 0 else lead[(bar % 4) * 4:(bar % 4) * 4 + 4] * 2):
                s.note(bar * 4 + k / 2, 0.45, lambda n, f=hz(name): square(f, n, 0.5) * _env(n, 0.004, 0.25, 0.2), 0.16)
    return s.render()


def _tiptoe():
    s = Song(104, 16, seed=22)
    prog = [("A", "min"), ("A", "min"), ("F", "maj"), ("E", "maj")]
    s.drums(16, {"k": "x.......x.......", "s": "", "h": "..x...x...x...x."}, 0.8)
    line = ["A4", "C5", "E5", "C5", "B4", "D5", "E5", "G#4"]
    for bar in range(16):
        root, kind = prog[bar % 4]
        r = chord(root, kind, 2)[0]
        for q in range(4):                                    # tiptoe staccato bass
            s.note(bar * 4 + q, 0.2, lambda n, f=r * (1.5 if q % 2 else 1): pluck(f, n), 0.55)
        for e in range(8):
            if (e + bar) % 3 == 2:
                continue                                      # rests = suspense
            f = hz(line[e]) * (0.5 if root == "F" else 1)
            s.note(bar * 4 + e / 2, 0.2, lambda n, f=f: pluck(f, n), 0.35)
        if bar % 4 == 3:                                      # tense rise
            for k in range(4):
                s.note(bar * 4 + 2 + k / 2, 0.3, lambda n, f=hz("E5") * 2 ** (k / 12): sine(f, n) * _env(n, 0.01, 0.2), 0.15)
    return s.render()


def _final_dash():
    s = Song(150, 24, seed=33)
    prog = [("D", "min"), ("A#", "maj"), ("C", "maj"), ("A", "min")]
    s.drums(24, {"k": "x..x..x.x..x..x.", "s": "....x.......x..x", "h": "xxxxxxxxxxxxxxxx"}, 1.0)
    for bar in range(24):
        root, kind = prog[bar % 4]
        r = chord(root, kind, 2)[0]
        for e in range(16):                                   # galloping 16th bass
            if e % 4 == 3:
                continue
            s.note(bar * 4 + e / 4, 0.22, lambda n, f=r: square(f, n, 0.3) * _env(n, 0.002, 0.08, 0.2), 0.32)
        if bar >= 4:
            notes = chord(root, kind, 5) + [chord(root, kind, 6)[0]]
            for k in range(8):
                f = notes[(k * 2 + bar) % 4]
                s.note(bar * 4 + k / 2, 0.4, lambda n, f=f: square(f, n, 0.5) * _env(n, 0.003, 0.18, 0.25), 0.14)
    return s.render()


def _island_groove():
    s = Song(116, 20, seed=44)
    prog = [("F", "maj"), ("C", "maj"), ("D", "min"), ("A#", "maj")]
    s.drums(20, {"k": "x.....x...x.....", "s": "......x.......x.", "h": "..x...x...x...x."}, 0.75)
    for bar in range(20):
        root, kind = prog[bar % 4]
        r = chord(root, kind, 2)[0]
        for pos, mult in ((0, 1), (1.5, 1), (2.5, 1.5), (3, 2)):
            s.note(bar * 4 + pos, 0.6, lambda n, f=r * mult: sine(f, n) * _env(n, 0.005, 0.35, 0.3), 0.6)
        tones = chord(root, kind, 4) + chord(root, kind, 5)
        for k, pos in enumerate((0, 0.75, 1.5, 2, 2.75, 3.5)):
            s.note(bar * 4 + pos, 0.7, lambda n, f=tones[(k + bar) % 6]: marimba(f, n), 0.3)
    return s.render()


TRACKS = {"neon_sprint": _neon_sprint, "tiptoe": _tiptoe,
          "final_dash": _final_dash, "island_groove": _island_groove}


def write_wav(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def builtin_tracks():
    """Generate (once) and return the built-in track paths."""
    BUILTIN_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in TRACKS.items():
        p = BUILTIN_DIR / f"{name}.wav"
        if not p.exists():
            write_wav(p, fn())
        out.append(p)
    return out


if __name__ == "__main__":
    import time
    BUILTIN_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in TRACKS.items():
        t = time.perf_counter()
        y = fn()
        write_wav(BUILTIN_DIR / f"{name}.wav", y)
        print(f"{name}: {len(y) / RATE:.1f}s in {time.perf_counter() - t:.1f}s")
