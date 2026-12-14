"""Lobby selection and lock: only the people the operator picks are played.

Scenario: four people in the lobby (two players, a watcher, a poster on the
wall). The operator picks two and locks. Then a stranger walks in, a player
briefly disappears and a watcher stands where they were. Nobody but the two
picked players must ever be followed or judged.

    python tests/test_lobby.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import play                                   # noqa: E402
from rlgl.audio import Audio                  # noqa: E402
from rlgl.game import Game, LOBBY             # noqa: E402
from rlgl.pose import Person                  # noqa: E402

T = np.array([[0, -170], [-8, -178], [8, -178], [-16, -174], [16, -174], [-40, -120], [40, -120],
              [-56, -55], [56, -55], [-62, 0], [62, 0], [-30, 0], [30, 0],
              [-32, 90], [32, 90], [-32, 180], [32, 180]], np.float32)


def person(x, tid, scale=1.4, y=420):
    k = T * scale + np.array([x, y], np.float32)
    box = np.array([k[:, 0].min() - 40, k[:, 1].min() - 50, k[:, 0].max() + 40, k[:, 1].max() + 20], np.float32)
    return Person(tid, box, k, np.full(17, .9, np.float32))


failures = 0


def check(name, ok):
    global failures
    print(f"{name:55s} {'ok' if ok else 'FAIL'}")
    failures += 0 if ok else 1


frame = np.full((720, 1280, 3), 90, np.uint8)
g = Game(play.parse_args(["--calibrate", "0"]), Audio(enabled=False))
A, W, B = person(250, 1), person(640, 2), person(1000, 3)
poster = person(1180, 4, scale=0.6, y=200)
crowd = [A, W, B, poster]

for _ in range(3):
    g.update(frame, crowd, time.perf_counter())
check("lobby numbers everyone it sees", len(g.slots) == 4)
check("nobody plays until picked", not g.picked())
g.handle_key(ord("s"))
check("S with no picks does not start", g.phase == LOBBY and not g.players)

num = {s.track_id: s.num for s in g.slots.values()}
g.handle_key(ord(str(num[1])))
g.click(*B.center)                                       # mouse pick
check("number key and click pick players", {s.track_id for s in g.picked()} == {1, 3})
g.handle_key(ord("l"))
P1, P2 = num[1], num[3]
check("L locks; players keep their lobby numbers", g.locked and sorted(g.slots) == sorted([P1, P2])
      and g.slots[P1].track_id == 1 and g.slots[P2].track_id == 3)
g.handle_key(ord(str(num[2])))
check("picking is refused while locked", len(g.picked()) == 2)

stranger = person(820, 9)
for _ in range(3):
    g.update(frame, crowd + [stranger], time.perf_counter())
check("newcomer after lock stays out of the lobby", sorted(g.slots) == sorted([P1, P2]))

g.handle_key(ord("s"))
check("S starts with exactly the locked players", sorted(g.players) == sorted([P1, P2])
      and {p.track_id for p in g.players.values()} == {1, 3})
for _ in range(3):
    g.update(frame, crowd + [stranger], time.perf_counter())
check("both players followed", all(p.person is not None for p in g.players.values()))

# player 1 vanishes; the watcher steps right into their spot with a new ID
for _ in range(3):
    g.update(frame, [person(300, 2), B, poster, stranger], time.perf_counter())
check("lost player is not replaced by a watcher (same ID)", g.players[P1].person is None)
for _ in range(3):
    g.update(frame, [B, poster, stranger, person(900, 2)], time.perf_counter())
newcomer_near = person(265, 20, scale=0.75)                # much smaller: a poster / child
for _ in range(3):
    g.update(frame, [B, poster, stranger, newcomer_near], time.perf_counter())
check("different-size detection near a lost player is ignored", g.players[P1].person is None)
back = person(262, 21)                                    # same size, same spot: the player
for _ in range(3):
    g.update(frame, [B, poster, stranger, back], time.perf_counter())
check("the player coming back is picked up again", g.players[P1].person is back)
check("player 2 never swapped", g.players[P2].track_id == 3)

g.game_over("test")
g.handle_key(ord("s"))
check("S after game over replays with the same players", sorted(g.players) == sorted([P1, P2]) and g.phase != LOBBY)
g.handle_key(ord("b"))
g.handle_key(ord("l"))
check("B then L unlocks for new picks", g.phase == LOBBY and not g.locked)

print(f"\nFAILURES: {failures}")
sys.exit(1 if failures else 0)
