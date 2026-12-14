"""Phone remote: control the game from any phone browser on the same Wi-Fi.

The game serves one small web page (standard library only, nothing to
install on the phone). Open the URL shown in the game's help screen (H),
type the 4-digit PIN, and you get big buttons for red/green, start, caller
mode, sensitivity, music, flag review (with the evidence photo) and
per-player out / revive / finish.

Thread safety: the web server never touches the Game object. The main loop
publishes a state snapshot (publish()) and drains queued commands (drain()).
"""
import json
import queue
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PAGE = Path(__file__).with_name("remote_page.html")
MAX_FAILS, LOCK_S = 8, 60


def lan_ip():
    """This laptop's address on the local network (no packets are sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class _Server(ThreadingHTTPServer):
    # Windows lets a second process bind a port in use when SO_REUSEADDR is
    # set, and the phone could end up talking to a stale game. Refuse instead.
    allow_reuse_address = False


class Remote:
    def __init__(self, port=8765, pin=None):
        self.pin = pin or f"{secrets.randbelow(10000):04d}"
        self.port = port
        self.commands = queue.Queue()
        self._state = b"{}"
        self._evidence = None
        self._lock = threading.Lock()
        self._fails = {}                       # ip -> (count, locked_until)
        self.clients = {}                      # ip -> last seen
        self.server = _Server(("0.0.0.0", port), self._handler())
        self.server.daemon_threads = True
        self.url = f"http://{lan_ip()}:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        print(f"[remote] phone control at {self.url}  PIN {self.pin}")

    # ------------------------------------------------------------ main loop side
    def publish(self, state, evidence_jpeg=None):
        now = time.time()
        state = dict(state, phones=sum(1 for t in self.clients.values() if now - t < 3))
        with self._lock:
            self._state = json.dumps(state).encode()
            self._evidence = evidence_jpeg

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.commands.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # ------------------------------------------------------------ http side
    def _handler(self):
        remote = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):          # keep the console clean
                pass

            def _send(self, code, body=b"", ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorised(self):
                ip = self.client_address[0]
                count, until = remote._fails.get(ip, (0, 0))
                if time.time() < until:
                    self._send(429, b'{"error":"too many wrong PINs, wait a minute"}')
                    return False
                q = parse_qs(urlparse(self.path).query)
                pin = self.headers.get("X-Pin") or q.get("pin", [""])[0]
                if secrets.compare_digest(pin, remote.pin):
                    remote._fails.pop(ip, None)
                    remote.clients[ip] = time.time()
                    return True
                count += 1
                remote._fails[ip] = (count, time.time() + LOCK_S if count >= MAX_FAILS else 0)
                self._send(401, b'{"error":"wrong PIN"}')
                return False

            def do_GET(self):
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif path == "/state":
                    if self._authorised():
                        with remote._lock:
                            body = remote._state
                        self._send(200, body)
                elif path == "/evidence.jpg":
                    if self._authorised():
                        with remote._lock:
                            ev = remote._evidence
                        if ev:
                            self._send(200, ev, "image/jpeg")
                        else:
                            self._send(404, b"{}")
                else:
                    self._send(404, b"{}")

            def do_POST(self):
                if urlparse(self.path).path != "/cmd":
                    return self._send(404, b"{}")
                if not self._authorised():
                    return
                try:
                    n = min(int(self.headers.get("Content-Length", 0)), 4096)
                    msg = json.loads(self.rfile.read(n) or b"{}")
                    cmd = str(msg.get("cmd", ""))[:32]
                    pid = msg.get("pid")
                    pid = int(pid) if isinstance(pid, (int, str)) and str(pid).isdigit() else None
                    value = msg.get("value")
                    if not isinstance(value, (str, int)) or isinstance(value, bool):
                        value = None
                except (ValueError, TypeError):
                    return self._send(400, b'{"error":"bad request"}')
                remote.commands.put((cmd, pid, value))
                self._send(200, b'{"ok":true}')

        return H
