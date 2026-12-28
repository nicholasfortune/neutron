#!/usr/bin/env python3
"""Local bridge for Mega Arcade.

Serves web/index.html and forwards race/digit inference requests to the Arduino
Mega 2560 over serial (tools/mega_client.py). Pure stdlib; run:

    python3 server.py            # http://127.0.0.1:8099
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import race_sim  # noqa: E402
from mega_client import Mega, MegaError  # noqa: E402

PORT = 8099
HOST = "127.0.0.1"
INPUT_SCALE = 1.0 / 127.0

with open(os.path.join(ROOT, "models", "model_stats.json")) as _f:
    MODEL_STATS = json.load(_f)
with open(os.path.join(ROOT, "data", "digits_test.json")) as _f:
    TEST_DIGITS = json.load(_f)
try:
    with open(os.path.join(ROOT, "models", "digits_calibration.json")) as _f:
        DIGIT_CAL = json.load(_f)
except OSError:
    DIGIT_CAL = {"temperature": 1.0, "bias": [0.0] * 10}


def digit_scores(logits):
    """Calibrated logits: T * raw + bias (raw outputs are MSE regression scores)."""
    t = DIGIT_CAL.get("temperature", 1.0)
    b = DIGIT_CAL.get("bias", [0.0] * 10)
    return [t * v + b[k] for k, v in enumerate(logits)]


def digit_probs(logits):
    sc = digit_scores(logits)
    m = max(sc)
    ex = [pow(2.718281828, max(-60.0, min(60.0, v - m))) for v in sc]
    s = sum(ex)
    return [e / s for e in ex], max(range(10), key=lambda k: sc[k])

_track = race_sim.build_track()
TRACK = {
    "center": [[round(x, 2), round(y, 2)] for x, y in _track["center"]],
    "half_width": race_sim.HALF_WIDTH,
    "length": _track["length"],
    "ray_angles": race_sim.RAY_ANGLES_DEG,
    "ray_range": race_sim.RAY_RANGE,
    "ray_step": race_sim.RAY_STEP,
    "world": [race_sim.W, race_sim.H],
    "grid_cell": race_sim.GRID_CELL,
    "physics": {
        "dt": race_sim.DT, "accel": race_sim.ACCEL, "drag": race_sim.DRAG,
        "turn_rate": race_sim.TURN_RATE, "v_turn": race_sim.V_TURN,
        "max_speed": race_sim.MAX_SPEED, "offtrack_friction": race_sim.OFFTRACK_FRICTION,
        "vmax_norm": race_sim.VMAX_NORM,
    },
    "physics_hz": 30,
}

# PC training reference for the benchmark card (measured 2026-12-27 on the reference PC)
PC_REF = {
    "digits": {"params": 13258, "samples": 32000, "epochs": 200, "seconds": 104.9,
               "threads": 8, "batch": 32, "device": "reference PC"},
    "race": {"params": 914, "samples": 10800, "epochs": 600, "seconds": 29.9,
             "threads": 8, "batch": 32, "device": "reference PC"},
}


def q_int8(v):
    q = int(v / INPUT_SCALE + (0.5 if v >= 0 else -0.5))
    return max(-127, min(127, q))


class Agent:
    """Owns the serial port; serialises all requests through one lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.mega = None
        self.last_error = None
        self.info = {}
        self.started = time.time()
        self.requests = 0
        self._try_connect()

    def _try_connect(self):
        try:
            self.mega = Mega()
            self.info = self.mega.info()
            self.last_error = None
            print("[agent] connected:", self.mega.version, self.info)
        except Exception as e:  # noqa: BLE001
            self.mega = None
            self.last_error = str(e)
            print("[agent] connect failed:", self.last_error)

    def _require(self):
        if self.mega is None:
            self._try_connect()
        if self.mega is None:
            raise MegaError(self.last_error or "Mega not connected")
        return self.mega

    def _drop(self, err):
        self.last_error = str(err)
        if self.mega is not None:
            self.mega.close()
        self.mega = None

    def status(self):
        got = self.lock.acquire(timeout=1.0)
        try:
            if got:
                try:
                    self.info = self._require().info()
                except Exception as e:  # noqa: BLE001
                    self._drop(e)
        finally:
            if got:
                self.lock.release()
        return {
            "connected": self.mega is not None,
            "version": getattr(self.mega, "version", None) if self.mega else None,
            "info": self.info,
            "error": self.last_error,
            "requests": self.requests,
            "stats": MODEL_STATS,
            "digit_calibration": DIGIT_CAL,
            "pc": PC_REF,
            "test_count": len(TEST_DIGITS),
            "uptime_s": round(time.time() - self.started, 1),
        }

    def race_step(self, inputs):
        qv = [q_int8(max(0.0, min(1.0, float(v)))) for v in inputs]
        with self.lock:
            m = self._require()
            t0 = time.perf_counter()
            try:
                steer, throttle, us = m.race_step(qv)
            except Exception as e:  # noqa: BLE001
                self._drop(e)
                raise
            self.requests += 1
            return {"steer": steer, "throttle": throttle, "us": us,
                    "roundtrip_ms": (time.perf_counter() - t0) * 1000.0}

    def digit(self, pixels):
        px = [max(-127, min(127, int(round(v)))) for v in pixels]
        with self.lock:
            m = self._require()
            t0 = time.perf_counter()
            try:
                logits, us = m.digit(px)
            except Exception as e:  # noqa: BLE001
                self._drop(e)
                raise
            self.requests += 1
            rtt = (time.perf_counter() - t0) * 1000.0
        probs, pred = digit_probs(logits)
        return {"logits": logits, "scores": digit_scores(logits), "probs": probs, "us": us,
                "roundtrip_ms": rtt, "pred": pred, "sure": probs[pred] >= 0.5}

    def batch(self, count, offset=0):
        count = max(1, min(len(TEST_DIGITS) - offset, int(count)))
        us_list, rtt_list, correct, wall0 = [], [], 0, time.perf_counter()
        confusion = [[0] * 10 for _ in range(10)]
        with self.lock:
            m = self._require()
            for i in range(offset, offset + count):
                sample = TEST_DIGITS[i]
                t0 = time.perf_counter()
                try:
                    logits, us = m.digit(sample["pixels"])
                except Exception as e:  # noqa: BLE001
                    self._drop(e)
                    raise
                rtt = (time.perf_counter() - t0) * 1000.0
                pred = digit_probs(logits)[1]
                us_list.append(us)
                rtt_list.append(rtt)
                correct += pred == sample["label"]
                confusion[sample["label"]][pred] += 1
                self.requests += 1
        wall_ms = (time.perf_counter() - wall0) * 1000.0
        s = sorted(us_list)

        def pct(p):
            return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]

        return {
            "count": count, "offset": offset, "correct": correct,
            "accuracy": round(100.0 * correct / count, 2),
            "us": {"min": min(us_list), "avg": round(sum(us_list) / count, 1),
                   "median": pct(0.5), "p95": pct(0.95), "max": max(us_list)},
            "rtt_ms": {"avg": round(sum(rtt_list) / count, 2),
                       "min": round(min(rtt_list), 2), "max": round(max(rtt_list), 2)},
            "wall_ms": round(wall_ms, 1),
            "confusion": confusion,
        }

    def benchmark(self):
        with self.lock:
            m = self._require()
            try:
                d = m.benchmark(timeout=40.0)
            except Exception as e:  # noqa: BLE001
                self._drop(e)
                raise
            self.requests += 1
        return d


AGENT = Agent()


class Handler(BaseHTTPRequestHandler):
    server_version = "MegaArcade/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet
        if "/api/" not in (args[0] if args else ""):
            sys.stdout.write("[http] " + (fmt % args) + "\n")

    def _send(self, code, body, ctype):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, obj, "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                with open(os.path.join(ROOT, "web", "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._json(200, AGENT.status())
            elif path == "/api/race/track":
                self._json(200, TRACK)
            elif path == "/api/digits/sample":
                from urllib.parse import urlparse, parse_qs
                qs = parse_qs(urlparse(self.path).query)
                idx = max(0, min(len(TEST_DIGITS) - 1, int(qs.get("index", ["0"])[0])))
                self._json(200, {"index": idx, "label": TEST_DIGITS[idx]["label"],
                                 "pixels": TEST_DIGITS[idx]["pixels"]})
            else:
                self._json(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": str(e)})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/api/race/step":
                res = AGENT.race_step(body.get("inputs", []))
                self._json(200, res)
            elif path == "/api/digits/predict":
                res = AGENT.digit(body.get("pixels", []))
                self._json(200, res)
            elif path == "/api/digits/batch":
                res = AGENT.batch(body.get("count", 200), body.get("offset", 0))
                self._json(200, res)
            elif path == "/api/bench/train":
                res = AGENT.benchmark()
                self._json(200, res)
            else:
                self._json(404, {"error": "not found"})
        except MegaError as e:
            self._json(503, {"error": "agent offline: %s" % e})
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})


def main():
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print("Mega Arcade bridge: http://%s:%d  (serial via tools/mega_client.py)" % (HOST, PORT), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
