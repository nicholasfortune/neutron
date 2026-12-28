#!/usr/bin/env python3
"""Top-down racing simulator + expert driver + dataset generator + model evaluator.

The same track, sensor model and physics are reimplemented in web/index.html
(JavaScript) so the page and the training data agree. Units: pixels, seconds.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import neu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

W, H = 900, 640
HALF_WIDTH = 52.0
GRID_CELL = 4
GX, GY = W // GRID_CELL, H // GRID_CELL
N_CENTER = 360
DT = 1.0 / 30.0

# ---- car physics (shared with the web page) ----
ACCEL = 300.0        # px / s^2 at full throttle
DRAG = 1.05          # 1/s      terminal speed = ACCEL / DRAG ~ 286 px/s
TURN_RATE = 2.7      # rad/s at full steer
V_TURN = 55.0        # below this, steering authority scales down
MAX_SPEED = 300.0
OFFTRACK_FRICTION = 0.90  # speed multiplier per frame while off-track
VMAX_NORM = 300.0    # normalisation for the speed input

RAY_ANGLES_DEG = [-90, -65, -40, -20, 0, 20, 40, 65, 90]
RAY_RANGE = 260.0
RAY_STEP = 4.0
INPUT_COUNT = 10     # 9 rays + speed

# Closed Catmull-Rom control points (an oval with a chicane on the top side)
CONTROL = [(170, 320), (205, 185), (385, 145), (520, 172), (660, 122),
           (790, 240), (790, 420), (650, 520), (470, 560), (300, 520), (170, 430)]


def catmull_closed(pts, subdiv=24):
    out = []
    n = len(pts)
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        for s in range(subdiv):
            t = s / subdiv
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    return out


def resample_closed(pts, n):
    m = len(pts)
    seg = [0.0] * m
    total = 0.0
    for i in range(m):
        a, b = pts[i], pts[(i + 1) % m]
        seg[i] = math.hypot(b[0] - a[0], b[1] - a[1])
        total += seg[i]
    out = []
    target = total / n
    idx = 0
    acc = 0.0
    for k in range(n):
        want = k * target
        while acc + seg[idx] < want and idx < m - 1:
            acc += seg[idx]
            idx += 1
        f = 0.0 if seg[idx] == 0 else (want - acc) / seg[idx]
        a, b = pts[idx], pts[(idx + 1) % m]
        out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
    return out, total


def build_track():
    raw = catmull_closed(CONTROL)
    center, length = resample_closed(raw, N_CENTER)
    return {"center": center, "length": length, "half_width": HALF_WIDTH}


def build_grid(center):
    """Rasterise the track: stamp a disc of HALF_WIDTH around every centerline sample."""
    grid = [bytearray(GX) for _ in range(GY)]
    r = HALF_WIDTH
    r2 = r * r
    for cx, cy in center:
        x0 = max(0, int((cx - r) / GRID_CELL))
        x1 = min(GX - 1, int((cx + r) / GRID_CELL))
        y0 = max(0, int((cy - r) / GRID_CELL))
        y1 = min(GY - 1, int((cy + r) / GRID_CELL))
        for gy in range(y0, y1 + 1):
            py = (gy + 0.5) * GRID_CELL - cy
            row = grid[gy]
            for gx in range(x0, x1 + 1):
                px = (gx + 0.5) * GRID_CELL - cx
                if px * px + py * py <= r2:
                    row[gx] = 1
    return grid


def inside(grid, x, y):
    gx = int(x / GRID_CELL)
    gy = int(y / GRID_CELL)
    if gx < 0 or gy < 0 or gx >= GX or gy >= GY:
        return False
    return grid[gy][gx] != 0


def ray_distance(grid, x, y, angle, max_range=RAY_RANGE, step=RAY_STEP):
    # step from just ahead of the car centre (skip the car's own width)
    dx = math.cos(angle)
    dy = math.sin(angle)
    t = 6.0
    last_inside = 0.0
    while t <= max_range:
        if not inside(grid, x + dx * t, y + dy * t):
            return last_inside
        last_inside = t
        t += step
    return max_range


class Car:
    def __init__(self, track, x, y, heading, v=0.0):
        self.track = track
        self.x, self.y, self.h = x, y, heading
        self.v = v
        self.idx = 0
        self.progress = 0.0        # in laps (float)
        self.laps = 0
        self.offtrack_frames = 0
        self.total_frames = 0
        c = track["center"]
        # nearest centerline sample for progress tracking (global search once)
        best, bi = 1e18, 0
        for i, (cx, cy) in enumerate(c):
            d = (cx - x) ** 2 + (cy - y) ** 2
            if d < best:
                best, bi = d, i
        self.idx = bi

    def update_progress(self):
        c = self.track["center"]
        n = len(c)
        best, bi = 1e18, self.idx
        for off in range(-8, 9):
            i = (self.idx + off) % n
            cx, cy = c[i]
            d = (cx - self.x) ** 2 + (cy - self.y) ** 2
            if d < best:
                best, bi = d, i
        delta = bi - self.idx
        if delta > n // 2:
            delta -= n
        elif delta < -n // 2:
            delta += n
        self.idx = bi
        before = math.floor(self.progress)
        self.progress += delta / n
        after = math.floor(self.progress)
        if after > before:
            self.laps = after

    def step(self, grid, steer, throttle):
        steer = max(-1.0, min(1.0, steer))
        throttle = max(0.0, min(1.0, throttle))
        self.v += (throttle * ACCEL - DRAG * self.v) * DT
        if self.v < 0:
            self.v = 0.0
        if self.v > MAX_SPEED:
            self.v = MAX_SPEED
        authority = min(1.0, self.v / V_TURN)
        self.h += steer * TURN_RATE * DT * authority
        nx = self.x + math.cos(self.h) * self.v * DT
        ny = self.y + math.sin(self.h) * self.v * DT
        self.x, self.y = nx, ny
        on = inside(grid, nx, ny)
        if not on:
            self.v *= OFFTRACK_FRICTION
            self.offtrack_frames += 1
        self.total_frames += 1
        self.update_progress()
        return on

    def sensors(self, grid):
        vals = []
        for deg in RAY_ANGLES_DEG:
            d = ray_distance(grid, self.x, self.y, self.h + math.radians(deg))
            vals.append(d / RAY_RANGE)
        vals.append(min(1.0, self.v / VMAX_NORM))
        return vals

    def lookahead(self, dist):
        c = self.track["center"]
        n = len(c)
        seg = self.track["length"] / n
        want = dist / seg
        i0 = int(want)
        f = want - i0
        a = c[(self.idx + i0) % n]
        b = c[(self.idx + i0 + 1) % n]
        return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


def wrap_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


# Tuned for lap time by random search over L0/Lv/Kp/cut/cutGain/a/base/mn
# (7.16 laps / 40 s = 5.59 s per lap, 99.9% on track; the previous slow follower
# managed 5.54 laps / 40 s).
EXPERT = {"L0": 84.11, "Lv": 0.315, "Kp": 2.551, "cut": 10.357, "cutGain": 25.564,
          "a": 1.048, "base": 1.314, "mn": 0.352}


def expert_control(car):
    """Fast pure-pursuit driver with a small inside-line lookahead bias."""
    p = EXPERT
    look = p["L0"] + p["Lv"] * car.v
    la = car.lookahead(look)
    c = car.track["center"]
    n = len(c)
    seg = car.track["length"] / n
    li = (car.idx + int(look / seg)) % n
    a0, a1 = c[li], c[(li + 1) % n]
    tx, ty = a1[0] - a0[0], a1[1] - a0[1]
    tl = math.hypot(tx, ty) or 1.0
    nx, ny = -ty / tl, tx / tl
    diff0 = wrap_angle(math.atan2(la[1] - car.y, la[0] - car.x) - car.h)
    cut = max(-p["cut"], min(p["cut"], diff0 * p["cutGain"]))
    tgt = (la[0] + nx * cut, la[1] + ny * cut)
    diff = wrap_angle(math.atan2(tgt[1] - car.y, tgt[0] - car.x) - car.h)
    steer = max(-1.0, min(1.0, p["Kp"] * diff))
    throttle = max(p["mn"], min(1.0, p["base"] - p["a"] * abs(diff)))
    return steer, throttle


def make_start(track, rng, offset=0.0, idx=0):
    c = track["center"]
    n = len(c)
    p = c[idx % n]
    q = c[(idx + 1) % n]
    heading = math.atan2(q[1] - p[1], q[0] - p[0])
    # lateral offset along the normal
    nx, ny = -math.sin(heading), math.cos(heading)
    x = p[0] + nx * offset
    y = p[1] + ny * offset
    return Car(track, x, y, heading)


def collect_dataset(track, grid, rollouts=12, seconds=18.0, seed=11):
    rng = random.Random(seed)
    samples = []
    for r in range(rollouts):
        idx0 = rng.randrange(len(track["center"]))
        car = make_start(track, rng, offset=rng.uniform(-28, 28), idx=idx0)
        car.h += rng.uniform(-0.25, 0.25)
        car.v = rng.uniform(40, 140)
        for step in range(int(seconds / DT)):
            # exploration noise only around the labels; states come from the noisy drive
            ex_s, ex_t = rng.gauss(0, 0.05), rng.gauss(0, 0.04)
            steer_e, thr_e = expert_control(car)
            inputs = car.sensors(grid)
            samples.append((inputs, [steer_e, thr_e]))
            car.step(grid, max(-1, min(1, steer_e + ex_s)), max(0, min(1, thr_e + ex_t)))
            if not inside(grid, car.x, car.y):
                # nudge the car back to the centreline when a noisy rollout wanders off
                car.idx = (car.idx + 2) % len(track["center"])
                p = track["center"][car.idx]
                q = track["center"][(car.idx + 1) % len(track["center"])]
                car.h = math.atan2(q[1] - p[1], q[0] - p[0])
                car.x, car.y = p
                car.v = 80.0
    return samples


def write_race_csv(path, samples):
    with open(path, "w") as f:
        f.write(",".join(["in%d" % i for i in range(INPUT_COUNT)] + ["steer", "throttle"]) + "\n")
        for x, y in samples:
            f.write(",".join("%.4f" % v for v in x) + ",%.4f,%.4f" % (y[0], y[1]) + "\n")


def evaluate_model(track, grid, net, seconds=40.0, verbose=False):
    """Closed-loop run of the trained net; returns laps, on-track %, avg speed."""
    car = make_start(track, random.Random(0), offset=0.0, idx=0)
    car.v = 0.0
    steps = int(seconds / DT)
    speeds = []
    for _ in range(steps):
        inputs = car.sensors(grid)
        out = neu.forward_float(net, inputs)
        steer = max(-1.0, min(1.0, out[0]))
        throttle = max(0.0, min(1.0, out[1]))
        car.step(grid, steer, throttle)
        speeds.append(car.v)
    on = 100.0 * (1.0 - car.offtrack_frames / max(1, car.total_frames))
    if verbose:
        print("laps=%d progress=%.2f on_track=%.1f%% avg_speed=%.0f max_speed=%.0f"
              % (car.laps, car.progress, on, sum(speeds) / len(speeds), max(speeds)))
    return car.progress, on, sum(speeds) / len(speeds)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    track = build_track()
    grid = build_grid(track["center"])
    if cmd == "gen-data":
        samples = collect_dataset(track, grid)
        write_race_csv(os.path.join(DATA, "race_train.csv"), samples)
        print("wrote data/race_train.csv: %d samples, %d inputs, 2 outputs (track length %.0f px)"
              % (len(samples), INPUT_COUNT, track["length"]))
    elif cmd == "expert":
        # expert closed loop baseline
        car = make_start(track, random.Random(1))
        for _ in range(int(40.0 / DT)):
            s, t = expert_control(car)
            car.step(grid, s, t)
        print("expert: laps=%d progress=%.2f on_track=%.1f%%"
              % (car.laps, car.progress, 100.0 * (1 - car.offtrack_frames / car.total_frames)))
    elif cmd == "eval":
        net = neu.net_layers(neu.parse_neu(sys.argv[2]))
        for secs in (10, 40):
            print("horizon %ds:" % secs, end=" ")
            evaluate_model(track, grid, net, seconds=secs, verbose=True)
    elif cmd == "track-json":
        print(json.dumps({"center": track["center"], "half_width": track["half_width"],
                          "length": track["length"], "ray_angles": RAY_ANGLES_DEG,
                          "ray_range": RAY_RANGE, "world": [W, H]}))
    else:
        print("usage: race_sim.py gen-data|expert|eval <model.neu>|track-json")


if __name__ == "__main__":
    main()
