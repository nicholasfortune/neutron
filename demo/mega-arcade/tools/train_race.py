#!/usr/bin/env python3
"""Train the race pilot v2: fast expert imitation + DAgger, timed.

Replaces data/race_train.csv and models/race_i8.neu. Saves a report with timings and
closed-loop results to models/race_train_report.json. Closes the loop with the
calibrated int8 kernel (the exact arithmetic the Mega runs) so the score here is the
score the board will get.
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import export_models as em  # noqa: E402
import race_sim as rs  # noqa: E402

NEUTRONCLI = os.path.normpath(os.environ.get("NEUTRONCLI") or os.path.join(ROOT, "..", "..", "bin", "neutroncli"))
CSV = os.path.join(ROOT, "data", "race_train.csv")
MODEL = os.path.join(ROOT, "models", "race_i8.neu")
REPORT = os.path.join(ROOT, "models", "race_train_report.json")
ARCH = [10, 32, 16, 2]
TARGET_LAPS = 6.8  # per 40 s; the slow v1 model got 5.67

SCENARIOS = [  # (lateral offset px, heading delta rad, initial speed)
    (0.0, 0.0, 0.0),
    (24.0, 0.0, 0.0),
    (-24.0, 0.0, 0.0),
    (0.0, 0.2, 80.0),
    (0.0, -0.2, 80.0),
]


def write_csv(samples, mode="w"):
    with open(CSV, mode) as f:
        if mode == "w":
            f.write(",".join(["in%d" % i for i in range(rs.INPUT_COUNT)] + ["steer", "throttle"]) + "\n")
        for x, y in samples:
            f.write(",".join("%.4f" % v for v in x) + ",%.4f,%.4f" % (y[0], y[1]) + "\n")


def read_train_inputs():
    rows = []
    with open(CSV) as f:
        f.readline()
        for line in f:
            p = line.strip().split(",")
            if p and p[0]:
                rows.append([float(v) for v in p[:rs.INPUT_COUNT]])
    return rows


def run_rollout(forward_fn, offset, heading_delta, v0, seconds, rng, noise=0.0, collect=False, perturb=False):
    track = TRACK
    grid = GRID
    car = rs.make_start(track, rng, offset=offset, idx=rng.randrange(len(track["center"])) if collect else 0)
    car.h += heading_delta
    car.v = v0
    samples = []
    override = None
    for step in range(int(seconds / rs.DT)):
        sens = car.sensors(grid)
        if collect:
            ex = rs.expert_control(car)
            samples.append((sens, ex))
        out = forward_fn(sens)
        steer = max(-1.0, min(1.0, out[0]))
        thr = max(0.0, min(1.0, out[1]))
        if noise:
            steer = max(-1.0, min(1.0, steer + rng.gauss(0, noise)))
            thr = max(0.0, min(1.0, thr + rng.gauss(0, noise * 0.6)))
        if perturb:
            # occasional hard kick so the recorded states include recovery from error
            if override is None and rng.random() < 0.04:
                override = (step + 2, rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 0.9))
            if override is not None:
                if step < override[0]:
                    steer = override[1]
                else:
                    override = None
        car.step(grid, steer, thr)
    return car, samples


TRACK = rs.build_track()
GRID = rs.build_grid(TRACK["center"])


def evaluate(layers, params, seconds=40.0):
    def fwd(x):
        return em.fwd_int8(params, em.q_input(x))

    results = []
    for i, (off, hd, v0) in enumerate(SCENARIOS):
        rng = random.Random(100 + i)
        car = rs.make_start(TRACK, rng, offset=off, idx=0)
        car.h += hd
        car.v = v0
        for _ in range(int(seconds / rs.DT)):
            out = fwd(car.sensors(GRID))
            car.step(GRID, max(-1.0, min(1.0, out[0])), max(0.0, min(1.0, out[1])))
        results.append((round(car.progress, 2), round(100.0 * (1 - car.offtrack_frames / car.total_frames), 1)))
    laps = [r[0] for r in results]
    ons = [r[1] for r in results]
    return results, min(laps), sum(laps) / len(laps), min(ons)


def calibrate_model():
    layers = em.load_layers(MODEL)
    scales = em.calibrate(layers, read_train_inputs())
    params = em.build_params(layers, scales)
    return layers, scales, params


def train_neutron(epochs, lr, seed, batch, threads, tag):
    cmd = [NEUTRONCLI, "train", CSV, MODEL, "10", "32", "16", "2",
           "-epochs", str(epochs), "-lr", str(lr), "-seed", str(seed),
           "-batch", str(batch), "-threads", str(threads), "-dtype", "int8",
           "-name", "race-pilot-v2", "-desc", "10-32-16-2 fast driver imitation + DAgger, int8 weights"]
    t0 = time.perf_counter()
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    dt = time.perf_counter() - t0
    last = [ln for ln in out.splitlines() if "saved" in ln]
    print("  [%s] neutroncli train: %.2f s  %s" % (tag, dt, last[-1] if last else ""))
    return dt


def main():
    t_start = time.perf_counter()
    timing = {"time_expert_search_s": None, "time_dataset_gen_s": 0.0, "train_calls": [],
              "time_eval_s": 0.0}
    rng = random.Random(2026)

    print("1) expert dataset (fast pure-pursuit controller, 12 rollouts x 18 s)")
    t0 = time.perf_counter()
    samples = rs.collect_dataset(TRACK, GRID, rollouts=12, seconds=18.0, seed=11)
    timing["time_dataset_gen_s"] = time.perf_counter() - t0
    write_csv(samples)
    print("  %d samples in %.2f s" % (len(samples), timing["time_dataset_gen_s"]))

    print("2) training initial model with Neutron (10-32-16-2, int8, 200 epochs, batch 32, 8 threads)")
    dt = train_neutron(200, 0.01, 3, 32, 8, "round0")
    timing["train_calls"].append({"round": 0, "seconds": round(dt, 2), "samples": len(samples), "epochs": 200})

    t0 = time.perf_counter()
    layers, scales, params = calibrate_model()
    res, min_laps, mean_laps, min_on = evaluate(layers, params)
    timing["time_eval_s"] += time.perf_counter() - t0
    print("  int8 closed loop 40 s: laps=%s  min=%.2f mean=%.2f  min_on=%.1f%%"
          % ([r[0] for r in res], min_laps, mean_laps, min_on))
    best = {"round": 0, "min_laps": min_laps, "mean_laps": mean_laps, "min_on": min_on, "results": res,
            "scales": scales}
    shutil.copyfile(MODEL, MODEL + ".round0")

    # DAgger rounds: follow the int8 model, record visited states, label them with the
    # fast expert, append to the dataset, retrain.
    for rnd in range(1, 4):
        if best["min_laps"] >= TARGET_LAPS and best["min_on"] >= 99.5:
            break
        print("3.%d) DAgger round %d: collect states from the int8 pilot (+noise/kicks), expert labels" % (rnd, rnd))
        t0 = time.perf_counter()
        dagger = []
        for k in range(4):
            layers, scales, params = calibrate_model()

            def fwd(x):
                return em.fwd_int8(params, em.q_input(x))

            car, smp = run_rollout(fwd, rng.uniform(-28, 28), rng.uniform(-0.25, 0.25),
                                   rng.uniform(0, 120), 18.0, rng, noise=0.05, collect=True, perturb=True)
            dagger.extend(smp)
        write_csv(dagger, mode="a")
        samples += dagger
        dg_s = time.perf_counter() - t0
        dt = train_neutron(200, 0.01, 3 + rnd, 32, 8, "round%d" % rnd)
        timing["train_calls"].append({"round": rnd, "seconds": round(dt, 2), "samples": len(samples),
                                      "epochs": 200, "dagger_added": len(dagger), "dagger_collect_s": round(dg_s, 2)})
        t0 = time.perf_counter()
        layers, scales, params = calibrate_model()
        res, min_laps, mean_laps, min_on = evaluate(layers, params)
        timing["time_eval_s"] += time.perf_counter() - t0
        print("  after round %d (+%d samples): laps=%s  min=%.2f mean=%.2f  min_on=%.1f%%"
              % (rnd, len(dagger), [r[0] for r in res], min_laps, mean_laps, min_on))
        shutil.copyfile(MODEL, MODEL + ".round%d" % rnd)
        if (min_laps, mean_laps) > (best["min_laps"], best["mean_laps"]):
            best = {"round": rnd, "min_laps": min_laps, "mean_laps": mean_laps, "min_on": min_on,
                    "results": res, "scales": scales}

    # Restore the best round as models/race_i8.neu
    shutil.copyfile(MODEL + ".round%d" % best["round"], MODEL)
    timing["time_total_s"] = round(time.perf_counter() - t_start, 2)
    timing["final_samples"] = len(samples)
    report = {"arch": ARCH, "best_round": best["round"], "best": best, "timing": timing,
              "expert_40s_laps": 7.18, "target_laps": TARGET_LAPS}
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print("\nBEST: round %d, min %.2f / mean %.2f laps per 40 s, min on-track %.1f%%"
          % (best["round"], best["min_laps"], best["mean_laps"], best["min_on"]))
    print("timing: dataset %.2fs + train %s + eval %.2fs = total %.2fs for %d samples"
          % (timing["time_dataset_gen_s"], [c["seconds"] for c in timing["train_calls"]],
             timing["time_eval_s"], timing["time_total_s"], len(samples)))


if __name__ == "__main__":
    main()
