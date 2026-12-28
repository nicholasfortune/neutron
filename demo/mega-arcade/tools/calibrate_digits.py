#!/usr/bin/env python3
"""Fit a softmax temperature + per-class bias for the digit model on held-out
MNIST-training images (indices ≡ 1 mod 3, never seen by training which uses
indices 0,3,6,...). Saves models/digits_calibration.json and prints before/after
confidence diagnostics on the 1000-sample test set.

score_k = T * raw_k + bias_k      probs = softmax(score)
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import neu  # noqa: E402
import prepare_mnist as pm  # noqa: E402

MODEL = os.path.join(ROOT, "models", "digits_i8.neu")
CALIB = os.path.join(ROOT, "models", "digits_calibration.json")


def softmax(z):
    m = max(z)
    ex = [math.exp(max(-60.0, min(60.0, v - m))) for v in z]
    s = sum(ex)
    return [e / s for e in ex]


def calib_samples(n=1000):
    imgs = pm.read_idx(os.path.join(ROOT, "data", "mnist", "train-images-idx3-ubyte.gz"))
    labels = pm.read_idx(os.path.join(ROOT, "data", "mnist", "train-labels-idx1-ubyte.gz"))
    out = []
    i = 0
    while len(out) < n:
        idx = 1 + 3 * i
        i += 1
        out.append((pm.downsample_14(imgs[idx]), labels[idx]))
    return out


def outputs(net, samples):
    return [(neu.forward_float(net, x), y) for x, y in samples]


def fit(outs, epochs=1500, lr=0.05):
    """Adam on (log T, biases). Raw output scale varies between training runs
    (v3 outputs reach ~±200), so T is parameterised in log space and initialised
    from the typical raw magnitude to make the initial logits ~O(1)."""
    n = len(outs)
    maxes = [max(y) for y, _ in outs]
    T = 1.0 / max(1.0, sum(maxes) / n)
    c = [0.0] * 10
    a = math.log(T)
    params = [a] + c
    m = [0.0] * 11
    v = [0.0] * 11
    b1, b2, eps = 0.9, 0.999, 1e-8
    for ep in range(1, epochs + 1):
        T = math.exp(params[0])
        gT = 0.0
        gc = [0.0] * 10
        for y, label in outs:
            p = softmax([T * v_ + params[1 + k] for k, v_ in enumerate(y)])
            for k in range(10):
                g = p[k] - (1.0 if k == label else 0.0)
                gT += g * y[k]
                gc[k] += g
        grads = [T * gT / n] + [g / n for g in gc]  # dL/d(log T) = T * dL/dT
        for i in range(11):
            m[i] = b1 * m[i] + (1 - b1) * grads[i]
            v[i] = b2 * v[i] + (1 - b2) * grads[i] * grads[i]
            mh = m[i] / (1 - b1 ** ep)
            vh = v[i] / (1 - b2 ** ep)
            params[i] -= lr * mh / (math.sqrt(vh) + eps)
        params[0] = max(math.log(1e-4), min(math.log(50.0), params[0]))
    return math.exp(params[0]), params[1:]


def report(name, outs, T, c):
    n = len(outs)
    nll = 0.0
    correct = 0
    confs = []
    conf_ok, conf_bad = [], []
    bins = [[0, 0.0, 0.0] for _ in range(10)]  # count, conf sum, acc sum (ECE)
    for y, label in outs:
        p = softmax([T * v + c[k] for k, v in enumerate(y)])
        pred = max(range(10), key=lambda k: p[k])
        nll -= math.log(max(p[label], 1e-12))
        ok = pred == label
        correct += ok
        conf = p[pred]
        confs.append(conf)
        (conf_ok if ok else conf_bad).append(conf)
        b = min(9, int(conf * 10))
        bins[b][0] += 1
        bins[b][1] += conf
        bins[b][2] += 1.0 if ok else 0.0
    ece = sum(abs(b[1] - b[2]) for b in bins) / n
    confs_s = sorted(confs)
    print("%s: acc %.1f%%  NLL %.3f  ECE %.3f  mean conf %.1f%%  median %.1f%%  conf(correct) %.1f%%  conf(wrong) %.1f%%"
          % (name, 100.0 * correct / n, nll / n, ece, 100 * sum(confs) / n, 100 * confs_s[n // 2],
             100 * (sum(conf_ok) / len(conf_ok) if conf_ok else 0), 100 * (sum(conf_bad) / len(conf_bad) if conf_bad else 0)))
    return 100.0 * correct / n, nll / n, ece


def show(net, T, c, x, name):
    y = neu.forward_float(net, x)
    p = softmax([T * v + c[k] for k, v in enumerate(y)])
    order = sorted(range(10), key=lambda k: -p[k])
    print("  %-24s pred=%d  p=%s" % (name, order[0], ", ".join("%d:%.0f%%" % (k, 100 * p[k]) for k in order[:3])))


def main():
    net = neu.net_layers(neu.parse_neu(MODEL))
    cal = calib_samples(1000)
    cal_outs = outputs(net, cal)
    with open(os.path.join(ROOT, "data", "digits_test.json")) as f:
        test = json.load(f)
    test_outs = [(neu.forward_float(net, [v / 127.0 for v in s["pixels"]]), s["label"]) for s in test]

    print("fitting temperature + 10 biases on 1000 held-out MNIST-train images ...")
    T, c = fit(cal_outs)
    print("T = %.4f  bias = %s" % (T, [round(v, 3) for v in c]))
    # compute reference probabilities for the old-style softmax(raw): softmax(y) = T=1, c=0
    report("raw softmax (old)", test_outs, 1.0, [0.0] * 10)
    report("calibrated      ", test_outs, T, c)

    correct_scores = [T * v + c[k] for v, _ in test_outs for k in range(0)]  # unused
    # how often is the calibrated prediction confident and right?
    hi = [(max(softmax([T * v + c[k] for k, v in enumerate(y)])), max(range(10), key=lambda k: T * y[k] + c[k]) == lbl)
          for y, lbl in test_outs]
    for th in (0.5, 0.8, 0.9, 0.95):
        sel = [ok for p, ok in hi if p >= th]
        if sel:
            print("  prob >= %.2f: %4d/%d samples (%.0f%%), accuracy %.1f%%"
                  % (th, len(sel), len(hi), 100 * len(sel) / len(hi), 100 * sum(sel) / len(sel)))

    print("edge cases with calibrated probabilities:")
    show(net, T, c, [0.0] * 196, "blank (all zero)")
    show(net, T, c, [1.0] * 196, "solid block (all 127)")
    show(net, T, c, [1.0 if (r == 2 and 3 <= k <= 10) or (abs(k - (11 - (r - 2) * 0.7)) < 1.2 and 4 <= r <= 12)
                     else 0.0 for r in range(14) for k in range(14)], "simple drawn 7")

    with open(CALIB, "w") as f:
        json.dump({"temperature": T, "bias": c, "fit_samples": len(cal_outs)}, f, indent=2)
    print("wrote", CALIB)


if __name__ == "__main__":
    main()
