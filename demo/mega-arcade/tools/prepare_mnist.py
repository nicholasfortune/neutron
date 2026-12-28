#!/usr/bin/env python3
"""Downloaded MNIST IDX files -> 14x14 (2x2 average pooled) CSV for Neutron.

Training data = 16,000 raw MNIST digits + 16,000 "drawn-style" augmented copies
(binarised, thickened, bbox-normalised to a 20x20 box inside 28x28 exactly like the
web page preprocesses a hand-drawn stroke) = 32,000 samples.

Writes:
  data/digits_train.csv       32000 samples: 196 input columns (0..1) + 10 one-hot targets
  data/digits_test.csv        1000 samples: same format (held-out t10k)
  data/digits_test.json       1000 test samples: {"pixels": [0..127 ints], "label": 0..9}
  data/digits_test_drawn.json 1000 drawn-style test samples (binarised+thickened+normalised),
                              used to measure robustness to hand-drawn input
"""
import gzip
import json
import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MNIST = os.path.join(ROOT, "data", "mnist")
DATA = os.path.join(ROOT, "data")

TRAIN_N = 16000
TEST_N = 1000
S = 28


def read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    if data[0:2] != b"\x00\x00" or data[2] != 0x08:
        raise ValueError("not an idx file: " + path)
    dims = data[3]
    if dims == 1:
        n = struct.unpack(">I", data[4:8])[0]
        return list(data[8:8 + n])
    if dims == 3:
        n, rows, cols = struct.unpack(">III", data[4:16])
        size = rows * cols
        return [data[16 + i * size: 16 + (i + 1) * size] for i in range(n)]
    raise ValueError("unsupported idx dims %d" % dims)


def pool14(img28):
    """28x28 list of floats 0..1 -> 14x14 list of floats (2x2 block average)."""
    out = []
    for r in range(14):
        for c in range(14):
            out.append((img28[(2 * r) * S + 2 * c] + img28[(2 * r) * S + 2 * c + 1] +
                        img28[(2 * r + 1) * S + 2 * c] + img28[(2 * r + 1) * S + 2 * c + 1]) * 0.25)
    return out


def img28_from_bytes(b):
    return [v / 255.0 for v in b]


def downsample_14(img28):
    """Used by calibrate_digits.py: raw 28x28 bytes 0..255 (or floats 0..1) -> 14x14 0..1."""
    if max(img28) > 1.5:
        img28 = [v / 255.0 for v in img28]
    return pool14(img28)


def normalize_ink28(img):
    """Crop to the ink bbox and fit it into a centred 20x20 box of 28x28
    (nearest neighbour) - the same normalisation the web page applies to strokes."""
    xs = [c for r in range(S) for c in range(S) if img[r * S + c] > 0.05]
    ys = [r for r in range(S) for c in range(S) if img[r * S + c] > 0.05]
    if not xs:
        return [0.0] * (S * S)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    scale = 20.0 / max(bw, bh)
    dw, dh = bw * scale, bh * scale
    dx, dy = (S - dw) / 2.0, (S - dh) / 2.0
    out = [0.0] * (S * S)
    for r in range(S):
        for c in range(S):
            u = (c + 0.5 - dx) / scale + x0
            v = (r + 0.5 - dy) / scale + y0
            iu, iv = int(u), int(v)
            if x0 <= iu <= x1 and y0 <= iv <= y1:
                out[r * S + c] = img[iv * S + iu]
    return out


def thicken(img, cross_only=False):
    out = list(img)
    for r in range(S):
        for c in range(S):
            if img[r * S + c] > 0.5:
                for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) + (() if cross_only else ((-1, -1), (-1, 1), (1, -1), (1, 1))):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < S and 0 <= cc < S:
                        out[rr * S + cc] = 1.0
    return out


def drawn_style(img, rng, shift=(0, 0)):
    """Simulate a hand-drawn stroke: threshold to hard ink, thicken, shift, normalise."""
    thr = rng.uniform(0.25, 0.55)
    ink = [1.0 if v > thr else 0.0 for v in img]
    if rng.random() < 0.8:
        ink = thicken(ink, cross_only=rng.random() < 0.5)
    if shift != (0, 0):
        dx, dy = shift
        shifted = [0.0] * (S * S)
        for r in range(S):
            for c in range(S):
                rr, cc = r + dy, c + dx
                if 0 <= rr < S and 0 <= cc < S:
                    shifted[rr * S + cc] = ink[r * S + c]
        ink = shifted
    return normalize_ink28(ink)


def write_csv(path, samples):
    with open(path, "w") as f:
        f.write(",".join(["x%d" % i for i in range(196)] + ["y%d" % i for i in range(10)]) + "\n")
        for p, label in samples:
            onehot = ["1" if i == label else "0" for i in range(10)]
            f.write(",".join("%.4f" % v for v in p) + "," + ",".join(onehot) + "\n")


def main():
    rng = random.Random(1234)
    train_imgs = read_idx(os.path.join(MNIST, "train-images-idx3-ubyte.gz"))
    train_labels = read_idx(os.path.join(MNIST, "train-labels-idx1-ubyte.gz"))
    test_imgs = read_idx(os.path.join(MNIST, "t10k-images-idx3-ubyte.gz"))
    test_labels = read_idx(os.path.join(MNIST, "t10k-labels-idx1-ubyte.gz"))

    train_raw, train_aug = [], []
    for i in range(TRAIN_N):
        idx = i * 3  # every third image of the 60k train file
        img = img28_from_bytes(train_imgs[idx])
        label = train_labels[idx]
        train_raw.append((pool14(img), label))
        train_aug.append((pool14(drawn_style(img, rng)), label))
    samples = train_raw + train_aug
    write_csv(os.path.join(DATA, "digits_train.csv"), samples)
    print("wrote data/digits_train.csv: %d samples (16k raw + 16k drawn-style)" % len(samples))

    test = []
    for i in range(TEST_N):
        idx = i * 10 + 3
        test.append((pool14(img28_from_bytes(test_imgs[idx])), test_labels[idx]))
    write_csv(os.path.join(DATA, "digits_test.csv"), test)
    print("wrote data/digits_test.csv: %d samples" % len(test))

    web = []
    for p, label in test:
        web.append({"pixels": [int(round(v * 127)) for v in p],
                    "pixels01": [round(v, 4) for v in p], "label": label})
    with open(os.path.join(DATA, "digits_test.json"), "w") as f:
        json.dump(web, f)
    print("wrote data/digits_test.json")

    # Drawn-style stress test: the same 1000 test digits turned into thick binary strokes
    # and bbox-normalised (deterministic seed; fixed shift pattern).
    drawn = []
    rng2 = random.Random(77)
    for i in range(TEST_N):
        idx = i * 10 + 3
        img = img28_from_bytes(test_imgs[idx])
        style = drawn_style(img, rng2, shift=((i % 3) - 1, ((i // 3) % 3) - 1))
        drawn.append({"pixels": [int(round(v * 127)) for v in pool14(style)], "label": test_labels[idx]})
    with open(os.path.join(DATA, "digits_test_drawn.json"), "w") as f:
        json.dump(drawn, f)
    print("wrote data/digits_test_drawn.json")


if __name__ == "__main__":
    main()
