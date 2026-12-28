#!/usr/bin/env python3
"""Calibrate int8-activation inference for both models and emit the Arduino header.

Reads models/digits_i8.neu and models/race_i8.neu (int8 weights from neutroncli),
computes per-layer activation scales from calibration data, simulates the exact
integer kernel path in Python to validate accuracy, and writes:

  arduino/mega_arcade/models_generated.h   (PROGMEM int8 weights, fp32 biases, scales)
  models/model_stats.json                  (architecture + calibration + accuracy stats)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import neu
import race_sim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
ARDUINO = os.path.join(ROOT, "arduino", "mega_arcade")

INPUT_SCALE = 1.0 / 127.0
MARGIN = 1.02


def load_layers(path):
    info = neu.parse_neu(path)
    layers = []
    for li in sorted(info["layers"].keys()):
        w = info["layers"][li][0]
        biases = neu.layer_float_b(info["layers"][li])
        n_out = len(biases)
        n_in = w["elements"] // n_out
        layers.append({"codes": w["codes"], "scale": w["scale"] or 1.0,
                       "zp": w["zero_point"], "bias": biases, "in": n_in, "out": n_out})
    return layers


def read_csv(path, n_in, limit=None, stride=1):
    rows = []
    with open(path) as f:
        f.readline()
        for i, line in enumerate(f):
            if stride > 1 and i % stride != 0:
                continue
            p = line.strip().split(",")
            if not p or not p[0]:
                continue
            rows.append([float(v) for v in p[:n_in]])
            if limit and len(rows) >= limit:
                break
    return rows


def fwd_float(layers, x):
    a = list(x)
    last = len(layers) - 1
    for i, L in enumerate(layers):
        n_in, n_out, codes, s, zp, b = L["in"], L["out"], L["codes"], L["scale"], L["zp"], L["bias"]
        y = [0.0] * n_out
        for j in range(n_out):
            acc = b[j]
            row = j * n_in
            for k in range(n_in):
                acc += a[k] * (s * (codes[row + k] - zp))
            if i != last and acc < 0.0:
                acc = 0.0
            y[j] = acc
        a = y
    return a


def calibrate(layers, samples):
    """Per-layer output activation max over calibration inputs (float dequant model)."""
    maxes = [0.0] * (len(layers) - 1)
    for x in samples:
        a = list(x)
        for i, L in enumerate(layers):
            n_in, n_out, codes, s, zp, b = L["in"], L["out"], L["codes"], L["scale"], L["zp"], L["bias"]
            y = [0.0] * n_out
            for j in range(n_out):
                acc = b[j]
                row = j * n_in
                for k in range(n_in):
                    acc += a[k] * (s * (codes[row + k] - zp))
                if i != len(layers) - 1 and acc < 0.0:
                    acc = 0.0
                y[j] = acc
            if i < len(layers) - 1:
                e = max(y)
                if e > maxes[i]:
                    maxes[i] = e
            a = y
    return [m * MARGIN / 127.0 if m > 0 else 1.0 / 127.0 for m in maxes]


def q_input(x):
    out = []
    for v in x:
        q = int(v / INPUT_SCALE + (0.5 if v >= 0 else -0.5))
        out.append(max(-127, min(127, q)))
    return out


def build_params(layers, out_scales):
    """Offset-binary unsigned kernel parameters.

    Activations and weights are stored biased by +128 (uint8, 0..255) so the AVR
    compiles the MAC to a single unsigned MUL instead of a signed-multiply library
    call. With u = x + 128 and v = q + 128:
      sum(x*q) - zp*sum(x) = sum(u*v) - (128+zp)*sum(u) - 128*(sum_row(q) + zp*n)
    The constant term is folded into a per-neuron bias, so the kernel only needs:
      z = b_adj[j] + c1 * acc_u  -  c2 * sum(u)
    where c1 = Sx*Sw/Sy and c2 = Sx*Sw*(128+zp)/Sy (Sy = 1 for the linear last layer).
    """
    params = []
    in_scale = INPUT_SCALE
    last = len(layers) - 1
    for i, L in enumerate(layers):
        n_in, n_out, codes, zp, sw, b = L["in"], L["out"], L["codes"], L["zp"], L["scale"], L["bias"]
        sy = out_scales[i] if i != last else 1.0
        c1 = in_scale * sw / sy
        c2 = in_scale * sw * (128 + zp) / sy
        cons = 128.0 * in_scale * sw
        b_adj = []
        for j in range(n_out):
            row = j * n_in
            qsum = sum(codes[row:row + n_in])
            b_adj.append((b[j] - cons * (qsum - zp * n_in)) / sy)
        params.append({"w": [c + 128 for c in codes], "b": b_adj, "c1": c1, "c2": c2,
                       "in": n_in, "out": n_out})
        if i != last:
            in_scale = out_scales[i]
    return params


def fwd_int8(params, xq):
    """Model of the AVR kernel: uint8 offset-binary activations/weights, uint32 MAC."""
    cur = [x + 128 for x in xq]  # biased activations, 0..255
    last = len(params) - 1
    for i, P in enumerate(params):
        w, b, c1, c2, n_in, n_out = P["w"], P["b"], P["c1"], P["c2"], P["in"], P["out"]
        usum = sum(cur)
        base = c2 * float(usum)
        ys = []
        for j in range(n_out):
            acc = 0
            row = j * n_in
            for k in range(n_in):
                acc += cur[k] * w[row + k]
            z = b[j] + c1 * float(acc) - base
            if i == last:
                ys.append(z)
            else:
                if z < 0.0:
                    z = 0.0
                if z > 127.0:
                    z = 127.0
                ys.append(int(z + 0.5) + 128)
        if i == last:
            return ys
        cur = ys
    return []


def c_float(v):
    s = "%.9g" % v
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def emit_model(out, prefix, layers, params):
    n_layers = len(layers)
    out.write("// ---- %s model ----\n" % prefix)
    out.write("static const uint16_t %s_SIZES[] = {%s};\n"
              % (prefix, ", ".join([str(layers[0]["in"])] + [str(L["out"]) for L in layers])))
    out.write("static const float %s_C1[] = {%s};\n" % (prefix, ", ".join(c_float(P["c1"]) for P in params)))
    out.write("static const float %s_C2[] = {%s};\n" % (prefix, ", ".join(c_float(P["c2"]) for P in params)))
    for i, P in enumerate(params):
        out.write("static const uint8_t %s_W%d[] PROGMEM = {" % (prefix, i))
        for j, c in enumerate(P["w"]):
            if j % 20 == 0:
                out.write("\n ")
            out.write("%d," % c)
        out.write("\n};\n")
        out.write("static const float %s_B%d[] PROGMEM = {" % (prefix, i))
        for j, v in enumerate(P["b"]):
            if j % 8 == 0:
                out.write("\n ")
            out.write(c_float(v) + ",")
        out.write("\n};\n")
    out.write("\n")


def main():
    os.makedirs(ARDUINO, exist_ok=True)

    # ---------------- digits ----------------
    d_layers = load_layers(os.path.join(MODELS, "digits_i8.neu"))
    n_in = d_layers[0]["in"]
    train_rows = read_csv(os.path.join(DATA, "digits_train.csv"), n_in, limit=400, stride=20)
    test_rows = read_csv(os.path.join(DATA, "digits_test.csv"), n_in)
    d_scales = calibrate(d_layers, train_rows)
    d_kparams = build_params(d_layers, d_scales)
    ok_f = ok_q = 0
    for x in test_rows:
        t = max(range(10), key=lambda i: x[-1])  # placeholder overwritten below
    # reload labels separately (read_csv only kept inputs)
    labels = []
    with open(os.path.join(DATA, "digits_test.csv")) as f:
        f.readline()
        for line in f:
            p = line.strip().split(",")
            if p and p[0]:
                labels.append(max(range(10), key=lambda i: float(p[n_in + i])))
    for i, x in enumerate(test_rows):
        yf = fwd_float(d_layers, x)
        yq = fwd_int8(d_kparams, q_input(x))
        ok_f += max(range(10), key=lambda j: yf[j]) == labels[i]
        ok_q += max(range(10), key=lambda j: yq[j]) == labels[i]
    d_acc_f = 100.0 * ok_f / len(test_rows)
    d_acc_q = 100.0 * ok_q / len(test_rows)
    d_params = sum(len(L["codes"]) for L in d_layers)
    d_biases = sum(len(L["bias"]) for L in d_layers)
    d_macs = sum(L["in"] * L["out"] for L in d_layers)
    print("digits: layers=%s params=%d int8 (%d B) biases=%d (%d B) MACs=%d"
          % ([L["in"] for L in d_layers] + [d_layers[-1]["out"]],
             d_params, d_params, d_biases, d_biases * 4, d_macs))
    print("  calibration scales: %s" % d_scales)
    print("  test accuracy: float %.1f%%  int8-activation sim %.1f%% (%d/%d)"
          % (d_acc_f, d_acc_q, ok_q, len(test_rows)))

    # ---------------- race ----------------
    r_layers = load_layers(os.path.join(MODELS, "race_i8.neu"))
    r_in = r_layers[0]["in"]
    r_train = read_csv(os.path.join(DATA, "race_train.csv"), r_in)
    r_scales = calibrate(r_layers, r_train)
    r_kparams = build_params(r_layers, r_scales)
    # closed loop with the int8 kernel path
    track = race_sim.build_track()
    grid = race_sim.build_grid(track["center"])
    car = race_sim.make_start(track, __import__("random").Random(0))
    for _ in range(int(40.0 / race_sim.DT)):
        inp = car.sensors(grid)
        out = fwd_int8(r_kparams, q_input(inp))
        car.step(grid, max(-1.0, min(1.0, out[0])), max(0.0, min(1.0, out[1])))
    r_progress = car.progress
    r_on = 100.0 * (1 - car.offtrack_frames / car.total_frames)
    r_params = sum(len(L["codes"]) for L in r_layers)
    r_biases = sum(len(L["bias"]) for L in r_layers)
    r_macs = sum(L["in"] * L["out"] for L in r_layers)
    print("race: layers=%s params=%d int8 (%d B) biases=%d (%d B) MACs=%d"
          % ([L["in"] for L in r_layers] + [r_layers[-1]["out"]],
             r_params, r_params, r_biases, r_biases * 4, r_macs))
    print("  calibration scales: %s" % r_scales)
    print("  closed loop 40 s with int8 path: laps=%.2f on_track=%.1f%%" % (r_progress, r_on))

    # ---------------- header ----------------
    header_path = os.path.join(ARDUINO, "models_generated.h")
    with open(header_path, "w") as out:
        out.write("// Generated by tools/export_models.py from models/digits_i8.neu and models/race_i8.neu\n")
        out.write("// and data/*.csv. Do not edit. int8 weights + fp32 biases, per-layer scales.\n")
        out.write("#pragma once\n#include <avr/pgmspace.h>\n#include <stdint.h>\n\n")
        emit_model(out, "DIG", d_layers, d_kparams)
        emit_model(out, "RACE", r_layers, r_kparams)

        # On-Mega training benchmark set: 12 digits downsampled 14x14 -> 8x8 int8 ints
        with open(os.path.join(DATA, "digits_test.json")) as f:
            tj = json.load(f)
        tb = []
        for k in range(12):
            idx = k * 80 + 7
            px = tj[idx]["pixels"]  # 196 ints 0..127
            gridpx = []
            for r in range(8):
                sr = int((r + 0.5) * 14 / 8)
                for c in range(8):
                    sc = int((c + 0.5) * 14 / 8)
                    gridpx.append(px[sr * 14 + sc])
            tb.append((gridpx, tj[idx]["label"]))
        out.write("// On-Mega training benchmark data: 12 digits downsampled to 8x8, 0..127\n")
        out.write("static const uint8_t TB_COUNT = %d;\n" % len(tb))
        flat = [v for g, _ in tb for v in g]
        out.write("static const uint8_t TB_INPUTS[] PROGMEM = {")
        for i, v in enumerate(flat):
            if i % 32 == 0:
                out.write("\n ")
            out.write("%d," % v)
        out.write("\n};\nstatic const uint8_t TB_LABELS[] PROGMEM = {")
        out.write(",".join(str(l) for _, l in tb))
        out.write("};\n")
    print("wrote %s" % header_path)

    stats = {
        "input_scale": INPUT_SCALE,
        "digits": {"arch": [L["in"] for L in d_layers] + [d_layers[-1]["out"]],
                   "params": d_params, "biases": d_biases, "macs": d_macs,
                   "act_scales": d_scales,
                   "accuracy_float": round(d_acc_f, 2), "accuracy_int8": round(d_acc_q, 2),
                   "test_count": len(test_rows)},
        "race": {"arch": [L["in"] for L in r_layers] + [r_layers[-1]["out"]],
                 "params": r_params, "biases": r_biases, "macs": r_macs,
                 "act_scales": r_scales,
                 "int8_laps_40s": round(r_progress, 2), "int8_on_track_pct": round(r_on, 1)},
    }
    with open(os.path.join(MODELS, "model_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("wrote models/model_stats.json")
    if d_acc_q < d_acc_f - 3.0:
        print("WARNING: int8 activation accuracy dropped more than 3 points")
        sys.exit(2)


if __name__ == "__main__":
    main()
