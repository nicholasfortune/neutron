#!/usr/bin/env python3
"""Evaluate a .neu model (float dequantised, and optional int8-activation sim) on an input/target CSV."""
import sys
sys.path.insert(0, "tools")
import neu

def read_csv(path, n_in):
    rows = []
    with open(path) as f:
        first = f.readline()
        if first.split(",")[0].replace(".", "", 1).replace("-", "", 1).isdigit():
            f.seek(0)
        for line in f:
            p = line.strip().split(",")
            if not p or not p[0]:
                continue
            rows.append(([float(v) for v in p[:n_in]], [float(v) for v in p[n_in:]]))
    return rows

if __name__ == "__main__":
    model, csv_path, n_in = sys.argv[1], sys.argv[2], int(sys.argv[3])
    net = neu.net_layers(neu.parse_neu(model))
    rows = read_csv(csv_path, n_in)
    ok = 0
    for x, t in rows:
        y = neu.forward_float(net, x)
        pred = max(range(len(y)), key=lambda i: y[i])
        true = max(range(len(t)), key=lambda i: t[i])
        ok += pred == true
    print("%s on %s: %d/%d = %.2f%%" % (model, csv_path, ok, len(rows), 100.0 * ok / len(rows)))
