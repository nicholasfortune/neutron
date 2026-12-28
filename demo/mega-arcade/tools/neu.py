#!/usr/bin/env python3
"""Minimal read-only parser for Neutron v3 .neu files (int8 weights).

Gives both the float (dequantised) view and the raw int8 codes + scale/zero_point,
so host simulations can mirror exactly what the MCU kernel does.
No dependency on the Neutron library; the format is documented in the repository's
docs/BINARY.md.
"""
import math
import struct

DTYPE_FP32, DTYPE_FP16, DTYPE_BF16, DTYPE_INT8, DTYPE_UINT8, DTYPE_INT4, DTYPE_UINT4, DTYPE_INT16 = range(8)


def parse_neu(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"NEU3":
        raise ValueError("not a NEU3 file: " + path)
    (magic, version, header_size, flags, checksum_algo, ecc_scheme, ecc_strength, reserved,
     file_size, map_offset, map_count, map_crc32, meta_offset, meta_size, header_crc32,
     ecc_offset) = struct.unpack("<4sIHHBBBBQQIIQIIQ", data[:64])
    layers = {}
    for i in range(map_count):
        off = map_offset + i * 48
        (layer, role, dtype, elements, toff, tsize, crc, scale, zp, qgroup, resv) = struct.unpack(
            "<HBBQQQIfiII", data[off:off + 48])
        raw = data[toff:toff + tsize]
        entry = {"layer": layer, "role": role, "dtype": dtype, "elements": elements,
                 "offset": toff, "size": tsize, "scale": scale, "zero_point": zp,
                 "raw": raw, "qgroup": qgroup}
        if dtype == DTYPE_INT8:
            codes = list(struct.unpack("<%db" % elements, raw[:elements]))
            entry["codes"] = codes
        layers.setdefault(layer, {})[role] = entry  # role 0 = weights, 1 = biases
    return {"layers": layers, "version": version, "meta_offset": meta_offset, "meta_size": meta_size}


def layer_float_w(layer):
    w = layer[0]
    s = w["scale"] if w["scale"] != 0 else 1.0
    zp = w["zero_point"]
    return [s * (c - zp) for c in w["codes"]]


def layer_float_b(layer):
    b = layer[1]
    raw = b["raw"]
    n = b["elements"]
    if b["dtype"] == DTYPE_FP32:
        return list(struct.unpack("<%df" % n, raw[:4 * n]))
    if b["dtype"] == 3:
        s = b["scale"] if b["scale"] else 1.0
        codes = struct.unpack("<%db" % n, raw[:n])
        return [s * (c - b["zero_point"]) for c in codes]
    raise ValueError("unsupported bias dtype %d" % b["dtype"])


def net_layers(info):
    out = []
    for li in sorted(info["layers"].keys()):
        w = layer_float_w(info["layers"][li])
        b = layer_float_b(info["layers"][li])
        out.append({"w": w, "b": b, "in": len(b) and (len(w) // len(b)), "out": len(b)})
    return out


def forward_float(net, x, hidden_relu=True, linear_last=True):
    a = list(x)
    for i, L in enumerate(net):
        n_in, n_out = L["in"], L["out"]
        y = []
        for j in range(n_out):
            s = L["b"][j]
            row = j * n_in
            for k in range(n_in):
                s += a[k] * L["w"][row + k]
            if (i < len(net) - 1) or not linear_last:
                if hidden_relu and i < len(net) - 1 and s < 0:
                    s = 0.0
            y.append(s)
        a = y
    return a
