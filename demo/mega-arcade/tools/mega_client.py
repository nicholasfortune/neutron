#!/usr/bin/env python3
"""Stdlib serial client for the Mega Arcade firmware (no pyserial needed)."""
import os
import select
import struct
import termios
import time

PORT = os.environ.get("MEGA_PORT", "/dev/ttyACM0")
BAUD = termios.B115200


class MegaError(Exception):
    pass


class Mega:
    def __init__(self, port=PORT):
        self.port = port
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(self.fd)
        attrs[0] = 0  # iflag
        attrs[1] = 0  # oflag
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0  # lflag
        attrs[4] = BAUD
        attrs[5] = BAUD
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.buf = b""
        self.info_text = ""
        self._connect()

    def _connect(self, timeout=6.0):
        """The board resets when the port opens; wait for the bootloader, then ping."""
        time.sleep(2.4)
        end = time.time() + timeout
        while time.time() < end:
            self.buf = b""
            try:
                self._write(b"P")
                line = self._read_line(timeout=0.4)
                if line.startswith("PONG"):
                    self.version = line.split(" ", 1)[1] if " " in line else "?"
                    return
            except (TimeoutError, MegaError):
                pass
        raise MegaError("no PONG from Mega on " + self.port)

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass

    def _write(self, data):
        b = bytes(data)
        off = 0
        while off < len(b):
            try:
                off += os.write(self.fd, b[off:])
            except BlockingIOError:
                select.select([], [self.fd], [], 0.1)

    def _read_exact(self, n, timeout=3.0):
        end = time.time() + timeout
        while len(self.buf) < n:
            left = end - time.time()
            if left <= 0:
                raise TimeoutError("serial read timeout (%d/%d bytes)" % (len(self.buf), n))
            r, _, _ = select.select([self.fd], [], [], left)
            if r:
                try:
                    chunk = os.read(self.fd, 4096)
                except BlockingIOError:
                    continue
                if chunk:
                    self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _read_line(self, timeout=3.0):
        end = time.time() + timeout
        while b"\n" not in self.buf:
            left = end - time.time()
            if left <= 0:
                raise TimeoutError("serial line timeout")
            r, _, _ = select.select([self.fd], [], [], left)
            if r:
                try:
                    chunk = os.read(self.fd, 4096)
                except BlockingIOError:
                    continue
                if chunk:
                    self.buf += chunk
        i = self.buf.index(b"\n")
        line, self.buf = self.buf[:i], self.buf[i + 1:]
        return line.decode("ascii", "replace").strip()

    def _read_text_block(self, timeout=3.0):
        lines = []
        end = time.time() + timeout
        while True:
            line = self._read_line(timeout=max(0.1, end - time.time()))
            if line == "OK":
                return lines
            lines.append(line)

    def ping(self):
        self._write(b"P")
        return self._read_line()

    def info(self):
        self._write(b"I")
        lines = self._read_text_block()
        self.info_text = "\n".join(lines)
        d = {}
        for ln in lines:
            if "=" in ln:
                k, v = ln.split("=", 1)
                d[k.strip()] = v.strip()
        return d

    def race_step(self, inputs):
        """inputs: 10 ints in -127..127. Returns (steer, throttle, us)."""
        b = bytearray([ord("S")])
        b.extend((x & 0xFF) for x in inputs)
        self._write(b)
        raw = self._read_exact(7)
        if raw[0] != ord("s"):
            raise MegaError("bad race frame header %r" % raw[:1])
        steer, throttle, us = struct.unpack("<hhH", raw[1:7])
        return steer / 10000.0, throttle / 10000.0, us

    def digit(self, pixels):
        """pixels: 196 ints in -127..127. Returns (10 logits, us)."""
        if len(pixels) != 196:
            raise ValueError("need 196 pixels")
        b = bytearray([ord("D")])
        b.extend((x & 0xFF) for x in pixels)
        self._write(b)
        raw = self._read_exact(23, timeout=2.0)
        if raw[0] != ord("d"):
            raise MegaError("bad digit frame header %r" % raw[:1])
        logits = list(struct.unpack("<10h", raw[1:21]))
        us = struct.unpack("<H", raw[21:23])[0]
        return [v / 1000.0 for v in logits], us

    def benchmark(self, timeout=30.0):
        self._write(b"B")
        lines = self._read_text_block(timeout=timeout)
        d = {}
        for ln in lines:
            if "=" in ln:
                k, v = ln.split("=", 1)
                d[k.strip()] = v.strip()
        d["lines"] = lines
        return d


if __name__ == "__main__":
    import json
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    m = Mega()
    print("version:", m.version)
    print("info:", m.info())
    with open("data/digits_test.json") as f:
        digits = json.load(f)
    logits, us = m.digit(digits[0]["pixels"])
    print("digit0 label=%d logits=%s us=%d" % (digits[0]["label"], [round(v, 2) for v in logits], us))
    ok = 0
    times = []
    for i in range(50):
        lg, u = m.digit(digits[i]["pixels"])
        ok += max(range(10), key=lambda k: lg[k]) == digits[i]["label"]
        times.append(u)
    print("first 50 test samples: %d/50 correct, us min/avg/max = %d/%.0f/%d" %
          (ok, min(times), sum(times) / len(times), max(times)))
    print("race:", m.race_step([100, 90, 80, 76, 70, 76, 80, 90, 100, 40]))
    print("bench:", {k: v for k, v in m.benchmark().items() if k != "lines"})
    m.close()
