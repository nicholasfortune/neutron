# Mega Arcade

The Arduino Mega 2560 as the **inference agent** for two living-room demos, rendered
and played in a browser. Models are trained on the PC with Neutron (`neutroncli -dtype int8`),
exported to PROGMEM, and the Mega runs every inference over a binary serial link; the
local Python bridge streams the results to an interactive web page with inference stats.
The board kernel uses offset-binary int8 MACs with fixed-point hidden-layer requantisation
(only the final output layer is float), so inference is dominated by the AVR `MUL` chain.

This demo lives in `demo/mega-arcade/` inside the Neutron repository; the library, CLI and
format docs are at the repository root.

## Run

```bash
# from the repository root (build the CLI once)
g++ neutroncli.cpp -o bin/neutroncli -O2 -pthread

# 1. train + export (already done; rerun to rebuild from scratch)
python3 -I demo/mega-arcade/tools/prepare_mnist.py      # MNIST -> 14x14 CSVs (16k raw + 16k drawn-style aug)
python3 -I demo/mega-arcade/tools/race_sim.py gen-data  # expert driver -> race_train.csv
bin/neutroncli train demo/mega-arcade/data/digits_train.csv demo/mega-arcade/models/digits_i8.neu \
    196 64 10 -epochs 200 -lr 0.01 -seed 7 -batch 32 -threads 8 -dtype int8 \
    -name "digits-14x14-v3" -desc "14x14 MNIST MLP 196-64-10 int8 weights, 32k samples (16k raw + 16k drawn-style)"
python3 -I demo/mega-arcade/tools/calibrate_digits.py   # temperature + 10 biases -> models/digits_calibration.json
python3 -I demo/mega-arcade/tools/train_race.py         # fast expert -> imitation -> 2 DAgger rounds -> models/race_i8.neu (37 s)
python3 -I demo/mega-arcade/tools/export_models.py      # calibrate int8 activations + fixed-point requant -> models_generated.h

# 2. flash the Mega (already flashed; required after regenerating the header)
arduino-cli compile --fqbn arduino:avr:mega demo/mega-arcade/arduino/mega_arcade
arduino-cli upload  -p /dev/ttyACM0 --fqbn arduino:avr:mega demo/mega-arcade/arduino/mega_arcade

# 3. start the bridge and open the page
python3 -u demo/mega-arcade/server.py                  # http://127.0.0.1:8099
```

If your board is on a different serial port, set `MEGA_PORT` for the bridge (for example
`MEGA_PORT=/dev/ttyUSB0 python3 -u demo/mega-arcade/server.py`) and adjust the `upload -p`
argument. `train_race.py` builds the CLI path from the repository root; set `NEUTRONCLI`
if your binary lives elsewhere.

The public MNIST IDX files are in `demo/mega-arcade/data/mnist/`; `prepare_mnist.py`
regenerates the CSVs and drawn-style test JSON from them. The 32k-row generated
`data/digits_train.csv` (~45 MB) and the other generated data files are gitignored;
`data/digits_test.json`, `models/` and `models_generated.h` are checked in so the demo
can be run without retraining.

Open **http://127.0.0.1:8099** and use the two tabs:

- **🏁 Race pilot** — top-down race, first to 3 laps. The **orange MEGA car** is driven
  entirely by the Mega: the JS game loop computes its 9 sensor rays + speed, sends the
  10 int8 inputs to the bridge, and applies the steer/throttle the Mega returns. You
  race against it in the green car with **WASD / arrow keys**. The side panel shows
  the Mega's own `micros()` inference time (live, avg, min/max, sparkline), serial
  round-trip, steer/throttle outputs, sensors and model info.
- **✏️ Digits** — draw a digit with the mouse or touch; the page **predicts live**
  while you draw (throttled ~9×/s, one Mega request in flight). Strokes are cropped
  to their ink bbox and fitted to a centred 20×20 box of a 28×28 buffer (bilinear),
  then 2×2 average pooled to 14×14 — the same normalisation MNIST uses — and the
  14×14 input actually sent to the Mega is shown next to the canvas. "Random test
  sample" replays a held-out MNIST sample directly. The page shows the live
  prediction, calibrated confidence, probability bars, and Mega timing. "Run
  200/1000 samples on Mega" streams the held-out test set through the Mega and
  reports accuracy, confusion matrix, µs stats and throughput. "Run 12-sample float
  SGD benchmark on Mega" trains a tiny 8×8→8→10 float net on the board itself and
  projects the time for the real digit model vs the PC.

## What runs where

```
PC browser (web/index.html)  ⇄  server.py (stdlib HTTP, port 8099)  ⇄  /dev/ttyACM0  ⇄  Mega 2560 firmware
  race physics + rendering        JSON API + serial framing           115200 8N1          int8 kernel (avr_int8.hpp)
  digit grid + charts             tools/mega_client.py (no pyserial)                      models in PROGMEM
```

- **Models** (trained on PC with Neutron, int8 weights + fp32 biases):
  - race: 10-32-16-2 (sensors+speed → steer, throttle), 864 int8 codes + 50 fp32 biases,
    864 MACs; imitation of a tuned fast pure-pursuit expert (7.18 laps / 40 s = 5.59 s/lap)
    plus 2 DAgger rounds on states visited by the int8 pilot, 10,800 samples total.
    Training wall time: 7.33 s + 9.96 s + 12.64 s = **29.9 s** for three 200-epoch runs
    (batch 32, 8 threads); dataset gen 0.29 s, DAgger collection ~4 s, total pipeline
    37.1 s. Fixed-point int8 closed loop over 5 starts: **7.01–7.12 laps / 40 s,
    99.5–99.7 % on track**; on the Mega over HTTP: **7.01–7.15 laps / 40 s,
    99.5–99.8 % on track**. (v1, the slow expert: 5.67 laps / 40 s, 7.05 s/lap.)
  - digits: 196-64-10 (14×14 MNIST, 2×2 pooled), 13,184 int8 codes + 74 4-byte biases,
    13,184 MACs; 32,000 training samples (16k raw MNIST + 16k drawn-style: binarised,
    thickened, bbox-normalised to 20×20); PC training 104.9 s (200 epochs, 8 threads);
    host & int8-sim test accuracy **96.3 %** (963/1000; v2 196-64-10 on 16k raw was
    96.5 %); on the Mega **96.3 %** (963/1000) with 3→8 errors 3/101. The drawn-style augmentation targets hand-drawn input: on a stress set
    of 1000 thick binary strokes (`data/digits_test_drawn.json`) the old 16k model
    scored 67.2 % and confused 24/97 drawn 3s as 8 (the "3 and 8 swapped" bug);
    v3 scores **92.6 %** (3→8 errors down to 8/97). The page's stroke preprocessor
    (crop → fit 20×20 → 2×2 pool) reproduces the same normalisation for live drawings.
    Raw MSE outputs are in ~0..1, shown through a fitted softmax calibration
    `p = softmax(T * raw + bias)` with T = 11.4768 and 10 biases fitted on 1000
    held-out MNIST-train images (`models/digits_calibration.json`): test NLL 1.624 →
    0.144, ECE 0.760 → 0.009; 98 % of samples have calibrated prob ≥ 0.5 at 97.1 %
    accuracy. Low-probability outputs show "· unsure" in the UI, and the page does
    not send a blank canvas.
- **Export** (`tools/export_models.py`): parses the Neutron v3 `.neu` tensor map (int8
  codes, scale, zero_point, biases), calibrates per-layer **activation scales** on
  training activations (symmetric int8 activations), folds the zero-point correction
  into an integer adjusted bias for every hidden neuron, and emits offset-binary (q+128)
  PROGMEM weights plus fixed-point hidden requantisation (`pre`, `mult`, `post`). The
  last layer keeps a float adjusted bias and `c1` scale so the serial/UI output contract
  stays unchanged. It first simulates the exact integer kernel in Python: int8 sim matches
  float accuracy on digits (**96.3 %**) and race (**7.01–7.12 laps, 99.5–99.7 %**).
- **Firmware** (`arduino/mega_arcade`): **25,056 B flash (9 %), 1,026 B static RAM,
  7,159 B free**. `avr_int8.hpp` is an int8-activation kernel: offset-binary uint8
  activations and weights; the hidden-layer `dot8` loop is inline AVR assembly (X = RAM
  activations, Z = PROGMEM weights, one `MUL` per MAC, uint32 accumulator, no pointer or
  accumulator spills); hidden layers requantise with fixed-point
  `((acc >> pre) * mult) >> post`, and only the final layer uses float for the output
  contract. Benchmarks on the board:
  - digits inference (13,184 MACs): **~15.38 ms** avg (min 15.364 / max 15.388 ms; was
    **27.08 ms** with soft-float hidden requant → **1.76× / 43 % faster**). The first
    naive kernel took 51.7 ms because 16-bit multiply helper calls were the culprit.
  - race inference (864 MACs): **~2.59 ms** avg (min 2.588 / max 2.596 ms; was
    **4.25 ms** → **1.64× / 39 % faster**)
  - serial round trip: **~36.8 ms** per digit (196-byte request + 23-byte reply at
    115200; was ~49.2 ms measured the same way), **~5.7 ms** HTTP round trip per race
    step (was ~7.3 ms documented)
  - Mega-driven race over HTTP, 40 s closed loop from 5 starts: **7.01–7.15 laps
    (5.59–5.71 s/lap), 99.5–99.8 % on track**, 5.7 ms average round trip
  - digits batch on Mega (v3): **96.3 %** (963/1000) over the full test set at 15.38 ms
    avg, 3→8 errors 3/101; first 200 test samples **95.5 %** (191/200); 200 drawn-style
    strokes **92.0 %** (184/200; 26/26 drawn 3s correct, 0 3→8 errors)
  - on-Mega training benchmark (tiny 8×8→8→10 float net, 610 params, 12 samples × 2
    epochs, soft-float backprop): **22,612 µs/step**, 542 ms total, accuracy 2/12→5/12.
    Scaled by parameter ratio to the real 196-64-10 model: ~491 ms/sample → ~262 min per
    32,000-sample epoch → **~874 h (~36 days) for 200 epochs, vs 104.9 s on the PC**.

## Serial protocol (115200, binary, little-endian)

| Request | Bytes | Reply |
|---|---|---|
| `'P'` | 1 | ASCII `PONG mega-arcade 1.0\n` |
| `'I'` | 1 | ASCII info lines then `OK\n` |
| `'S'` + 10 int8 inputs (quantised `x·127`) | 11 | `'s'`, int16 steer×10000, int16 throttle×10000, uint16 µs (7 B) |
| `'D'` + 196 int8 pixels (0..127) | 197 | `'d'`, 10 × int16 logit×1000, uint16 µs (23 B) |
| `'B'` | 1 | ASCII benchmark lines then `OK\n` |

## Layout

| Path | Role |
|---|---|
| `web/index.html` | Single-page UI (race + digits, canvas rendering, stats, charts) |
| `server.py` | Stdlib HTTP + serial bridge, batch runner, benchmark endpoint |
| `tools/mega_client.py` | Stdlib serial client (termios), waits for the Mega bootloader on open |
| `tools/prepare_mnist.py` | MNIST IDX → 14×14 CSVs (raw + drawn-style augmentation) + `digits_test.json` + `digits_test_drawn.json` |
| `tools/race_sim.py` | Track spline, grid rasteriser, rays, car physics, expert driver, dataset, closed-loop eval |
| `tools/train_race.py` | Fast expert → data → timed Neutron training → DAgger → int8 closed-loop eval → `models/race_train_report.json` |
| `tools/calibrate_digits.py` | Fits softmax temperature + class biases on held-out MNIST-train images → `models/digits_calibration.json` |
| `tools/export_models.py` | `.neu` → calibration → int8 kernel params → `models_generated.h`, `model_stats.json` |
| `tools/neu.py` | Read-only Neutron v3 `.neu` parser (int8 + biases) |
| `tools/eval_csv.py` | Host float accuracy check |
| `arduino/mega_arcade/` | Firmware: `mega_arcade.ino`, `avr_int8.hpp`, `models_generated.h` |
| `models/` | `digits_i8.neu`, `race_i8.neu`, `model_stats.json` |
| `data/` | `mnist/` IDX inputs and `digits_test.json` (checked in); pooled CSVs and `race_train.csv` are generated |

## Notes / things to try next

- The race JS loop mirrors `tools/race_sim.py` physics exactly; the retrained Mega
  model was validated closed-loop in Python with the fixed-point kernel (7.01–7.12
  laps / 40 s) and then through HTTP on the board (7.01–7.15 laps / 40 s from five
  different starts).
- Training a faster pilot took 37 s end-to-end; the first round (pure imitation) only
  managed 0.9 laps before crashing, DAgger round 2 reached 7.01+ laps across all starts.
- Digits: the 14×14 pooling costs a few points versus 28×28; a 196-64-10 or 28×28→8×8
  variant would trade flash/time for accuracy. The model is int8 weights + calibrated
  int8 activations (W8A8-style) with fixed-point hidden requantisation; only the final
  layer uses float so the existing protocol stays unchanged.
- Speed levers if wanted: unroll the inner dot loops for the fixed 196/64/10 sizes,
  try `-O2` in the AVR build, or move the last layer to fixed-point outputs. The hidden
  loops now do one `mul` per MAC in inline asm and no soft-float requantisation; the
  remaining digits time (15.38 ms) is mostly the 13,184-MAC chain plus the last layer
  and loop overhead.
- UI polling: `/api/status` every 5 s; if the Mega is unplugged the status pill goes red
  and the race pauses/retries. Reconnect: replug USB, then `python3 server.py` again.
