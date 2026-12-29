## Table of Contents
1. [README.md](README.md) - General info
2. [BUILD.md](docs/BUILD.md) - Build and implimentation info
3. [BINARY.md](docs/BINARY.md) - Custom (`.neu`) file format info

# What is Neutron?
Neutron is a **zero-dependency**, **ultra-lightweight** C++ neural engine designed for **high-performance CPU inference and training** on **any system**.
- **Zero Dependencies:** Built entirely with the C++ Standard Library (`std::`). If you have a compiler, you have a neural network.
- **Ultra-Lightweight, Fully CPU-based:** The whole library (`neutron.hpp`, about 133 KiB) is a single header and is natively optimized for CPU execution. Perfect for embedded systems.
- **Fits a microcontroller too:** define `NEUTRON_NO_IO` for a target without files or console, move models with `save_bytes`/`from_bytes`, and run inference at another precision: `quantised_model<4|8|16>` (integer, for targets with no FPU), `native_model<4|8|16>` (runs the stored integer `.neu` weights directly using the embedded execution plan), or `float_model<fp32|fp16|bf16>` (`examples/arduino_xor` runs all of them on a board with a C++ standard library). For targets that have none, such as Arduino AVR, `neutroncli export` writes an integer model as a C header of flash tables and the standalone `neutron_mcu.hpp` kernel runs them with fixed buffers (`examples/arduino_mcu_xor`).
- **Trains, not just runs:** `forward_pass`, `backpropagation`, `apply_gradients` and `train_step`, with a seeded constructor so a run is reproducible. Mini-batches can be spread over the cores with the optional `parallel.hpp` (and `-batch`/`-threads` in the CLI).
- **Dead Simple Custom Binary Format (.neu):** v3 is a 64 byte header, a typed tensor map and a metadata blob, and every byte is covered by a CRC-32. Weights can be fp32, fp16, bf16, int8, uint8, int4, uint4 or int16, with Reed-Solomon error correction if you ask for it. Simple writing, simple reading.
- **Library and CLI:** Works as both a library (**Header file only!**) and a useful CLI that trains regression or `-output softmax` classifiers from a CSV (with validation, best checkpoints, seeded shuffling and resume), evaluates accuracy and confusion matrices, calibrates probabilities, dumps metadata as JSON, verifies and repairs models, exports MCU tables, and runs the test suite.

For more info about the `.neu` binary format, see [BINARY.md](docs/BINARY.md).

# Quick look
```bash
# train a network from a CSV of input/output pairs (first columns are inputs, last are outputs)
neutroncli train "xor.csv" "xor.neu" 2 4 1 -epochs 1000 -lr 0.05 -seed 36

# pre-training on a bigger dataset: average the gradient over mini-batches and spread them over threads
neutroncli train "data.csv" "model.neu" 20 64 64 10 -epochs 200 -lr 0.01 -seed 42 -batch 64 -threads 8

# classification: softmax + cross-entropy, labels, validation, best checkpoint, seeded shuffling
neutroncli train "digits.csv" "digits.neu" 64 32 10 -output softmax -epochs 200 -lr 0.01 -seed 42 \
    -labels "0,1,2,3,4,5,6,7,8,9" -val "digits_val.csv" -save-best -shuffle -preprocess "pixels / 255"

# score it, calibrate it, resume it, inspect it
neutroncli eval "digits.neu" "digits_test.csv"
neutroncli calibrate "digits.neu" "digits_val.csv" -out "digits_calibrated.neu"
neutroncli eval "digits_calibrated.neu" "digits_test.csv" -calibrated
neutroncli train "digits_extra.csv" "digits_more.neu" -load "digits.neu" -epochs 50 -lr 0.005 -seed 43

# use it, check it, look inside it
neutroncli forward "xor.neu" 0 1
neutroncli verify "xor.neu"
neutroncli read "xor.neu"
neutroncli read --json "xor.neu"

# add an execution plan to an existing integer model for native_model without changing its weights
neutroncli quantise "digits.neu" "digits_val.csv" -out "digits_planned.neu"

# for a target with no C++ standard library: an integer model as a C header of flash tables
neutroncli export "xor.neu" "xor_model.h" -calibrate "xor.csv" -bits 8 -vectors "xor.csv"

# run every test (prints how long each one took, plus a speed test)
neutroncli test
```

Want a smaller file? `-dtype int8` (or fp16, int4, ...) stores the weights quantised and the biases stay fp32 so the outputs stay accurate; integer dtypes also embed the execution plan (tag 13) that lets `native_model<4|8|16>` run those stored weights directly (pass `-no-plan` to skip it). `-ecc 16` adds Reed-Solomon parity, `-name` and `-desc` write metadata into the file. `neutroncli help` lists everything.

# Demo on an Arduino Mega 2560

**Mega Arcade** ([`demo/mega-arcade`](demo/mega-arcade)) runs Neutron `.neu` models on a genuine Arduino Mega 2560 (ATmega2560, 16 MHz, 8 KiB SRAM, 256 KiB flash, no FPU). The models are trained and int8-quantised on the PC with `neutroncli -dtype int8`, exported to PROGMEM, and the Mega runs every inference over a 115200 baud serial link while a browser renders a race game (the Mega drives the orange car) and a live digit canvas. Measured on the board:

| | Race pilot | Digits |
|---|---|---|
| Model | 10-32-16-2, int8 weights + 4-byte biases; 864 codes, 50 biases, 864 MACs | 196-64-10 on 14×14 MNIST (2×2 pooled), int8 weights + 4-byte biases; 13,184 codes, 74 biases, 13,184 MACs |
| Training | imitation of a 7.18 laps/40 s expert + 2 DAgger rounds, 10,800 samples; three 200-epoch runs in 29.9 s (37.1 s end-to-end) | 32,000 samples (16k raw + 16k drawn-style), 200 epochs in 104.9 s on 8 threads |
| Result | int8 sim 7.01–7.12 laps/40 s, 99.5–99.7 % on track; on the Mega over HTTP 7.01–7.15 laps (5.59–5.71 s/lap), 99.5–99.8 % on track | host and int8 sim **96.3 %** (963/1000); on the Mega **96.3 %** (963/1000) and first 200 **95.5 %** (191/200), **92.0 %** (184/200) thick drawn strokes, 26/26 drawn 3s correct and zero 3→8 errors |
| Board speed | **~2.59 ms** per inference (was ~4.27 ms, **1.64× faster**), ~5.7 ms HTTP round trip per race step | **~15.38 ms** per inference (was ~27.1 ms, **1.76× faster**), ~36.8 ms raw serial round trip per digit |

- Firmware: 25,056 B flash (9 %), 1,026 B static RAM, 7,159 B free RAM at boot. Hidden layers requantise with fixed-point integer arithmetic and the MAC loop is inline AVR `dot8` asm (one `MUL` per MAC); only the final output layer is float. Replacing the old soft-float hidden requantisation cut race inference by 39 % and digit inference by 43 %.
- Calibration mattered: fitting a temperature and 10 biases on 1000 held-out MNIST-train images cut the digit model's test NLL from 1.624 to 0.144 and ECE from 0.760 to 0.009.
- The drawn-style augmentation fixed the hand-drawn failure mode: on a 1000-stroke stress set the earlier 16k raw-only model scored 67.2 % and confused 24/97 drawn 3s as 8; the 32k model scored 92.6 % and cut 3→8 errors to 8/97 (on the Mega's 200-stroke batch, 26/26 drawn 3s were correct with zero 3→8 errors).
- DAgger mattered too: pure imitation managed only 0.9 laps before crashing; round 2 reached 7.01+ laps across every start.
- Training on the Mega itself is not practical: a tiny 8×8→8→10 float net (610 params, 12 samples × 2 epochs, soft-float backprop) took 22,612 µs/step; scaled to the 196-64-10 digit model that projects to ~874 h (~36 days) for 200 epochs, versus 104.9 s on the PC.

An earlier two-moons bring-up on the same board (`neutron-mega`, 2-16-16-1 int8) fitted its 304 weight codes + 33 fp32 biases into 436 B of parameter flash (vs 1,348 B as fp32), a 10,390 B sketch / 502 B static RAM, matched host parity on 6/6 probes with delta 0.000000, scored 298/300 (99.3 %), and ran at ~11.9 ms per inference at 16 MHz.

Those demos shaped the 1.0 release: softmax + cross-entropy training, validation and best checkpoints, seeded shuffling, resume, `eval` with accuracy and confusion matrices, `calibrate` stored as metadata, labels/preprocessing/dataset fingerprints, `read --json`, and integer export that keeps softmax logits and calibration constants for the device.

# License
This software is licensed under the [GNU GPL v3](LICENSE) license.
### **Your Rights:**
- **Use:** Run the software for **any purpose**, including commercial and private use.
- **Study & Modify:** Access the source code and modify it to suit your needs.
- **Distribute:** **Copy, share, and distribute** both original and modified versions of the software.

### **Your Obligations:**
- Derivative works **must also be GPLv3**.
- You **cannot add extra restrictions**.
- Installation info **must be provided** if distributing in consumer hardware.

### Disclaimer
**No Warranty:** This software is provided "as is" without warranty of **any kind**.
<br><br><br>
The GPL only applies when you distribute code. 
Please read the [whole license for more details.](LICENSE)