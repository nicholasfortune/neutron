## Table of Contents
1. [README.md](README.md) - General info
2. [BUILD.md](docs/BUILD.md) - Build and implimentation info
3. [BINARY.md](docs/BINARY.md) - Custom (`.neu`) file format info

# What is Neutron?
Neutron is a **zero-dependency**, **ultra-lightweight** C++ neural engine designed for **high-performance CPU inference and training** on **any system**.
- **Zero Dependencies:** Built entirely with the C++ Standard Library (`std::`). If you have a compiler, you have a neural network.
- **Ultra-Lightweight, Fully CPU-based:** The whole library (`neutron.hpp`, about 120 KiB) is a single header and is natively optimized for CPU execution. Perfect for embedded systems.
- **Fits a microcontroller too:** define `NEUTRON_NO_IO` for a target without files or console, move models with `save_bytes`/`from_bytes`, and run inference at another precision: `quantised_model<4|8|16>` (integer, for targets with no FPU) or `float_model<fp32|fp16|bf16>` (`examples/arduino_xor` runs all of them on a board with a C++ standard library). For targets that have none, such as Arduino AVR, `neutroncli export` writes an integer model as a C header of flash tables and the standalone `neutron_mcu.hpp` kernel runs them with fixed buffers (`examples/arduino_mcu_xor`).
- **Trains, not just runs:** `forward_pass`, `backpropagation`, `apply_gradients` and `train_step`, with a seeded constructor so a run is reproducible. Mini-batches can be spread over the cores with the optional `parallel.hpp` (and `-batch`/`-threads` in the CLI).
- **Dead Simple Custom Binary Format (.neu):** v3 is a 64 byte header, a typed tensor map and a metadata blob, and every byte is covered by a CRC-32. Weights can be fp32, fp16, bf16, int8, uint8, int4, uint4 or int16, with Reed-Solomon error correction if you ask for it. Simple writing, simple reading.
- **Library and CLI:** Works as both a library (**Header file only!**) and a useful CLI that trains a network from a CSV, runs predictions, verifies and repairs models, and runs the test suite.

For more info about the `.neu` binary format, see [BINARY.md](docs/BINARY.md).

# Quick look
```bash
# train a network from a CSV of input/output pairs (first columns are inputs, last are outputs)
neutroncli train "xor.csv" "xor.neu" 2 4 1 -epochs 1000 -lr 0.05 -seed 36

# pre-training on a bigger dataset: average the gradient over mini-batches and spread them over threads
neutroncli train "data.csv" "model.neu" 20 64 64 10 -epochs 200 -lr 0.01 -seed 42 -batch 64 -threads 8

# use it, check it, look inside it
neutroncli forward "xor.neu" 0 1
neutroncli verify "xor.neu"
neutroncli read "xor.neu"

# for a target with no C++ standard library: an integer model as a C header of flash tables
neutroncli export "xor.neu" "xor_model.h" -calibrate "xor.csv" -bits 8 -vectors "xor.csv"

# run every test (prints how long each one took, plus a speed test)
neutroncli test
```

Want a smaller file? `-dtype int8` (or fp16, int4, ...) stores the weights quantised and the biases stay fp32 so the outputs stay accurate. `-ecc 16` adds Reed-Solomon parity, `-name` and `-desc` write metadata into the file. `neutroncli help` lists everything.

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