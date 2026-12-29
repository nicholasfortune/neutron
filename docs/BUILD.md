# Neutron Building Guide
You can build this project however you want, but I recommend g++ from GCC.


### Building the CLI For Windows
To get a CLI, open the root directory in terminal, and then choose from the following commands:

**For a stable CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli.exe -pthread`


**For an optimized CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli.exe -O3 -march=native -mtune=native -flto -DNDEBUG -pthread`


### Building the CLI For Linux
To get a CLI, open the root directory in terminal, and then choose from the following commands:


**For a stable CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli -pthread`


**For an optimized CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli -O3 -march=native -mtune=native -flto -DNDEBUG -pthread`

`-pthread` links the threading the multithreaded trainer uses. Current glibc links without it, but other C libraries need it.


# Running the tests
Every test lives in the CLI, so once it is built just run:

`./bin/neutroncli test`

It prints one line per test, how long each took, and exits non-zero if anything failed. The `network: speed` test also prints the cost of one inference (`forward_pass`), one training step (`train_step`) and one save plus read of the same 16-64-64-4 network, and a line for a 784-128-64-10 network, so you can see if your build is slow at a glance. Everything in `tests/` is header only and needs nothing but the compiler.


# Speed
The plain `g++ neutroncli.cpp` build has no optimiser. Numbers on an x86-64 desktop core (best of five runs, g++):

| Build flags | `forward_pass` (16-64-64-4) | `train_step` | 784-128-64-10 forward / train | save / read (22 KB) |
|---|---|---|---|---|
| `g++ neutroncli.cpp` | 7.0 us | 41 us | 101 / 360 us | 0.11 / 0.08 ms |
| `-O2` | 0.73 us | 7.0 us | 12 / 87 us | 0.06 / 0.02 ms |
| `-O3 -march=native -mtune=native -DNDEBUG` | 0.45 us | 1.7 us | 10 / 33 us | 0.06 / 0.02 ms |

So use the optimised build from the top of this page for anything real. `-O3` is what turns the optimiser's vectoriser loose on training; `-march=native` adds a little more.

The forward pass sums each weight row against the inputs with `helper::dot`, which uses AVX2, SSE2 or NEON when the target has it and a plain loop otherwise (a microcontroller gets the plain loop). SIMD adds the lanes in a different order, so two builds can differ in the last bits of an output: stay on one build when comparing results bit for bit. With that helper in place `-ffast-math` no longer buys anything for the forward pass, and it still stops the CSV reader from spotting a `nan`, so it is not worth turning on.

Storage is bound by the CRC-32 and the dtype codecs. On a microcontroller build you can trade speed for ROM: define `NEUTRON_SMALL_CRC` to use a 64 byte CRC table instead of the default 8 KB one (about ten times slower).

## Multithreading
`parallel.hpp`, next to `neutron.hpp`, is the only part of the library that uses threads. It holds `neutron::parallel::trainer`, which runs a mini-batch on a pool of threads: every sample gets its forward and backward pass on a worker, the gradients are added up and applied to the network once. The CLI uses it for `-batch` and `-threads`.

Measured on a 14 thread laptop (2 fast cores and 8 small ones, which only reaches about 4-5x on pure arithmetic), 784-128-64-10 network, best of several runs:

| threads | batch of 64 | batch of 256 |
|---|---|---|
| 1 | 1.00x | 1.00x |
| 2 | 1.79x | 1.94x |
| 4 | 1.93x | 2.01x |
| 8 | 2.28x | 2.76x |

Batches too small to pay for a wake-up run on the calling thread instead, so a small batch costs the same as the single threaded loop and a batch of one is exactly a `train_step`.

A run repeats exactly for a given thread count. Different thread counts can differ in the last bits because the partial gradients are added up in a different grouping; the reported batch loss is added up in sample order, so it does not depend on the thread count at all. This machine's 14 logical threads mix hyperthreads with slower cores, and 14 threads were slower than 8 on training, so try `-threads 4` or `-threads 8` on laptops like that.

Two loops can be made allocation free, which matters on a microcontroller and helps a little everywhere:

- **Training**: keep a `neutron::network::train_workspace` around and pass it to `train_step`. After the first step the loop calls `new` zero times.
- **Inference**: pass your own `output` buffer to `forward_pass`. The second call onwards reuses its vectors and allocates nothing.

```cpp
neutron::network::train_workspace workspace;
neutron::network::output prediction;

for (int epoch = 0; epoch < epochs; epoch++)
{
    for (size_t i = 0; i < inputs.size(); i++)
    {
        float loss = my_network.train_step(inputs[i], targets[i], 0.01f, workspace); // no allocations after the first step
    }
}

my_network.forward_pass(some_input, prediction); // reuses prediction's buffers
```

## Microcontrollers
`neutron.hpp` compiles for a bare target with `-Os -fno-exceptions -fno-rtti` plus one more switch, `-DNEUTRON_NO_IO`. That drops `<iostream>`, `<fstream>` and the unused `<filesystem>`, compiles the error messages out (they stream into a null sink), makes `output_network()` a no-op, removes the unseeded constructor (it would need `std::random_device`, so use `network(sizes, seed)`), and replaces the path based `save_network()` and `read_network()` with byte buffers:

- `network::save_bytes(out, options)` builds the whole v3 `.neu` image in memory: put it in flash, send it over a port, whatever.
- `network::from_bytes(bytes, length)` reads one back from memory.

With a workspace the training and inference loops still allocate nothing after the first call; what remains on the heap is the network's own weight and bias vectors.

### Reduced-precision models
`read_network` decodes every tensor into floats, so for the float reference path the `dtype` in a `.neu` file is storage only: narrow weights make the file smaller but are expanded before any maths runs. For integer files, an optional execution plan (metadata tag 13) lets `native_model<4|8|16>` run the stored affine weight codes directly at fixed point without decoding or re-quantising them; `train` embeds a plan automatically for integer weight dtypes unless `-no-plan` is passed, and `neutroncli quantise` adds one to an existing model. Files with no plan still work through `read_network`, or by building a `quantised_model` from the decoded network. The models below keep everything in the chosen precision with the same `forward` / `forward_pass` shape, allocate nothing once built, and take a caller-provided scratch buffer (`scratch_size()` values, reusable between calls).

**Integer models** (`quantised_model<WeightBits>`, aliases `int4_model`, `int8_model`, `int16_model`): integer weights and activations, a wide integer accumulator and one fixed-point requantisation per layer, with no float arithmetic in the inner loop. On an AVR an 8 bit multiply is two cycles against dozens for a soft float multiply, which is where the speed comes from. Weights, activations and biases are symmetric around zero (no zero point), which keeps the inner loop to one multiply and one add per weight at the cost of about a bit of precision. `build()` needs a few sample inputs: it runs one float forward pass each to measure every layer's activation range. Activation scales are per layer; weight scales are per output neuron, so a neuron whose weights are small keeps its code range instead of losing bits to a larger neighbour — worth a quarter of the error for 4 bit XOR (0.08 against 0.32 with one scale per layer). Each neuron carries its own multiplier (two bytes for the 4 and 8 bit models) and two shift counts for that.

| model | weights | activations | accumulator | bytes/weight | notes on an AVR |
|---|---|---|---|---|---|
| `int4_model` | ±7, two packed per byte | int8 | int32 | 0.5 | memory play only: nibble unpacking eats the multiply saving, and ±7 is coarse |
| `int8_model` | ±127 | int8 | int32 | 1 | the sweet spot: the hardware multiply is 2 cycles |
| `int16_model` | ±32767 | int16 | int64 | 2 | the most accurate; 16×16→32 is four `MUL`s plus a 64 bit add |

Measured worst gap from the float output on the test networks: int8 within one output step for XOR (0.008) and 1.4% of full scale on 32-64-32; int16 6e-5 on XOR and 0.006% on 32-64-32; int4 0.08 on XOR and 15% on 32-64-32. Footprint of the 2-4-1 XOR model: int8 52 bytes of weights, int32 biases and per-neuron requantisation plus an 8 byte scratch, int16 114 bytes, int4 46 bytes (a 16-64-64-4 network is 6.3 KB of int8 weights, biases and requantisation, 12.8 KB int16, 3.7 KB int4).

```cpp
neutron::int8_model model;                   // or int4_model / int16_model
model.build(my_network, calibration_inputs); // a few sample inputs; sets every layer's scales
int8_t code_in[2];                           // Model::code_type, model.input_size() values
int8_t code_out[1];                          // model.output_size() values
int8_t scratch[8];                           // model.scratch_size() values, reusable between calls
model.quantise_input(some_input, code_in);
model.forward(code_in, code_out, scratch);   // integer only, allocates nothing
float prediction = model.dequantise_output(code_out[0]);
```

**Native `.neu` integer models** (`native_model<WeightBits>`, aliases `native_int4_model`, `native_int8_model`, `native_int16_model`): load an integer `.neu` file that carries a tag 13 execution plan and run its **stored** affine weight bytes directly. The stored tensor codes are copied verbatim (int4/uint4 packed nibbles, int8/uint8, or int16), the plan supplies activation scales, integer biases and per-neuron requantisation, and `forward()` does no floating point and allocates nothing. The plan's per-layer CRC-32 values tie it to the stored weight and bias bytes, so a missing, corrupt or mismatched plan makes `load()` fail; callers can then fall back to `read_network` or build a `quantised_model` from the float network. A softmax model is run as linear logits (`forward()` returns logit codes; `forward_pass()` returns probabilities).

```cpp
neutron::native_int8_model model;             // or native_int4_model / native_int16_model
if (!model.load("model.neu"))
{
    // no execution plan (or it does not match): fall back to read_network / quantised_model
}
int8_t code_in[2];                           // Model::code_type, model.input_size() values
int8_t code_out[1];                          // model.output_size() values
int8_t scratch[8];                           // model.scratch_size() values, reusable between calls
model.quantise_input(some_input, code_in);
model.forward(code_in, code_out, scratch);   // integer only, stored weights, no float arithmetic
float prediction = model.dequantise_output(code_out[0]);
```

`neutroncli train` embeds the plan automatically when `-dtype` is an integer format (calibrating on a small evenly spaced subset of the training CSV) unless `-no-plan` is passed. For an existing model:

```bash
neutroncli quantise "model.neu" "samples.csv" -out "model_planned.neu"
```

This writes the same tensor bytes with the plan added/replaced in tag 13, preserving checksums, ECC and all other metadata. From the library, `network::save_bytes_with_plan()` / `save_network_with_plan()` do the same for a trained network, and `binary::make_execution_plan()` + `binary::build_image_with_plan()` add or replace a plan on an existing image.

**Floating models** (`float_model<float_format::fp32|fp16|bf16>`, aliases `fp32_model`, `fp16_model`, `bf16_model`): weights, biases and activations are stored in the chosen format (half the memory for fp16 and bf16) and every multiply and add is rounded to it. The arithmetic runs in the format's own scalar type where the compiler has one (`_Float16`, `__bf16`) and in `float` otherwise, rounding through the exact codecs so results repeat on every target (define `NEUTRON_NO_FLOAT16` / `NEUTRON_NO_BFLOAT16` to force the fallback). A 32 bit FPU, which is what most microcontrollers have, is fastest with fp32, and the library's normal path is already float-only; pick fp16 or bf16 when memory matters or when the core has half precision arithmetic. There is nothing to calibrate: `build(network)` copies the weights.

Measured worst gap from the float output for the float formats: fp32 about 1e-7 (a scalar loop against the SIMD dot), fp16 about 0.1% of full scale and bf16 about 1%. The 2-3-2 test network is 68 bytes of weights and biases in fp32 and 34 bytes in fp16 or bf16.

```cpp
neutron::fp16_model model;              // or fp32_model / bf16_model
model.build(my_network);
neutron::fp16_model::scalar in[2];      // model.input_size() values
neutron::fp16_model::scalar out[1];     // model.output_size() values
neutron::fp16_model::scalar scratch[8]; // model.scratch_size() values
model.encode_input(some_input, in);     // float -> the format's scalar
model.forward(in, out, scratch);        // allocates nothing
float prediction = static_cast<float>(out[0]);
```

For both families `forward()` is the embedded entry point and the float in, float out `forward_pass(vector<float>)` is the convenience wrapper for desktop use and tests.

`examples/arduino_xor/arduino_xor.ino` trains XOR in float, builds the int8, int16 and fp16 copies and prints their sizes, predictions and forward pass timings on the board. It includes `neutron.hpp`, so it needs a board whose toolchain ships a C++ standard library (ESP32, RP2040, Teensy, Arduino Due); the 8 bit AVR boards (Uno, Mega) cannot compile `neutron.hpp` at all, and use the export route below instead.

### Integer inference on a target with no C++ standard library
`neutron.hpp` needs `<cstdint>`, `<vector>` and the rest of the C++ standard library, which the Arduino AVR toolchain does not ship. For those targets `neutron_mcu.hpp`, next to it, is the same integer forward pass as `quantised_model`: only the C headers, a plain layer array instead of vectors, and the model's tables read straight out of flash. `neutroncli export` writes those tables as a C header (see `export.hpp`):

`neutroncli export "model.neu" "model.h" -calibrate "data.csv" -vectors "test.csv" -bits 8`

- `-calibrate` is the sample set the export's symmetric per-row integer model's activation scales are measured on (the training CSV, or a representative slice of it); it is still required even when the `.neu` file carries a tag 13 plan, because export builds its own `quantised_model` layout rather than reusing the native plan.
- `-bits 4|8|16` picks the integer width (default 8).
- `-vectors` adds golden vectors: the quantised inputs plus the output codes the desktop model produces for them, so the sketch can check its parity and accuracy on the board with no host.

The command prints the layers and sample counts, the model tables' size in flash plus the size of the golden vectors, the scratch RAM the kernel needs and, with `-vectors`, the quantised model's worst output error against the float network on those vectors.

A softmax model is exported as **logits**: the tables and golden vector output codes are the last layer's logits (the last layer's activation in `neutron_model_layers()` is linear), so `argmax` on the device picks the class and probabilities are a host-side softmax. The reported worst output error is then measured in probability space, after applying softmax to the dequantised logits, so it stays meaningful and bounded. If the model carries calibration metadata (from `neutroncli calibrate`), the generated header also includes `NEUTRON_MODEL_TEMPERATURE` and `NEUTRON_MODEL_OUTPUT_BIAS[]` so the sketch can compute calibrated probabilities from the logit codes.

The header holds the tables (`NEUTRON_MODEL_L0_WEIGHTS` and friends, in `PROGMEM` on AVR), the `NEUTRON_MODEL_*` sizes and scales, and `neutron_model_layers()`, a template that fills the layer table the kernel takes and does not compile if the array is smaller than `NEUTRON_MODEL_LAYER_COUNT`:

```cpp
#include "neutron_mcu.hpp"
#include "model.h" // written by neutroncli export

neutron::mcu::layer layers[NEUTRON_MODEL_LAYER_COUNT];
neutron_model_layers(layers);
typedef neutron::mcu::kernel<NEUTRON_MODEL_WEIGHT_BITS>::code_type code_type;
code_type in[NEUTRON_MODEL_INPUT_SIZE];
code_type out[NEUTRON_MODEL_OUTPUT_SIZE];
code_type scratch[NEUTRON_MODEL_SCRATCH_SIZE];
neutron::mcu::kernel<NEUTRON_MODEL_WEIGHT_BITS>::forward(layers, NEUTRON_MODEL_LAYER_COUNT, in, out, scratch, NEUTRON_MODEL_WIDEST);
// out[] holds integer codes; a float output is out[i] * NEUTRON_MODEL_OUTPUT_SCALE
```

The kernel allocates nothing, does no floating point, and agrees with `quantised_model<WeightBits>::forward` bit for bit for the same weights (`tests/mcu.hpp` holds them to it, and the golden vectors from the CLI matched 300/300 on a two-moons model). On AVR the tables are read with `pgm_read_*` at near addresses, so a model has to sit in the first 64 KiB of flash, and the layer table costs 15 bytes of RAM per layer (`sizeof(neutron::mcu::layer)` with `avr-g++` for an ATmega2560; 48 bytes on a 64 bit desktop, where the tests use the same header); the 2-16-16-1 two-moons model compiles for an Arduino Mega with the kernel and its golden vectors in 4.7 KB of flash and 188 bytes of RAM. Define `NEUTRON_MCU_READ_BYTE`, `NEUTRON_MCU_READ_WORD` and `NEUTRON_MCU_READ_DWORD` before including the header to read through another bus or address space.

`examples/arduino_mcu_xor` is a complete sketch of the route: `xor.csv` goes through `neutroncli train` and `neutroncli export -bits 8 -vectors`, the generated `xor_model.h` is checked in (52 bytes of tables, 12 bytes of golden vectors, 8 bytes of scratch), and the sketch prints the golden vector matches, the last output in codes and real units, and the forward pass time. Copy `neutron_mcu.hpp` next to it before compiling. `tests/mcu.hpp` includes the same checked-in header and runs all its golden vectors, so `neutroncli test` catches a stale or broken export.

The AVR build runs without a board under QEMU's AVR emulator:

```
mkdir -p /tmp/arduino_mcu_xor
cp examples/arduino_mcu_xor/* neutron_mcu.hpp /tmp/arduino_mcu_xor/
arduino-cli compile --fqbn arduino:avr:uno --build-path /tmp/neutron_xor_build /tmp/arduino_mcu_xor
timeout 5 qemu-system-avr -machine arduino-uno -bios /tmp/neutron_xor_build/arduino_mcu_xor.ino.elf -display none -monitor none -serial stdio
```

That prints `golden vectors matched: 4/4` (the sketch takes 4.8 KB of flash and 200 bytes of RAM on an Uno). QEMU's AVR timers do not track instruction time, so the sketch's timing line reads `0.00 us` there; use a real board for timings.


# Using the CLI
`neutroncli help` lists every command and flag. The short version:

`neutroncli train "data.csv" "model.neu" 4 16 8 1 -epochs 2000 -lr 0.01 -seed 42`

The CSV is comma separated numbers, one sample per line, with an optional header line. The first layer size is how many input columns there are and the last is how many output columns there are. Hidden layers are ReLU, the output layer is linear unless you pass `-output softmax` (classification) or `-output relu`.

- `-dtype fp16|int8|int4|...` stores the weights in that format. Biases stay fp32 unless you also pass `-bias-dtype`, because quantised biases wreck calibrated outputs for barely any size saving. Integer weight dtypes embed an execution plan (tag 13) automatically, calibrated on a small evenly spaced subset of the training CSV; `-no-plan` leaves it out, and `neutroncli quantise "model.neu" "samples.csv" -out "planned.neu"` adds or replaces one later without changing any tensor bytes.
- `-ecc 16` adds Reed-Solomon error correction, even numbers 2 to 254 are good strengths.
- `-name` and `-desc` save a name and description inside the file.
- `-epochs`, `-lr` and `-seed` do what you think. The seed that was used is always printed, so any run can be repeated.
- `-batch 32` averages the gradients over 32 samples per weight update (default 1: one update per sample, the original SGD), and `-threads 8` spreads those batches over 8 worker threads. `-threads` on its own picks a batch of 8 samples per thread, and `-batch` on its own uses one thread per hardware thread. Both numbers are printed at the start of a run, and a run repeats for a given thread count.
- `-val "val.csv"` scores the model after every epoch and prints validation loss and accuracy alongside training loss, tracks the best validation epoch, and reports it in the summary. `-save-best` writes that best epoch to the output file instead of the last one. Training always prints the wall time.
- `-shuffle` reshuffles the sample order every epoch using the same seed, so a run is still reproducible. Batches use the same order without copying the dataset.
- `-load "old.neu"` continues training or fine-tunes an existing model. The layer sizes become optional and must match the loaded network; its name, description, labels and preprocessing note are kept unless overridden. Training metadata describes the new run, and any old calibration is dropped as stale.
- `-labels "cat,dog,bird"` stores class labels (one per output, or two for a single output classifier). `-preprocess "x/255"` stores a note on how inputs are prepared. The training CSV's CRC-32 and byte length fingerprint the dataset automatically.

Afterwards `neutroncli forward "model.neu" 0.1 0.2 0.3 0.4` runs a prediction, `neutroncli verify "model.neu"` checks every checksum and any ECC parity, `neutroncli repair "broken.neu" "fixed.neu"` uses the error correction parity to write a repaired copy, and `neutroncli read "model.neu"` prints the metadata and weights. `neutroncli read --json "model.neu"` prints one JSON object instead: format version, ECC details, architecture with activation names, every metadata field (training, labels, preprocessing, dataset fingerprint, calibration) and the tensor map with dtypes, sizes, scales and checksums.

### Classification, evaluation and calibration

`-output softmax` trains the last layer with cross-entropy and reports the mean cross-entropy over the outputs (the same convention as the MSE loss). The network keeps the logits in `pre_activations`, so softmax probabilities can be inspected without recomputing them. Softmax is only valid on the output layer; hidden softmax layers are refused.

```bash
neutroncli train "digits.csv" "digits.neu" 64 32 10 -output softmax -labels "0,1,2,3,4,5,6,7,8,9" \
    -val "digits_val.csv" -save-best -shuffle -seed 42 -name "digits"
neutroncli eval "digits.neu" "digits_test.csv"
neutroncli eval "digits.neu" "digits_test.csv" -json
```

`neutroncli eval` reports mean loss, accuracy, a confusion matrix and per-class precision, recall, f1 and support, using the stored labels for the class names. A single output is treated as a two class classifier on a 0.5 threshold. `-json` gives the same numbers as one object; `-calibrated` applies calibration parameters stored in the file.

```bash
neutroncli calibrate "digits.neu" "digits_val.csv" -out "digits_calibrated.neu"
neutroncli eval "digits_calibrated.neu" "digits_test.csv" -calibrated
```

`calibrate` fits `p = softmax(logits / temperature + bias)` by cross-entropy (a damped Newton method with a small pull towards temperature 1 and zero bias so separable data cannot run away), prints the temperature, biases and before/after loss and accuracy, and writes the parameters as model metadata. It needs two or more outputs, keeps the original ECC strength unless overridden with `-ecc`, reuses the original weight/bias dtypes when every tensor of each role shares one (unless overridden with `-dtype`/`-bias-dtype`), and its parameters are used by `eval -calibrated` and emitted into exported MCU headers.

For a Python consumer, `neutroncli read --json` dumps metadata, architecture and the tensor map without needing a parser for the compact binary metadata; the weights themselves still live in the `.neu` tensor blocks described in [BINARY.md](BINARY.md).


# Using Neutron as a library
The **entire neutron project can be ran with a single header file**, just put it in your project folder and you're done. Only the CLI needs the extra files (`dataset.hpp` for reading CSVs, `parallel.hpp` for multithreaded training, `export.hpp` for the `export` command, `report.hpp` for evaluation/calibration/JSON reporting and `tests/` for the test suite), and `neutron_mcu.hpp` is the separate no-standard-library kernel for targets like Arduino AVR.
```
#include "neutron.hpp"

int main() {
    neutron::network my_network = neutron::network({2, 3, 2}, 42); // layer sizes and a seed
    my_network.output_network(); // Print the weights and biases
    my_network.save_network("my-network.neu"); // Save the network

    // ...or do a training step: forward, backprop and update in one call
    float loss = my_network.train_step({0.5f, 0.25f}, {1.0f, 0.0f}, 0.01f);

    // Saving with options: quantised weights, checksums on, Reed-Solomon on
    neutron::binary::save_options options;
    options.weights_dtype = neutron::binary::dtype::int8;
    options.ecc_strength = 16;
    options.info.name = "my-network";
    my_network.save_network("my-network.neu", options);

    return 0;
}
```
**Simple as that!**

For custom optimisers, or your own batching, `backpropagate` leaves the gradients in a workspace without touching the network. `parallel.hpp` builds a threaded mini-batch trainer on top of it (`#include "parallel.hpp"`, link with `-pthread`):
```
#include "neutron.hpp"
#include "parallel.hpp"
#include <algorithm>

// inputs and targets are rows of floats, one inner vector per sample
void pretrain(neutron::network &my_network, const std::vector<std::vector<float>> &inputs, const std::vector<std::vector<float>> &targets) {
    neutron::parallel::trainer trainer(my_network, 8); // 0 = one thread per hardware thread
    for (int epoch = 0; epoch < 100; epoch++) {
        for (size_t first = 0; first < inputs.size(); first += 64) {
            const size_t count = std::min<size_t>(64, inputs.size() - first);
            trainer.train_batch(inputs, targets, first, count, 0.01f); // averages the batch, applies once
        }
    }
}

void one_sample(neutron::network &my_network) {
    neutron::network::train_workspace workspace;
    float loss = my_network.backpropagate({0.5f, 0.25f}, {1.0f, 0.0f}, workspace); // gradients in workspace.gradients
    (void)loss;
}
```