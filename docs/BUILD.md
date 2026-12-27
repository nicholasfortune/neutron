# Neutron Building Guide
You can build this project however you want, but I recommend g++ from GCC.


### Building the CLI For Windows
To get a CLI, open the root directory in terminal, and then choose from the following commands:

**For a stable CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli.exe`


**For an optimized CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli.exe -O3 -march=native -mtune=native -flto -DNDEBUG`


### Building the CLI For Linux
To get a CLI, open the root directory in terminal, and then choose from the following commands:


**For a stable CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli`


**For an optimized CLI build:**

`g++ neutroncli.cpp -o bin/neutroncli -O3 -march=native -mtune=native -flto -DNDEBUG`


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

For a microcontroller: the library by itself compiles with `-Os -fno-exceptions -fno-rtti`, and with a workspace the training and inference loops do no allocation after the first call. What still allocates is the network's own vectors (the weights and biases) and the first call of a loop. The error messages still pull in `<iostream>`, which is the next thing to guard off if you are counting every byte.


# Using the CLI
`neutroncli help` lists every command and flag. The short version:

`neutroncli train "data.csv" "model.neu" 4 16 8 1 -epochs 2000 -lr 0.01 -seed 42`

The CSV is comma separated numbers, one sample per line, with an optional header line. The first layer size is how many input columns there are and the last is how many output columns there are. Hidden layers are ReLU, the output layer is linear unless you pass `-output relu`.

- `-dtype fp16|int8|int4|...` stores the weights in that format. Biases stay fp32 unless you also pass `-bias-dtype`, because quantised biases wreck calibrated outputs for barely any size saving.
- `-ecc 16` adds Reed-Solomon error correction, even numbers 2 to 254 are good strengths.
- `-name` and `-desc` save a name and description inside the file.
- `-epochs`, `-lr` and `-seed` do what you think. The seed that was used is always printed, so any run can be repeated.

Afterwards `neutroncli forward "model.neu" 0.1 0.2 0.3 0.4` runs a prediction, `neutroncli verify "model.neu"` checks every checksum, `neutroncli repair "broken.neu" "fixed.neu"` uses the error correction parity to write a repaired copy, and `neutroncli read "model.neu"` prints the metadata and weights.


# Using Neutron as a library
The **entire neutron project can be ran with a single header file**, just put it in your project folder and you're done. Only the CLI needs the extra files (`dataset.hpp` for reading CSVs and `tests/` for the test suite).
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