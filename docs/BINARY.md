# Neutron `.neu` File Format (version 3)

A `.neu` file is a small, self describing container for neural network weights. Everything is
**little-endian**, every field is naturally aligned, and every byte of the file is covered by a
CRC-32 checksum. Error correction (Reed-Solomon) is optional and lives in a trailing section that
readers can ignore.

```
offset 0      header            64 bytes
offset 64     tensor map        map_count x 48 bytes
              metadata          meta_size bytes of tag/length records, directly after the map
              tensor data       one block per map entry, each padded to its alignment
              ecc parity        optional, trailer, covers everything before it
```

## Header (64 bytes)

| Offset | Size | Field | Type | Notes |
|---|---|---|---|---|
| 0 | 4 | `magic` | `char[4]` | `"NEU3"` |
| 4 | 4 | `version` | `uint32_t` | Fixed point in hundredths: `300` = v3.00 |
| 8 | 2 | `header_size` | `uint16_t` | 64 for v3; readers must reject anything smaller |
| 10 | 2 | `flags` | `uint16_t` | bit 0 = little-endian; all other bits must be 0 |
| 12 | 1 | `checksum_algo` | `uint8_t` | 0 = none, 1 = CRC-32 (ISO-HDLC) |
| 13 | 1 | `ecc_scheme` | `uint8_t` | 0 = none, 1 = Reed-Solomon over GF(256) |
| 14 | 1 | `ecc_strength` | `uint8_t` | parity bytes per codeword, 0 when no ECC, else even 2..254 |
| 15 | 1 | `reserved` | `uint8_t` | must be 0 |
| 16 | 8 | `file_size` | `uint64_t` | total size of the file, validated on read |
| 24 | 8 | `map_offset` | `uint64_t` | start of the tensor map |
| 32 | 4 | `map_count` | `uint32_t` | number of tensor entries |
| 36 | 4 | `map_crc32` | `uint32_t` | CRC-32 of the map **and** the metadata that follows it |
| 40 | 8 | `meta_offset` | `uint64_t` | 0 when there is no metadata, otherwise `map_offset + map_count * 48` |
| 48 | 4 | `meta_size` | `uint32_t` | byte length of the metadata records |
| 52 | 4 | `header_crc32` | `uint32_t` | CRC-32 of the header with this field treated as zero |
| 56 | 8 | `ecc_offset` | `uint64_t` | start of the parity section, 0 when there is no ECC |

## Tensor map entry (48 bytes)

| Offset | Size | Field | Type | Notes |
|---|---|---|---|---|
| 0 | 2 | `layer` | `uint16_t` | layer index |
| 2 | 1 | `role` | `uint8_t` | 0 = weights, 1 = biases |
| 3 | 1 | `dtype` | `uint8_t` | see the data types table |
| 4 | 8 | `elements` | `uint64_t` | number of values, not bytes |
| 12 | 8 | `offset` | `uint64_t` | absolute offset of the data block |
| 20 | 8 | `size` | `uint64_t` | stored bytes, including alignment padding |
| 28 | 4 | `data_crc32` | `uint32_t` | CRC-32 of the `size` stored bytes |
| 32 | 4 | `scale` | `float` | dequantisation multiplier, 1.0 for float dtypes |
| 36 | 4 | `zero_point` | `int32_t` | dequantisation offset in stored units |
| 40 | 4 | `quant_group` | `uint32_t` | 0 = one scale for the whole tensor (only 0 is valid in v3) |
| 44 | 4 | `reserved` | `uint32_t` | must be 0 |

Alignment is a writer choice, not a stored field: blocks start and end on a multiple of the
writer's alignment (4 bytes by default) and the padding bytes are zero, which keeps files
deterministic. `size` is at least the packed size of `elements` values of `dtype`.


## Data types

| **Code** | **Type** | **Bytes per value** | **Notes** |
|---|---|---|---|
| 0 | `fp32` | 4 | IEEE 754 binary32 |
| 1 | `fp16` | 2 | IEEE 754 binary16, round to nearest even |
| 2 | `bf16` | 2 | top 16 bits of a float32, round to nearest even |
| 3 | `int8` | 1 | two's complement, affine quantised |
| 4 | `uint8` | 1 | affine quantised |
| 5 | `int4` | 1/2 | two's complement nibbles, **low nibble = even element** |
| 6 | `uint4` | 1/2 | low nibble = even element |
| 7 | `int16` | 2 | two's complement, affine quantised |

Codes 8 and up are reserved (fp8 E4M3 / E5M2 are the candidates) and must be rejected by v3 readers.
These codes are part of the format and must never be renumbered.

**Quantisation.** Integer types store `q`, and the value is

```
value = scale * (q - zero_point)
```

The writer picks an affine mapping over the tensor's value range, so `zero_point` may sit outside
the code range when all values are away from zero (a tensor of weights in [1, 2] keeps all 256
int8 codes). `scale` is per tensor; `quant_group` is reserved for per-channel scales later.
Float types ignore `scale` and `zero_point`.

## Metadata records

Directly after the map, a sequence of records each of the shape
`tag uint16, flags uint16 (0), length uint32, payload`, padded to a 4 byte boundary. Unknown tags
are skipped, duplicate tags and truncated records are invalid.

| **Tag** | **Payload** | **Meaning** |
|---|---|---|
| 1 | `uint32` | input size |
| 2 | `uint32` count, then `{uint32 input, uint32 output, uint32 activation}` per layer | network architecture |
| 3 | UTF-8 | name |
| 4 | UTF-8 | description |
| 5 | UTF-8 | license |
| 6 | UTF-8 | producer (tool and version) |
| 7 | `uint64` | creation time, unix seconds (0 = not written) |
| 8 | `uint32 seed, uint32 epochs, float learning_rate, float final_loss, uint32 samples` | training summary |
| 9 | `uint32 count`, then `{uint32 length, UTF-8 bytes}` per label | class labels, one per output (two for a single output classifier) |
| 10 | `float temperature, uint32 count, float bias[count]` | calibration: `p = softmax(logits / temperature + bias)`; `bias` may be empty (temperature only) and `bias[0]` is the softmax gauge zero |
| 11 | UTF-8 | preprocessing notes, how inputs are prepared for the model |
| 12 | `uint32 crc32, uint64 bytes` | fingerprint of the training CSV file's bytes |
| 13 | execution plan, see below | optional fixed-point runtime metadata for stored integer weights |

Tags 1 and 2 are required for a network file; 3 to 12 are optional descriptive metadata (tier one)
and never change how the weights are interpreted. Tag 13 is an optional execution plan: it does
not change how weights are stored or decoded by float readers, but it lets `native_model` run the
stored integer tensor bytes directly at fixed point. Unknown tags are skipped, so readers written
before tags 9 to 13 existed still read files that carry them. Labels use explicit lengths rather
than newline separators so any UTF-8 text round-trips. The calibration payload is accepted when
the temperature is finite and positive, the bias count matches the payload length, and every bias
is finite; invalid records are ignored on read and never written.

Activation codes in tag 2 are part of the model format: 0 = ReLU, 1 = linear, 2 = softmax.
Softmax is only valid on the output layer (readers refuse a hidden softmax) and is paired with
cross-entropy training. A pre-1.0 reader that does not know code 2 treats it as an unknown
activation and falls back to ReLU; the output layer's pre-activations remain available as logits
in the tensor map, which is how integer exports of softmax models work. The file version stays
`300`: the records are optional extensions of v3, not a new layout.

## Execution plan (tag 13, optional)

Tag 13 describes how to run the stored integer weight tensors directly, without decoding them to
float and re-quantising. It is written for `int4`, `uint4`, `int8`, `uint8` or `int16` weights; a
file without it remains valid and readers fall back to the float path. The tensor bytes and their
scales/zero points are not changed when a plan is added.

All fields are little-endian:

| Offset | Size | Field | Type | Notes |
|---|---|---|---|---|
| 0 | 4 | `version` | `uint32_t` | 1 |
| 4 | 4 | `input_size` | `uint32_t` | matches tag 1 |
| 8 | 4 | `input_scale` | `float` | finite, positive; one input code step |
| 12 | 4 | `layer_count` | `uint32_t` | matches tag 2 |
| 16 | 4 | `reserved` | `uint32_t` | must be 0 |

Each layer follows, in order, with a 36 byte fixed part and then its per-neuron arrays:

| Offset | Size | Field | Type | Notes |
|---|---|---|---|---|
| 0 | 4 | `input_size` | `uint32_t` | must chain from the previous layer |
| 4 | 4 | `output_size` | `uint32_t` | |
| 8 | 1 | `weight_dtype` | `uint8_t` | dtype code of the weight tensor (int4/uint4/int8/uint8/int16) |
| 9 | 1 | `activation` | `uint8_t` | activation code from tag 2 (softmax is exported as linear logits at runtime) |
| 10 | 2 | `reserved` | `uint8_t[2]` | must be 0 |
| 12 | 4 | `input_scale` | `float` | finite, positive |
| 16 | 4 | `output_scale` | `float` | finite, positive |
| 20 | 4 | `weight_scale` | `float` | must equal the weight tensor entry's `scale` |
| 24 | 4 | `weight_zero_point` | `int32_t` | must equal the weight tensor entry's `zero_point` |
| 28 | 4 | `weight_crc32` | `uint32_t` | CRC-32 of the packed weight bytes (without alignment padding) |
| 32 | 4 | `bias_crc32` | `uint32_t` | CRC-32 of the packed bias bytes (without alignment padding) |

The layer's arrays are stored back to back, one value per output neuron:

* `biases`: `int32_t` for 4/8 bit weights, `int64_t` for 16 bit weights, in accumulator units
  (`bias / (weight_scale * input_scale)`).
* `multipliers`: `uint16_t` for 4/8 bit weights, `int64_t` for 16 bit weights.
* `pre_shifts`: `uint8_t`, 0..30 for 4/8 bit, 0..60 for 16 bit.
* `post_shifts`: `uint8_t`, same bounds.

The integer forward pass uses the stored affine weight values
`weight_scale * (code - weight_zero_point)` with symmetric activation codes (`-127..127` for 4/8
bit weights, `-32767..32767` for 16 bit weights), adds the integer bias, and requantises as
`((accumulator >> pre_shift) * multiplier) >> post_shift` with rounding shifts. Because the plan
carries a CRC for both tensors on every layer, `native_model` refuses a plan that does not match
the stored bytes; `neutroncli quantise` and integer training write or replace the tag without
changing those bytes. Like the other metadata, tag 13 is covered by `map_crc32` (and by ECC when
enabled).

## Checksums

CRC-32 (ISO-HDLC, the zlib/xz polynomial), computed over:

| Field | Covers |
|---|---|
| `header_crc32` | header bytes 0..`header_size`, with the field itself read as zero |
| `map_crc32` | the tensor map **plus** the metadata blob, from `map_offset` to `meta_offset + meta_size` |
| `data_crc32` | the tensor block, `size` bytes including alignment padding |

Together these cover every byte except the optional parity section; `verify` checks that section's
ECC syndromes separately. When `checksum_algo = 0` all three fields are zero and no checking is
done; the structure is still validated.

## Error correction (optional)

When `ecc_scheme = 1`, the region `[0, ecc_offset)` (header, map, metadata and data) is protected
by systematic Reed-Solomon codes over GF(256), field polynomial `0x11D`, generator roots
`2^0 .. 2^(P-1)` where `P = ecc_strength`.

* Codewords are 255 bytes: `K = 255 - P` data bytes plus `P` parity bytes, correcting `P / 2` byte
errors per codeword.
* Data is **interleaved**: byte `i` of the protected region belongs to codeword `i % C`, where
`C = ceil(ecc_offset / K)`. A contiguous burst of up to `C` bytes touches each codeword at most
once, which is what makes page failures in flash survivable.
* Parity is stored at `ecc_offset` as `C * P` bytes: codeword `c`'s parity is at
`ecc_offset + c * P`, in the order the encoder produces it.
* Decoding is bounded distance: more than `P / 2` errors in one codeword may be miscorrected into
a different valid codeword. Always check the CRCs after a repair. `repair` writes corrected data
and parity bytes back; `verify` checks every codeword's syndromes, so parity-only corruption is
reported even though the CRCs do not cover the parity section.

The parity section is the tail of the file, so a reader that does not implement ECC can simply stop
at `ecc_offset` (or `file_size` when `ecc_scheme = 0`) and ignore it.

## Version history

| Version | Notes |
|---|---|
| v1 | no magic, `uint32` block sizes, config = input size |
| v2 | config gained one activation code per layer |
| v3 | this document: magic, header checksum, typed tensor map, 64-bit offsets, metadata records, optional Reed-Solomon; v3.00 metadata later extended with tags 9-13 (labels, calibration, preprocessing, dataset, execution plan) and activation code 2 (softmax output) without changing the version |

v3 is the only version Neutron reads or writes. Files without the `NEU3` magic are not neutron
files and are rejected.
