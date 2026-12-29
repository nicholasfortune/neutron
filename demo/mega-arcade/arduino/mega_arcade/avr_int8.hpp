#ifndef AVR_INT8_HPP
#define AVR_INT8_HPP

// Tiny int8-activation inference kernel for the Arduino Mega 2560.
//
// Model values are Neutron int8 weights (q, scale Sw, zero_point zp). To make the
// AVR emit its 2-cycle unsigned multiply instead of a signed-multiply library call
// (avr-gcc at -Os calls __mulhi3 for int8*int8), activations and weights are stored
// offset-binary: u = x + 128, v = q + 128, both uint8 (0..255). Then per neuron:
//
//   sum(x*q) - zp*sum(x) = sum(u*v) - (128+zp)*sum(u) - 128*(sum_row(q) - zp*n)
//
// tools/export_models.py folds the row term into an integer adjusted bias and emits
// a fixed-point requantisation for every hidden layer. With t = sum(u*v) - (128+zp)*sum(u):
//
//   hidden layers:  z = requant(t + b_acc[j], pre, mult, post), clamp to [0, 127],
//                   stored back offset-binary as z + 128
//   last layer:     linear, b_float[j] + c1 * t, returned as raw floats
//
// The old kernel did the hidden layer maths in soft-float; on an ATmega2560 each
// float multiply/add/conversion is a library call, so the integer requant path is
// much faster while keeping the same calibrated int8 activations.

#include <Arduino.h>
#include <avr/pgmspace.h>
#include <stdint.h>

namespace avrnn
{
	// Tight uint8 dot product: one MUL per MAC, X = RAM activations, Z = PROGMEM
	// offset-binary weights, 32-bit accumulator. The loop is written in asm so the
	// compiler cannot spill the pointers or accumulator inside the inner loop.
	static inline uint32_t dot8(const uint8_t *cur, const uint8_t *weights, uint8_t count)
	{
		uint32_t acc = 0;
		asm volatile(
			"  clr %A[acc]" "\n\t"
			"  clr %B[acc]" "\n\t"
			"  clr %C[acc]" "\n\t"
			"  clr %D[acc]" "\n\t"
			"  tst %[count]" "\n\t"
			"  breq 2f" "\n\t"
			"1:" "\n\t"
			"  ld r0, X+" "\n\t"
			"  lpm r1, Z+" "\n\t"
			"  mul r0, r1" "\n\t"
			"  add %A[acc], r0" "\n\t"
			"  adc %B[acc], r1" "\n\t"
			"  eor r1, r1" "\n\t"
			"  adc %C[acc], r1" "\n\t"
			"  adc %D[acc], r1" "\n\t"
			"  dec %[count]" "\n\t"
			"  brne 1b" "\n\t"
			"2:" "\n\t"
			: [acc] "=&r"(acc), [count] "+r"(count)
			: [cur] "x"(cur), [weights] "z"(weights)
			: "r0", "r1");
		return acc;
	}

	struct layer
	{
		const uint8_t *w;   // PROGMEM offset-binary weights (q + 128), row-major [j*in + k]
		const void *b;      // PROGMEM int32_t b_acc for hidden layers, float b_float for the last
		float c1;           // last layer only: Sx * Sw
		int32_t offset;     // 128 + zp
		uint16_t mult;      // hidden layers: fixed-point requantisation multiplier
		uint8_t pre;        // hidden layers: accumulator right shift before the multiply
		uint8_t post;       // hidden layers: product right shift after the multiply
		uint16_t in;
		uint16_t out;
	};

	// Same rounding fixed-point requantisation as neutron::quantised_model: round
	// positives and negatives to nearest with a half-shift, then multiply and shift.
	static inline int32_t requantise(int32_t value, uint16_t mult, uint8_t pre, uint8_t post)
	{
		if (pre > 0)
		{
			value = (value + (int32_t)(1UL << (pre - 1))) >> pre;
		}
		value = (int32_t)(value * (int32_t)mult);
		if (post > 0)
		{
			value = (value + (int32_t)(1UL << (post - 1))) >> post;
		}
		return value;
	}

	inline uint8_t forward(const layer *layers, uint8_t count, const int8_t *input,
			       float *out, uint8_t *bufa, uint8_t *bufb)
	{
		const uint16_t in0 = layers[0].in;
		for (uint16_t i = 0; i < in0; i++)
		{
			bufa[i] = (uint8_t)(input[i] + 128);
		}
		const uint8_t *cur = bufa;
		uint8_t *nxt = bufb;

		for (uint8_t l = 0; l < count; l++)
		{
			const layer &L = layers[l];
			uint16_t usum = 0;
			for (uint16_t k = 0; k < L.in; k++)
			{
				usum += cur[k];
			}
			const int32_t base = L.offset * (int32_t)usum;
			const bool last = (l == count - 1);

			for (uint16_t j = 0; j < L.out; j++)
			{
				const uint8_t *wp = L.w + (uint32_t)j * L.in;
				const uint32_t acc = dot8(cur, wp, (uint8_t)L.in);
				const int32_t t = (int32_t)acc - base;
				if (last)
				{
					const float *bf = (const float *)L.b;
					out[j] = pgm_read_float(&bf[j]) + L.c1 * (float)t;
				}
				else
				{
					const int32_t *bi = (const int32_t *)L.b;
					const int32_t b_acc = (int32_t)pgm_read_dword(&bi[j]);
					int32_t z = requantise(t + b_acc, L.mult, L.pre, L.post);
					if (z < 0)
						z = 0;
					if (z > 127)
						z = 127;
					nxt[j] = (uint8_t)(z + 128);
				}
			}
			if (last)
			{
				return count;
			}
			cur = nxt;
			nxt = (nxt == bufa) ? bufb : bufa;
		}
		return count;
	}
}

#endif
