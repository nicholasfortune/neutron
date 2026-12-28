#ifndef AVR_INT8_HPP
#define AVR_INT8_HPP

// Tiny int8-activation inference kernel for the Arduino Mega 2560.
//
// Model values are Neutron int8 weights (q, scale Sw, zero_point zp). To make the
// AVR emit its 2-cycle unsigned multiply instead of a signed-multiply library call
// (avr-gcc at -Os calls __mulhi3 for int8*int8), activations and weights are stored
// offset-binary: u = x + 128, v = q + 128, both uint8 (0..255). Then per neuron:
//
//   sum(x*q) - zp*sum(x) = sum(u*v) - (128+zp)*sum(u) - 128*(sum_row(q) + zp*n)
//
// The constant term is folded into an adjusted bias by tools/export_models.py, so
// the kernel computes, with uint32 accumulate and float requantisation:
//
//   z = b[j] + c1 * sum(u*v) - c2 * sum(u)
//   hidden layers:  y = round(clamp(z, 0, 127)) stored back as y + 128
//   last layer:     linear, returned as raw floats

#include <Arduino.h>
#include <avr/pgmspace.h>
#include <stdint.h>

namespace avrnn
{
	// Unsigned 8x8 -> 16 multiply in one AVR MUL. Inline asm because avr-gcc at -Os
	// otherwise turns 8-bit multiplies into a __umulhisi3 library call, and the
	// obvious C cast sign-extends the result (int is 16-bit signed on AVR).
	static inline uint16_t mul8u(uint8_t a, uint8_t b)
	{
		uint16_t r;
		asm volatile("mul %A1, %A2" "\n\t" "movw %A0, r0" "\n\t" "clr __zero_reg__"
			     : "=&r"(r) : "r"(a), "r"(b) : "r0", "r1");
		return r;
	}

	struct layer
	{
		const uint8_t *w;   // PROGMEM offset-binary weights (q + 128), row-major [j*in + k]
		const float *b;     // PROGMEM adjusted bias (divided by Sy for hidden layers)
		float c1;           // Sx * Sw / Sy
		float c2;           // Sx * Sw * (128 + zp) / Sy
		uint16_t in;
		uint16_t out;
	};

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
			uint32_t usum = 0;
			for (uint16_t k = 0; k < L.in; k++)
			{
				usum += cur[k];
			}
			const float base = L.c2 * (float)usum;

			if (l == count - 1)
			{
				for (uint16_t j = 0; j < L.out; j++)
				{
					const uint8_t *wp = L.w + (uint32_t)j * L.in;
					uint32_t acc = 0;
					for (uint16_t k = 0; k < L.in; k++)
					{
						acc += mul8u(cur[k], pgm_read_byte(wp + k));
					}
					out[j] = pgm_read_float(&L.b[j]) + L.c1 * (float)acc - base;
				}
				return count;
			}

			for (uint16_t j = 0; j < L.out; j++)
			{
				const uint8_t *wp = L.w + (uint32_t)j * L.in;
				uint32_t acc = 0;
				for (uint16_t k = 0; k < L.in; k++)
				{
					acc += mul8u(cur[k], pgm_read_byte(wp + k));
				}
				float z = pgm_read_float(&L.b[j]) + L.c1 * (float)acc - base;
				if (z < 0.0f)
					z = 0.0f;
				if (z > 127.0f)
					z = 127.0f;
				nxt[j] = (uint8_t)(z + 0.5f) + 128;
			}
			cur = nxt;
			nxt = (nxt == bufa) ? bufb : bufa;
		}
		return count;
	}
}

#endif
