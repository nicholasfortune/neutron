// Mega Arcade firmware for the Arduino Mega 2560
// -----------------------------------------------
// Hosts both Neutron-trained int8 models as the inference agent for the web pages:
//   * race pilot   10-32-16-2  int8 weights (10 sensors -> steer, throttle)
//   * digit reader 196-64-10   int8 weights (14x14 pixels -> 10 logits)
// plus an on-board float training benchmark ('B').
//
// Serial protocol (115200 baud, binary, little-endian):
//   'P'                     -> ASCII "PONG mega-arcade 1.0\n"
//   'I'                     -> ASCII info lines, then "OK\n"
//   'S' + 10 int8 inputs    -> 's' + int16 steer*10000 + int16 throttle*10000 + uint16 us
//   'D' + 196 int8 pixels   -> 'd' + 10 * int16 logit*1000 + uint16 us
//   'B'                     -> ASCII benchmark lines, then "OK\n"
//
// int8 activations with per-layer calibrated scales; hidden layers requantise in
// fixed point instead of soft-float; see avr_int8.hpp.

#include <stdlib.h>
#include <string.h>
#include "avr_int8.hpp"
#include "models_generated.h"

static const uint16_t DIG_IN = 196;
static const uint16_t RACE_IN = RACE_SIZES[0];
static const uint16_t MAX_WIDTH = 196;

static avrnn::layer dig_layers[2];
static avrnn::layer race_layers[3];

// shared scratch: input buffer + ping-pong activation buffers (offset-binary uint8)
static int8_t inbuf[196];
static uint8_t bufa[196];
static uint8_t bufb[196];
static float outbuf[10];

static void build_layers()
{
	dig_layers[0] = {DIG_W0, DIG_B0, DIG_C1[0], DIG_OFFSET[0], DIG_MULT[0], DIG_PRE[0], DIG_POST[0], DIG_SIZES[0], DIG_SIZES[1]};
	dig_layers[1] = {DIG_W1, DIG_B1, DIG_C1[1], DIG_OFFSET[1], DIG_MULT[1], DIG_PRE[1], DIG_POST[1], DIG_SIZES[1], DIG_SIZES[2]};

	race_layers[0] = {RACE_W0, RACE_B0, RACE_C1[0], RACE_OFFSET[0], RACE_MULT[0], RACE_PRE[0], RACE_POST[0], RACE_SIZES[0], RACE_SIZES[1]};
	race_layers[1] = {RACE_W1, RACE_B1, RACE_C1[1], RACE_OFFSET[1], RACE_MULT[1], RACE_PRE[1], RACE_POST[1], RACE_SIZES[1], RACE_SIZES[2]};
	race_layers[2] = {RACE_W2, RACE_B2, RACE_C1[2], RACE_OFFSET[2], RACE_MULT[2], RACE_PRE[2], RACE_POST[2], RACE_SIZES[2], RACE_SIZES[3]};
}

static int free_ram()
{
	extern int __heap_start, *__brkval;
	int v;
	return (int)&v - (__brkval == 0 ? (int)&__heap_start : (int)__brkval);
}

static bool read_exact(uint8_t *dst, uint16_t count)
{
	uint16_t got = 0;
	const unsigned long start = millis();
	while (got < count)
	{
		if (Serial.available())
		{
			dst[got++] = (uint8_t)Serial.read();
		}
		else if (millis() - start > 2000)
		{
			return false;
		}
	}
	return true;
}

static void put_i16(int16_t v)
{
	uint16_t u = (uint16_t)v;
	Serial.write((uint8_t)(u & 0xFF));
	Serial.write((uint8_t)(u >> 8));
}

static void put_u16(uint16_t v)
{
	Serial.write((uint8_t)(v & 0xFF));
	Serial.write((uint8_t)(v >> 8));
}

static float clampf(float v, float lo, float hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

static int16_t scale_i16(float v, float scale, float limit)
{
	v = clampf(v, -limit, limit);
	return (int16_t)(v * scale + (v >= 0 ? 0.5f : -0.5f));
}

// ---------------------------------------------------------------------------
// On-Mega training benchmark: tiny 8x8 -> 8 -> 10 float MLP (602 params),
// plain SGD on MSE with one-hot targets, over the 12 embedded 8x8 digits.
// ---------------------------------------------------------------------------
static float tb_relu(float v)
{
	return v > 0.0f ? v : 0.0f;
}

static void run_training_bench()
{
	const int N_IN = 64, N_H = 8, N_OUT = 10;
	const int W1N = N_IN * N_H, W2N = N_H * N_OUT;
	const int epochs = 2;
	const float lr = 0.05f;
	const int params = W1N + N_H + W2N + N_OUT;
	// weights + gradients, allocated only for the benchmark
	float *mem = (float *)malloc(sizeof(float) * 2 * params);
	if (!mem)
	{
		Serial.println(F("BENCH malloc failed"));
		Serial.println(F("OK"));
		return;
	}
	float *w1 = mem;
	float *b1 = w1 + W1N;
	float *w2 = b1 + N_H;
	float *b2 = w2 + W2N;
	float *g1 = b2 + N_OUT;
	float *gb1 = g1 + W1N;
	float *g2 = gb1 + N_H;
	float *gb2 = g2 + W2N;

	// deterministic small init
	uint16_t lcg = 12345;
	for (int i = 0; i < params; i++)
	{
		lcg = (uint16_t)(lcg * 25173u + 13849u);
		((float *)mem)[i] = 0.0f;
	}
	for (int i = 0; i < W1N + W2N; i++)
	{
		float *dst = i < W1N ? (w1 + i) : (w2 + i - W1N);
		lcg = (uint16_t)(lcg * 25173u + 13849u);
		*dst = ((float)(int16_t)lcg) / 32768.0f * 0.3f;
	}

	float x[N_IN], z1[N_H], h[N_H], o[N_OUT], d2[N_OUT], d1[N_H];

#define TB_FORWARD(sample)                                                                          \
	do                                                                                          \
	{                                                                                           \
		const uint8_t *px = TB_INPUTS + (sample) * N_IN;                                     \
		for (int i = 0; i < N_IN; i++)                                                        \
			x[i] = (float)pgm_read_byte(px + i) * (1.0f / 127.0f);                       \
		for (int j = 0; j < N_H; j++)                                                         \
		{                                                                                   \
			float s = b1[j];                                                              \
			for (int i = 0; i < N_IN; i++)                                                \
				s += x[i] * w1[j * N_IN + i];                                         \
			z1[j] = s;                                                                    \
			h[j] = tb_relu(s);                                                            \
		}                                                                                   \
		for (int k = 0; k < N_OUT; k++)                                                       \
		{                                                                                   \
			float s = b2[k];                                                              \
			for (int j = 0; j < N_H; j++)                                                 \
				s += h[j] * w2[k * N_H + j];                                          \
			o[k] = s;                                                                     \
		}                                                                                   \
	} while (0)

	auto accuracy = [&]() {
		int ok = 0;
		for (uint8_t s = 0; s < TB_COUNT; s++)
		{
			TB_FORWARD(s);
			uint8_t best = 0;
			for (uint8_t k = 1; k < N_OUT; k++)
				if (o[k] > o[best])
					best = k;
			if (best == pgm_read_byte(&TB_LABELS[s]))
				ok++;
		}
		return ok;
	};

	const int acc_before = accuracy();
	const unsigned long t0 = micros();
	int steps = 0;
	for (int ep = 0; ep < epochs; ep++)
	{
		for (uint8_t s = 0; s < TB_COUNT; s++)
		{
			TB_FORWARD(s);
			const uint8_t label = pgm_read_byte(&TB_LABELS[s]);
			for (int k = 0; k < N_OUT; k++)
				d2[k] = o[k] - (k == label ? 1.0f : 0.0f);
			for (int j = 0; j < N_H; j++)
			{
				if (z1[j] <= 0.0f)
				{
					d1[j] = 0.0f;
					continue;
				}
				float s = 0;
				for (int k = 0; k < N_OUT; k++)
					s += w2[k * N_H + j] * d2[k];
				d1[j] = s;
			}
			for (int k = 0; k < N_OUT; k++)
			{
				for (int j = 0; j < N_H; j++)
					w2[k * N_H + j] -= lr * h[j] * d2[k];
				b2[k] -= lr * d2[k];
			}
			for (int j = 0; j < N_H; j++)
			{
				for (int i = 0; i < N_IN; i++)
					w1[j * N_IN + i] -= lr * x[i] * d1[j];
				b1[j] -= lr * d1[j];
			}
			steps++;
		}
	}
	const unsigned long elapsed = micros() - t0;
	const int acc_after = accuracy();
	free(mem);

	Serial.print(F("BENCH tiny 8x8-8-10 floats, "));
	Serial.print(params);
	Serial.println(F(" params, SGD MSE lr=0.05"));
	Serial.print(F("samples="));
	Serial.print(TB_COUNT);
	Serial.print(F(" epochs="));
	Serial.print(epochs);
	Serial.print(F(" steps="));
	Serial.println(steps);
	Serial.print(F("step_us="));
	Serial.println(elapsed / (unsigned long)steps);
	Serial.print(F("total_ms="));
	Serial.println(elapsed / 1000UL);
	Serial.print(F("acc_before="));
	Serial.print(acc_before);
	Serial.print(F("/"));
	Serial.print(TB_COUNT);
	Serial.print(F(" acc_after="));
	Serial.print(acc_after);
	Serial.print(F("/"));
	Serial.println(TB_COUNT);
	Serial.print(F("free_ram="));
	Serial.println(free_ram());
	Serial.println(F("OK"));
}

static void print_info()
{
	Serial.println(F("INFO mega-arcade 1.0"));
	Serial.print(F("race_model="));
	Serial.print(RACE_SIZES[0]);
	Serial.print('-');
	Serial.print(RACE_SIZES[1]);
	Serial.print('-');
	Serial.print(RACE_SIZES[2]);
	Serial.print('-');
	Serial.println(RACE_SIZES[3]);
	Serial.print(F("digit_model="));
	Serial.print(DIG_SIZES[0]);
	Serial.print('-');
	Serial.print(DIG_SIZES[1]);
	Serial.print('-');
	Serial.println(DIG_SIZES[2]);
	Serial.println(F("kernel=int8-dot8+fixed-point-requant"));
	Serial.print(F("free_ram="));
	Serial.println(free_ram());
	Serial.println(F("OK"));
}

void setup()
{
	Serial.begin(115200);
	build_layers();
}

void loop()
{
	if (!Serial.available())
		return;
	const uint8_t cmd = (uint8_t)Serial.read();

	if (cmd == 'P')
	{
		Serial.print(F("PONG mega-arcade 1.0\n"));
	}
	else if (cmd == 'I')
	{
		print_info();
	}
	else if (cmd == 'B')
	{
		run_training_bench();
	}
	else if (cmd == 'S')
	{
		if (!read_exact((uint8_t *)inbuf, RACE_IN))
			return;
		const unsigned long t0 = micros();
		avrnn::forward(race_layers, 3, inbuf, outbuf, bufa, bufb);
		const unsigned long us = micros() - t0;
		Serial.write('s');
		put_i16(scale_i16(outbuf[0], 10000.0f, 4.0f));
		put_i16(scale_i16(outbuf[1], 10000.0f, 4.0f));
		put_u16((uint16_t)(us > 65535UL ? 65535UL : us));
	}
	else if (cmd == 'D')
	{
		if (!read_exact((uint8_t *)inbuf, DIG_IN))
			return;
		const unsigned long t0 = micros();
		avrnn::forward(dig_layers, 2, inbuf, outbuf, bufa, bufb);
		const unsigned long us = micros() - t0;
		Serial.write('d');
		for (uint8_t k = 0; k < 10; k++)
			put_i16(scale_i16(outbuf[k], 1000.0f, 32.0f));
		put_u16((uint16_t)(us > 65535UL ? 65535UL : us));
	}
}
