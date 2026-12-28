/*
	Neutron on a board whose Arduino core ships a C++ standard library: ESP32, RP2040, Teensy,
	Arduino Due and the like (not the 8 bit AVR boards: the Arduino AVR toolchain has no <cstdint>
	or <vector> at all, so neutron.hpp cannot compile there - use neutroncli export and
	neutron_mcu.hpp for those).

	Trains the 2-4-1 XOR network in float, then builds the int8, int16 and fp16 copies of it and
	times the forward passes so you can see why the integer path is the one to deploy.

	To use it: copy neutron.hpp next to this sketch (same folder), open the sketch in the Arduino
	IDE, pick your board and upload. Open the Serial Monitor at 115200 baud.

	NEUTRON_NO_IO is defined first so the library compiles without <iostream>, <fstream> or
	std::random_device, which some Arduino cores do not have. That also removes save_network() and
	read_network(); the byte buffer versions save_bytes() and from_bytes() are there instead, for a
	model stored in flash or sent over Serial.
*/
#define NEUTRON_NO_IO
#include "neutron.hpp"

// 2 -> 4 -> 1, linear output, seeded so the starting weights (and the result) are reproducible
neutron::network make_xor_network()
{
	neutron::network net({2, 4, 1}, 36u);
	net.layers.back().activation = neutron::helper::activation_type::linear;
	return net;
}

void setup()
{
	Serial.begin(115200);
	while (!Serial)
	{
		// wait for the serial port on boards that have native USB
	}

	Serial.println(F("Neutron XOR demo"));

	neutron::network net = make_xor_network();
	const float inputs[4][2] = {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
	const float targets[4] = {0.0f, 1.0f, 1.0f, 0.0f};

	// Train in float. One workspace, reused, so the training loop allocates nothing after the
	// first step; the samples are small fixed arrays converted per call because the training API
	// takes vector rows.
	neutron::network::train_workspace workspace;
	float loss = 0.0f;
	for (uint16_t epoch = 0; epoch < 400; epoch++)
	{
		loss = 0.0f;
		for (uint8_t s = 0; s < 4; s++)
		{
			std::vector<float> input = {inputs[s][0], inputs[s][1]};
			std::vector<float> target = {targets[s]};
			loss += net.train_step(input, target, 0.05f, workspace);
		}
		if ((epoch + 1) % 100 == 0)
		{
			Serial.print(F("  epoch "));
			Serial.print(epoch + 1);
			Serial.print(F("  total loss "));
			Serial.println(loss, 4);
		}
	}
	Serial.println();

	// Build the reduced-precision copies from the trained network: the integer ones calibrate on
	// the four inputs, then everything is integer. int8 is the sweet spot on an AVR; int16 fits
	// more closely at twice the weight memory. fp16 keeps half the bytes of the float network, and
	// where the target has half precision arithmetic it runs in that too (an AVR has none, so
	// there it converts to float, which is the memory-saving case).
	std::vector<std::vector<float>> samples;
	for (uint8_t s = 0; s < 4; s++)
	{
		samples.push_back({inputs[s][0], inputs[s][1]});
	}
	neutron::int8_model quantised;
	neutron::int16_model precise;
	neutron::fp16_model half;
	if (!quantised.build(net, samples) || !precise.build(net, samples) || !half.build(net))
	{
		Serial.println(F("building the models failed"));
		return;
	}

	Serial.print(F("weights + biases: fp16 "));
	Serial.print((unsigned long)half.weight_bytes());
	Serial.print(F(" B (float is "));
	Serial.print((unsigned long)(half.weight_bytes() * 2));
	Serial.print(F(" B), int8 "));
	Serial.print((unsigned long)quantised.weight_bytes());
	Serial.print(F(" B, int16 "));
	Serial.print((unsigned long)precise.weight_bytes());
	Serial.println(F(" B"));
	Serial.print(F("input scale "));
	Serial.print(quantised.input_scale(), 5);
	Serial.print(F(", output scale "));
	Serial.println(quantised.output_scale(), 5);
	Serial.println();

	// The four forward passes over the inputs, then timed. The float pass allocates; the model
	// passes use the buffers below and allocate nothing.
	neutron::network::output float_out;
	std::vector<float> float_in = {0.0f, 0.0f};

	int8_t code_in[2];
	int8_t code_out[1];
	int8_t scratch[8]; // 2 * scratch_size() for a 2-4-1 network (widest layer = 4)

	int16_t wide_in[2];
	int16_t wide_out[1];
	int16_t wide_scratch[8];

	neutron::fp16_model::scalar half_in[2];
	neutron::fp16_model::scalar half_out[1];
	neutron::fp16_model::scalar half_scratch[8];

	Serial.println(F("  input   target   float    int8     int16    fp16"));
	for (uint8_t s = 0; s < 4; s++)
	{
		float_in = {inputs[s][0], inputs[s][1]};
		net.forward_pass(float_in, float_out);
		quantised.quantise_input(float_in.data(), code_in);
		quantised.forward(code_in, code_out, scratch);
		precise.quantise_input(float_in.data(), wide_in);
		precise.forward(wide_in, wide_out, wide_scratch);
		half.encode_input(float_in.data(), half_in);
		half.forward(half_in, half_out, half_scratch);

		Serial.print(F("  "));
		Serial.print((int)inputs[s][0]);
		Serial.print(F(","));
		Serial.print((int)inputs[s][1]);
		Serial.print(F("      "));
		Serial.print((int)targets[s]);
		Serial.print(F("        "));
		Serial.print(float_out.outputs[0], 4);
		Serial.print(F("   "));
		Serial.print(quantised.dequantise_output(code_out[0]), 4);
		Serial.print(F("   "));
		Serial.print(precise.dequantise_output(wide_out[0]), 4);
		Serial.print(F("   "));
		Serial.println(static_cast<float>(half_out[0]), 4);
	}
	Serial.println();

	const uint16_t runs = 200;
	uint32_t float_start = micros();
	for (uint16_t r = 0; r < runs; r++)
	{
		net.forward_pass(float_in, float_out);
	}
	uint32_t float_us = (micros() - float_start) / runs;

	quantised.quantise_input(float_in.data(), code_in);
	uint32_t int8_start = micros();
	for (uint16_t r = 0; r < runs; r++)
	{
		quantised.forward(code_in, code_out, scratch);
	}
	uint32_t int8_us = (micros() - int8_start) / runs;

	precise.quantise_input(float_in.data(), wide_in);
	uint32_t int16_start = micros();
	for (uint16_t r = 0; r < runs; r++)
	{
		precise.forward(wide_in, wide_out, wide_scratch);
	}
	uint32_t int16_us = (micros() - int16_start) / runs;

	half.encode_input(float_in.data(), half_in);
	uint32_t fp16_start = micros();
	for (uint16_t r = 0; r < runs; r++)
	{
		half.forward(half_in, half_out, half_scratch);
	}
	uint32_t fp16_us = (micros() - fp16_start) / runs;

	Serial.print(F("forward pass: float "));
	Serial.print((unsigned long)float_us);
	Serial.print(F(" us, int8 "));
	Serial.print((unsigned long)int8_us);
	Serial.print(F(" us, int16 "));
	Serial.print((unsigned long)int16_us);
	Serial.print(F(" us, fp16 "));
	Serial.print((unsigned long)fp16_us);
	Serial.println(F(" us"));
	Serial.print(F("int8 speedup over float: "));
	Serial.print((unsigned long)(float_us / (int8_us ? int8_us : 1)));
	Serial.println(F("x"));
}

void loop()
{
	// nothing to do, the demo runs once in setup()
}
