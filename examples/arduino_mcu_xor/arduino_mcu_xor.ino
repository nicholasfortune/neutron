/*
	Neutron on a bare microcontroller: the smallest way to run an integer model, with nothing but
	the C headers. The model is xor_model.h, next to this sketch, written by neutroncli export from
	the XOR network (2-4-1, int8). It holds the weights, biases and requantisation tables in flash
	plus four golden vectors: the quantised XOR inputs and the output codes the desktop model
	produced for them.

	To use it: copy neutron_mcu.hpp next to this sketch, open it in the Arduino IDE (or compile it
	with arduino-cli) for an 8 bit AVR board such as the Uno or Mega, upload, and open the Serial
	Monitor at 115200 baud. It needs no C++ standard library, so unlike examples/arduino_xor it
	compiles for AVR.

	It prints how many golden vectors the kernel matches, the last vector's output in codes and in
	real units, and an approximate forward pass time.

	To regenerate xor_model.h from the repository root:
		g++ neutroncli.cpp -o bin/neutroncli -pthread
		bin/neutroncli train examples/arduino_mcu_xor/xor.csv /tmp/xor.neu 2 4 1 -epochs 1000 -lr 0.05 -seed 36 -name "xor demo" -desc "trained by neutroncli"
		bin/neutroncli export /tmp/xor.neu examples/arduino_mcu_xor/xor_model.h -calibrate examples/arduino_mcu_xor/xor.csv -vectors examples/arduino_mcu_xor/xor.csv -bits 8
	(tests/mcu.hpp runs the same golden vectors on the host, so a stale or broken header fails the
	test suite.)
*/
#include "neutron_mcu.hpp"
#include "xor_model.h"

typedef neutron::mcu::kernel<NEUTRON_MODEL_WEIGHT_BITS> model_kernel;
typedef model_kernel::code_type code_type;

void setup()
{
	Serial.begin(115200);

	neutron::mcu::layer layers[NEUTRON_MODEL_LAYER_COUNT];
	neutron_model_layers(layers);

	code_type input[NEUTRON_MODEL_INPUT_SIZE];
	code_type output[NEUTRON_MODEL_OUTPUT_SIZE];
	code_type expected[NEUTRON_MODEL_OUTPUT_SIZE];
	code_type scratch[NEUTRON_MODEL_SCRATCH_SIZE];

	// Every golden vector is a quantised input and the output code the desktop model produced
	uint16_t matches = 0;
	for (uint16_t v = 0; v < NEUTRON_MODEL_VECTOR_COUNT; v++)
	{
		model_kernel::load_codes(NEUTRON_MODEL_VECTOR_INPUTS, static_cast<uint32_t>(v) * NEUTRON_MODEL_INPUT_SIZE, input, NEUTRON_MODEL_INPUT_SIZE);
		model_kernel::load_codes(NEUTRON_MODEL_VECTOR_OUTPUTS, static_cast<uint32_t>(v) * NEUTRON_MODEL_OUTPUT_SIZE, expected, NEUTRON_MODEL_OUTPUT_SIZE);
		if (model_kernel::forward(layers, NEUTRON_MODEL_LAYER_COUNT, input, output, scratch, NEUTRON_MODEL_WIDEST) && output[0] == expected[0])
		{
			matches++;
		}
	}
	Serial.print(F("golden vectors matched: "));
	Serial.print(matches);
	Serial.print('/');
	Serial.println(NEUTRON_MODEL_VECTOR_COUNT);

	// The last forward pass left the last golden vector's output in output[0]
	Serial.print(F("last output code: "));
	Serial.print(static_cast<int>(output[0]));
	Serial.print(F(" (float "));
	Serial.print(output[0] * NEUTRON_MODEL_OUTPUT_SCALE, 4);
	Serial.println(')');

	// Time a batch so the measurement is above micros()'s resolution on AVR; an emulator's
	// timers may not advance, in which case this prints 0.00
	const uint16_t runs = 1000;
	volatile int sink = 0;
	const unsigned long start = micros();
	for (uint16_t i = 0; i < runs; i++)
	{
		model_kernel::forward(layers, NEUTRON_MODEL_LAYER_COUNT, input, output, scratch, NEUTRON_MODEL_WIDEST);
		sink += output[0];
	}
	const unsigned long elapsed = micros() - start;
	Serial.print(F("forward pass: "));
	Serial.print(static_cast<float>(elapsed) / static_cast<float>(runs), 2);
	Serial.println(F(" us per inference (approximate)"));
}

void loop()
{
}
