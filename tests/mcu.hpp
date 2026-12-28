#ifndef MCU_TESTS_HPP
#define MCU_TESTS_HPP

#include <cstdint>
#include <string>
#include <vector>
#include "harness.hpp"
#include "../neutron.hpp"
#include "../neutron_mcu.hpp"
#include "../examples/arduino_mcu_xor/xor_model.h"

namespace mcu
{
	using testman::context;

	// 2 -> 3 -> 2 with known weights; the output layer is linear so both signs show up
	inline neutron::network small_network()
	{
		neutron::network net({2, 3, 2}, 3u);
		net.layers[0].weights = {0.5f, -0.25f, 1.0f, -1.0f, 0.75f, 0.125f};
		net.layers[0].biases = {0.1f, -0.2f, 0.05f};
		net.layers[1].weights = {0.5f, -0.5f, 0.25f, 1.0f, -0.75f, 0.125f};
		net.layers[1].biases = {0.25f, -0.5f};
		net.layers[1].activation = neutron::helper::activation_type::linear;
		return net;
	}

	inline std::vector<std::vector<float>> small_samples()
	{
		return {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.5f, 0.25f}, {-0.5f, 0.75f}};
	}

	// Fills the kernel's layer table from a built quantised model, the way the exported
	// neutron_model_layers() helper does with flash tables, then holds the kernel to the
	// desktop model's output codes
	template <int WeightBits>
	inline void check_parity(context &test, const neutron::network &net, const std::vector<std::vector<float>> &samples, const std::string &label)
	{
		typedef neutron::quantised_model<WeightBits> model_type;
		typedef neutron::mcu::kernel<WeightBits> kernel_type;
		typedef typename model_type::code_type code_type;

		model_type model;
		if (!test.expect(model.build(net, samples), label + " did not build"))
		{
			return;
		}
		test.expect(sizeof(code_type) == sizeof(typename kernel_type::code_type), label + " code types differ in width");
		test.expect(sizeof(typename model_type::accumulator_type) == sizeof(typename kernel_type::accumulator_type), label + " accumulator types differ in width");
		test.expect(static_cast<int>(kernel_type::activation_max) == model_type::activation_max, label + " activation ranges differ");

		std::vector<neutron::mcu::layer> layers(model.layer_count());
		uint16_t widest = 0;
		for (size_t i = 0; i < model.layer_count(); i++)
		{
			const typename model_type::layer &current = model.layer_at(i);
			layers[i].weights = current.weights.data();
			layers[i].biases = current.biases.data();
			layers[i].multipliers = current.multipliers.data();
			layers[i].pre_shifts = current.pre_shifts.data();
			layers[i].post_shifts = current.post_shifts.data();
			layers[i].input_size = static_cast<uint16_t>(current.input_size);
			layers[i].output_size = static_cast<uint16_t>(current.output_size);
			layers[i].activation = current.activation == neutron::helper::activation_type::linear ? 1 : 0;
			if (layers[i].output_size > widest)
			{
				widest = layers[i].output_size;
			}
		}
		test.expect(model.scratch_size() == 2u * widest, label + " scratch size disagrees with the widest layer");

		std::vector<code_type> input(model.input_size());
		std::vector<code_type> direct(model.output_size());
		std::vector<code_type> output(model.output_size());
		std::vector<code_type> work(model.scratch_size());
		std::vector<code_type> scratch(model.scratch_size());
		for (const std::vector<float> &sample : samples)
		{
			model.quantise_input(sample.data(), input.data());
			test.expect(model.forward(input.data(), direct.data(), work.data()), label + " desktop forward failed");
			test.expect(kernel_type::forward(layers.data(), static_cast<uint8_t>(layers.size()), input.data(), output.data(), scratch.data(), widest), label + " kernel forward refused a valid model");
			test.expect(output == direct, label + " kernel and quantised_model disagree");
		}
	}
	inline bool mcu_parity()
	{
		context test("mcu: mcu_parity");

		check_parity<4>(test, small_network(), small_samples(), "int4 small");
		check_parity<8>(test, small_network(), small_samples(), "int8 small");
		check_parity<16>(test, small_network(), small_samples(), "int16 small");

		// an odd input width exercises the nibble padding in the 4 bit rows
		neutron::network odd({3, 4, 2}, 9u);
		odd.layers.back().activation = neutron::helper::activation_type::linear;
		std::vector<std::vector<float>> samples;
		for (int s = 0; s < 8; s++)
		{
			samples.push_back({static_cast<float>(s) * 0.125f, 0.5f - static_cast<float>(s) * 0.0625f, static_cast<float>(s % 3) * 0.25f});
		}
		check_parity<4>(test, odd, samples, "int4 odd width");
		check_parity<8>(test, odd, samples, "int8 odd width");
		check_parity<16>(test, odd, samples, "int16 odd width");

		return test.passed();
	}

	inline bool mcu_validation()
	{
		context test("mcu: mcu_validation");

		neutron::int8_model model;
		if (!test.expect(model.build(small_network(), small_samples()), "the small network did not quantise"))
		{
			return test.passed();
		}
		std::vector<neutron::mcu::layer> layers(model.layer_count());
		for (size_t i = 0; i < model.layer_count(); i++)
		{
			const neutron::int8_model::layer &current = model.layer_at(i);
			layers[i].weights = current.weights.data();
			layers[i].biases = current.biases.data();
			layers[i].multipliers = current.multipliers.data();
			layers[i].pre_shifts = current.pre_shifts.data();
			layers[i].post_shifts = current.post_shifts.data();
			layers[i].input_size = static_cast<uint16_t>(current.input_size);
			layers[i].output_size = static_cast<uint16_t>(current.output_size);
			layers[i].activation = current.activation == neutron::helper::activation_type::linear ? 1 : 0;
		}

		typedef neutron::mcu::kernel<8> kernel_type;
		int8_t input[2] = {1, -1};
		int8_t output[2] = {0, 0};
		int8_t scratch[6] = {0, 0, 0, 0, 0, 0};
		test.expect(kernel_type::forward(layers.data(), 2, input, output, scratch, 3), "a valid model was refused");
		test.expect(!kernel_type::forward(nullptr, 2, input, output, scratch, 3), "a null layer table was accepted");
		test.expect(!kernel_type::forward(layers.data(), 0, input, output, scratch, 3), "an empty layer table was accepted");
		test.expect(!kernel_type::forward(layers.data(), 2, nullptr, output, scratch, 3), "a null input was accepted");
		test.expect(!kernel_type::forward(layers.data(), 2, input, nullptr, scratch, 3), "a null output was accepted");
		test.expect(!kernel_type::forward(layers.data(), 2, input, output, nullptr, 3), "a null scratch was accepted");
		test.expect(!kernel_type::forward(layers.data(), 2, input, output, scratch, 0), "a zero widest was accepted");
		test.expect(!kernel_type::forward(layers.data(), 2, input, output, scratch, 2), "a scratch narrower than a layer was accepted");

		return test.passed();
	}

	inline bool mcu_golden_codes()
	{
		context test("mcu: mcu_golden_codes");

		neutron::int8_model eight;
		neutron::int16_model sixteen;
		if (!test.expect(eight.build(small_network(), small_samples()) && sixteen.build(small_network(), small_samples()), "the small network did not quantise"))
		{
			return test.passed();
		}
		const std::vector<int8_t> &codes8 = eight.layer_at(0).weights;
		std::vector<int8_t> loaded8(codes8.size());
		neutron::mcu::kernel<8>::load_codes(codes8.data(), 0, loaded8.data(), static_cast<uint16_t>(loaded8.size()));
		test.expect(loaded8 == codes8, "load_codes<8> did not copy the codes");

		const std::vector<int16_t> &codes16 = sixteen.layer_at(0).weights;
		std::vector<int16_t> loaded16(codes16.size());
		neutron::mcu::kernel<16>::load_codes(codes16.data(), 0, loaded16.data(), static_cast<uint16_t>(loaded16.size()));
		test.expect(loaded16 == codes16, "load_codes<16> did not copy the codes");

		// and from an offset, the way the golden vectors are read
		const int8_t row[] = {3, -4, 5, -6};
		int8_t picked[2] = {0, 0};
		neutron::mcu::kernel<8>::load_codes(row, 1, picked, 2);
		test.expect(picked[0] == -4 && picked[1] == 5, "load_codes<8> read the wrong offset");

		return test.passed();
	}

	// The checked-in example's generated header: neutron_model_layers() has to build a coherent
	// chain of layers from the flash tables, and the kernel has to match every golden vector
	inline bool mcu_example_header()
	{
		context test("mcu: mcu_example_header");

		neutron::mcu::layer layers[NEUTRON_MODEL_LAYER_COUNT];
		neutron_model_layers(layers);
		uint16_t width = NEUTRON_MODEL_INPUT_SIZE;
		uint16_t widest = 0;
		for (int i = 0; i < NEUTRON_MODEL_LAYER_COUNT; i++)
		{
			test.expect(layers[i].input_size == width, "layer " + std::to_string(i) + " does not take the previous layer's width");
			test.expect(layers[i].output_size > 0, "layer " + std::to_string(i) + " has no outputs");
			test.expect(layers[i].activation <= 1, "layer " + std::to_string(i) + " has an unknown activation");
			width = layers[i].output_size;
			if (layers[i].output_size > widest)
			{
				widest = layers[i].output_size;
			}
		}
		test.expect(width == NEUTRON_MODEL_OUTPUT_SIZE, "the layer chain does not end at NEUTRON_MODEL_OUTPUT_SIZE");
		test.expect(widest == NEUTRON_MODEL_WIDEST, "NEUTRON_MODEL_WIDEST does not match the widest layer");
		test.expect(static_cast<uint32_t>(NEUTRON_MODEL_SCRATCH_SIZE) == 2u * NEUTRON_MODEL_WIDEST, "NEUTRON_MODEL_SCRATCH_SIZE is not twice the widest layer");
		test.expect(NEUTRON_MODEL_VECTOR_COUNT > 0, "the checked-in example has no golden vectors to check");

		typedef neutron::mcu::kernel<NEUTRON_MODEL_WEIGHT_BITS> kernel_type;
		typedef kernel_type::code_type code_type;
		code_type input[NEUTRON_MODEL_INPUT_SIZE] = {};
		code_type output[NEUTRON_MODEL_OUTPUT_SIZE] = {};
		code_type expected[NEUTRON_MODEL_OUTPUT_SIZE] = {};
		code_type scratch[NEUTRON_MODEL_SCRATCH_SIZE] = {};
		for (uint16_t v = 0; v < NEUTRON_MODEL_VECTOR_COUNT; v++)
		{
			kernel_type::load_codes(NEUTRON_MODEL_VECTOR_INPUTS, static_cast<uint32_t>(v) * NEUTRON_MODEL_INPUT_SIZE, input, NEUTRON_MODEL_INPUT_SIZE);
			kernel_type::load_codes(NEUTRON_MODEL_VECTOR_OUTPUTS, static_cast<uint32_t>(v) * NEUTRON_MODEL_OUTPUT_SIZE, expected, NEUTRON_MODEL_OUTPUT_SIZE);
			if (!test.expect(kernel_type::forward(layers, static_cast<uint8_t>(NEUTRON_MODEL_LAYER_COUNT), input, output, scratch, NEUTRON_MODEL_WIDEST), "the kernel refused the exported model on golden vector " + std::to_string(v)))
			{
				continue;
			}
			for (int i = 0; i < NEUTRON_MODEL_OUTPUT_SIZE; i++)
			{
				test.expect(output[i] == expected[i], "golden vector " + std::to_string(v) + " output " + std::to_string(i) + " is " + std::to_string(static_cast<int>(output[i])) + ", expected " + std::to_string(static_cast<int>(expected[i])));
			}
		}

		return test.passed();
	}

	inline bool mcu()
	{
		return testman::run_suite("mcu", {
			{"mcu_parity", mcu_parity},
			{"mcu_validation", mcu_validation},
			{"mcu_golden_codes", mcu_golden_codes},
			{"mcu_example_header", mcu_example_header},
		});
	}
}

#endif
