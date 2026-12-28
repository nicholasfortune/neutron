#ifndef PRECISION_TESTS_HPP
#define PRECISION_TESTS_HPP

#include <cmath>
#include <string>
#include <vector>
#include "harness.hpp"
#include "../neutron.hpp"

namespace precision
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

	inline std::vector<std::vector<float>> xor_inputs()
	{
		return {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
	}

	inline std::vector<std::vector<float>> xor_targets()
	{
		return {{0.0f}, {1.0f}, {1.0f}, {0.0f}};
	}

	// Trains a 2-4-1 XOR network in float and returns it (seed 36 converges in well under this)
	inline neutron::network trained_xor()
	{
		neutron::network net({2, 4, 1}, 36u);
		net.layers.back().activation = neutron::helper::activation_type::linear;
		const std::vector<std::vector<float>> inputs = xor_inputs();
		const std::vector<std::vector<float>> targets = xor_targets();
		neutron::network::train_workspace workspace;
		for (int epoch = 0; epoch < 600; epoch++)
		{
			for (size_t s = 0; s < inputs.size(); s++)
			{
				net.train_step(inputs[s], targets[s], 0.05f, workspace);
			}
		}
		return net;
	}

	// Worst absolute gap between the float network and a model over the samples
	template <typename Model>
	inline float worst_error(const Model &model, const neutron::network &net, const std::vector<std::vector<float>> &samples)
	{
		float worst = 0.0f;
		for (const std::vector<float> &sample : samples)
		{
			const std::vector<float> expected = net.forward_pass(sample).outputs;
			const std::vector<float> got = model.forward_pass(sample);
			if (got.size() != expected.size())
			{
				return -1.0f;
			}
			for (size_t o = 0; o < expected.size(); o++)
			{
				const float error = std::fabs(expected[o] - got[o]);
				if (error > worst)
				{
					worst = error;
				}
			}
		}
		return worst;
	}

	inline bool quantised_xor()
	{
		context test("precision: quantised_xor");

		neutron::network net = trained_xor();
		const std::vector<std::vector<float>> inputs = xor_inputs();
		const std::vector<std::vector<float>> targets = xor_targets();

		// int8: within a couple of output steps
		neutron::int8_model eight;
		if (!test.expect(eight.build(net, inputs), "the XOR network did not quantise to int8"))
		{
			return test.passed();
		}
		test.expect(eight.layer_count() == 2 && eight.input_size() == 2 && eight.output_size() == 1, "the int8 model has the wrong shape");
		test.expect(eight.scratch_size() == 8, "the int8 scratch size is not twice the widest layer (4 neurons)");
		test.expect(eight.weight_bytes() == 12 + 5 * 4 + 5 * 2 + 5 + 5, "the int8 weights, biases and requantisation do not take 52 bytes");
		for (size_t s = 0; s < inputs.size(); s++)
		{
			const float got = eight.forward_pass(inputs[s])[0];
			test.expect_near(got, net.forward_pass(inputs[s]).outputs[0], 0.05f, "a quantised XOR output drifted from the float one");
			test.expect_near(got, targets[s][0], 0.05f, "a quantised XOR output is on the wrong side");
		}

		// int16: the same network, far closer, at double the weight memory
		neutron::int16_model sixteen;
		if (!test.expect(sixteen.build(net, inputs), "the XOR network did not quantise to int16"))
		{
			return test.passed();
		}
		test.expect(sixteen.weight_bytes() == 12 * 2 + 5 * 8 + 5 * 8 + 5 + 5, "the int16 weights, biases and requantisation do not take 114 bytes");
		test.expect(sixteen.scratch_size() == 8, "the int16 scratch size is wrong");
		for (size_t s = 0; s < inputs.size(); s++)
		{
			const float got = sixteen.forward_pass(inputs[s])[0];
			test.expect_near(got, net.forward_pass(inputs[s]).outputs[0], 0.01f, "a quantised int16 XOR output drifted from the float one");
			test.expect_near(got, targets[s][0], 0.01f, "a quantised int16 XOR output is on the wrong side");
		}

		// int4: too coarse to hold this network's XOR, but it builds, is half of int8's weight
		// memory, and is coarser than int8
		neutron::int4_model four;
		if (!test.expect(four.build(net, inputs), "the XOR network did not quantise to int4"))
		{
			return test.passed();
		}
		test.expect(four.weight_bytes() == (8 + 1) / 2 + (4 + 1) / 2 + 5 * 4 + 5 * 2 + 5 + 5, "the int4 weights, biases and requantisation do not take 46 bytes");
		test.expect(four.scratch_size() == 8, "the int4 scratch size is wrong");

		const float err4 = worst_error(four, net, inputs);
		const float err8 = worst_error(eight, net, inputs);
		const float err16 = worst_error(sixteen, net, inputs);
		test.expect(err4 >= 0.0f, "the int4 forward pass returned the wrong amount of outputs");
		test.expect(err16 < err8 && err8 < err4, "wider weights are not closer: int4 " + std::to_string(err4) + ", int8 " + std::to_string(err8) + ", int16 " + std::to_string(err16));

		return test.passed();
	}

	// Per-row weight scales: a neuron whose weights are much smaller than its neighbour's keeps its
	// code range instead of being rounded away by one layer-wide scale
	inline bool quantised_row_scales()
	{
		context test("precision: quantised_row_scales");

		neutron::network net({2, 2, 1}, 5u);
		net.layers[0].weights = {1.0f, -1.0f, 0.05f, 0.05f};
		net.layers[0].biases = {0.0f, 0.0f};
		net.layers[0].activation = neutron::helper::activation_type::linear;
		net.layers[1].weights = {0.0f, 1.0f};
		net.layers[1].biases = {0.0f};
		net.layers[1].activation = neutron::helper::activation_type::linear;
		const std::vector<std::vector<float>> samples = {{1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}, {0.5f, 0.5f}, {0.25f, 0.75f}};

		neutron::int4_model model;
		if (!test.expect(model.build(net, samples), "the uneven network did not quantise to int4"))
		{
			return test.passed();
		}
		// The hidden layer carries one requantisation per neuron, and the second neuron's row of
		// weights (0.05, a twentieth of the first row's peak) is quantised to the top codes
		const neutron::int4_model::layer &hidden = model.layer_at(0);
		test.expect(hidden.multipliers.size() == 2 && hidden.pre_shifts.size() == 2 && hidden.post_shifts.size() == 2, "the hidden layer is not holding one requantisation per neuron");
		test.expect(hidden.weights.size() == 2, "an int4 hidden layer of 2 neurons by 2 inputs is not 2 bytes");
		if (hidden.weights.size() == 2)
		{
			const int even = static_cast<int8_t>(hidden.weights[1] << 4) >> 4;
			const int odd = static_cast<int8_t>(hidden.weights[1]) >> 4;
			test.expect(even == 7 && odd == 7, "a small weight row did not keep its code range (codes " + std::to_string(even) + " and " + std::to_string(odd) + ")");
		}
		for (size_t s = 0; s < samples.size(); s++)
		{
			const float expected = net.forward_pass(samples[s]).outputs[0];
			test.expect_near(model.forward_pass(samples[s])[0], expected, 0.02f, "the small-weight neuron's output drifted in int4");
		}

		return test.passed();
	}

	// Shared checks for one integer width: accuracy, and the raw integer path agreeing with the
	// convenient float one
	template <typename Model>
	inline void check_width(context &test, const neutron::network &net, const std::vector<std::vector<float>> &samples, const std::string &label, float tolerance)
	{
		Model model;
		if (!test.expect(model.build(net, samples), "the network did not quantise to " + label))
		{
			return;
		}

		const float worst = worst_error(model, net, samples);
		test.expect(worst >= 0.0f, label + " forward pass returned the wrong amount of outputs");
		test.expect(worst < tolerance, label + " error is too large (" + std::to_string(worst) + ")");

		std::vector<typename Model::code_type> input(model.input_size());
		std::vector<typename Model::code_type> output(model.output_size());
		std::vector<typename Model::code_type> scratch(model.scratch_size());
		for (const std::vector<float> &sample : samples)
		{
			model.quantise_input(sample.data(), input.data());
			test.expect(model.forward(input.data(), output.data(), scratch.data()), label + " raw forward pass failed");
			const std::vector<float> convenient = model.forward_pass(sample);
			for (size_t o = 0; o < output.size(); o++)
			{
				test.expect(model.dequantise_output(output[o]) == convenient[o], label + " raw and convenient forward passes disagree");
				const long code = output[o];
				test.expect(code >= -Model::activation_max && code <= Model::activation_max, label + " output left the code range");
			}
		}
	}

	inline bool quantised_small_network()
	{
		context test("precision: quantised_small_network");

		neutron::network net = small_network();
		const std::vector<std::vector<float>> samples = small_samples();
		check_width<neutron::int4_model>(test, net, samples, "int4", 0.15f);
		check_width<neutron::int8_model>(test, net, samples, "int8", 0.05f);
		check_width<neutron::int16_model>(test, net, samples, "int16", 0.01f);

		return test.passed();
	}

	inline bool quantised_width_ordering()
	{
		context test("precision: quantised_width_ordering");

		// 32 -> 64 -> 32 with seeded weights: bigger than the toy nets, still quick
		neutron::network net({32, 64, 32}, 7u);
		std::vector<std::vector<float>> samples(16, std::vector<float>(32));
		for (size_t s = 0; s < 16; s++)
		{
			for (size_t i = 0; i < 32; i++)
			{
				samples[s][i] = static_cast<float>(((s + 1) * (i + 3)) % 17) * 0.0625f - 0.5f;
			}
		}

		neutron::int4_model four;
		neutron::int8_model eight;
		neutron::int16_model sixteen;
		if (!test.expect(four.build(net, samples) && eight.build(net, samples) && sixteen.build(net, samples), "the 32-64-32 network did not quantise"))
		{
			return test.passed();
		}

		// 4 bit packs two weights per byte; 16 bit doubles the weights and doubles the bias and multiplier
		// sizes; every neuron also carries a multiplier and two shift counts
		test.expect(four.weight_bytes() == 32 * 64 / 2 + 64 * 32 / 2 + (64 + 32) * 4 + (64 + 32) * 2 + (64 + 32) * 2, "the int4 weights are not 2816 bytes");
		test.expect(eight.weight_bytes() == 32 * 64 + 64 * 32 + (64 + 32) * 4 + (64 + 32) * 2 + (64 + 32) * 2, "the int8 weights are not 4864 bytes");
		test.expect(sixteen.weight_bytes() == (32 * 64 + 64 * 32) * 2 + (64 + 32) * 8 + (64 + 32) * 8 + (64 + 32) * 2, "the int16 weights are not 9920 bytes");
		test.expect(four.scratch_size() == 128 && eight.scratch_size() == 128 && sixteen.scratch_size() == 128, "a scratch size is not twice the widest layer (64 neurons)");

		const float err4 = worst_error(four, net, samples);
		const float err8 = worst_error(eight, net, samples);
		const float err16 = worst_error(sixteen, net, samples);
		test.expect(err16 < err8 && err8 < err4, "wider weights are not closer: int4 " + std::to_string(err4) + ", int8 " + std::to_string(err8) + ", int16 " + std::to_string(err16));
		test.expect(err16 < 0.01f, "the int16 error is too large (" + std::to_string(err16) + ")");
		test.expect(err8 < 0.05f, "the int8 error is too large (" + std::to_string(err8) + ")");
		test.expect(err4 < 0.4f, "the int4 error is too large (" + std::to_string(err4) + ")");

		return test.passed();
	}

	// Quantising an input and scaling it back lands within one input step, and out of range values
	// clamp to the code limits
	template <typename Model>
	inline void check_input_rounding(context &test, const std::string &label)
	{
		Model model;
		if (!test.expect(model.build(small_network(), small_samples()), "the network did not quantise to " + label))
		{
			return;
		}

		const float step = model.input_scale();
		test.expect(step > 0.0f, label + " input scale is not positive");
		std::vector<float> input(model.input_size(), 0.0f);
		std::vector<typename Model::code_type> code(model.input_size(), 0);
		for (const float value : {-1.0f, -0.5f, -0.01f, 0.0f, 0.02f, 0.3f, 0.999f, 1.0f})
		{
			input[0] = value;
			model.quantise_input(input.data(), code.data());
			test.expect_near(static_cast<float>(code[0]) * step, value, step, label + " input did not survive quantising");
		}

		input[0] = 10.0f;
		model.quantise_input(input.data(), code.data());
		test.expect(code[0] == static_cast<typename Model::code_type>(Model::activation_max), label + " input did not clamp high");
		input[0] = -10.0f;
		model.quantise_input(input.data(), code.data());
		test.expect(code[0] == static_cast<typename Model::code_type>(-Model::activation_max), label + " input did not clamp low");
	}

	// The guards: nothing works on an unbuilt model, bad builds and bad buffers are refused
	template <typename Model>
	inline void check_quantised_validation(context &test, const std::string &label)
	{
		Model empty;
		std::vector<typename Model::code_type> input(2, 0);
		std::vector<typename Model::code_type> output(1, 0);
		std::vector<typename Model::code_type> scratch(2, 0);
		test.expect(!empty.forward(input.data(), output.data(), scratch.data()), label + " unbuilt model accepted a forward pass");
		test.expect(empty.forward_pass({0.5f, 0.5f}).empty(), label + " unbuilt model accepted a float forward pass");
		test.expect(empty.scratch_size() == 0 && empty.weight_bytes() == 0, label + " unbuilt model reports scratch or weights");
		test.expect(!empty.build(neutron::network{}, small_samples()), label + " accepted an empty network");
		test.expect(!empty.build(small_network(), {}), label + " accepted no calibration samples");
		test.expect(!empty.build(small_network(), {{0.5f}}), label + " accepted a sample of the wrong width");

		Model model;
		if (!test.expect(model.build(small_network(), small_samples()), label + " small network did not quantise"))
		{
			return;
		}
		std::vector<typename Model::code_type> in(model.input_size(), 0);
		std::vector<typename Model::code_type> out(model.output_size(), 0);
		std::vector<typename Model::code_type> work(model.scratch_size(), 0);
		test.expect(!model.forward(nullptr, out.data(), work.data()), label + " accepted a null input");
		test.expect(!model.forward(in.data(), nullptr, work.data()), label + " accepted a null output");
		test.expect(!model.forward(in.data(), out.data(), nullptr), label + " accepted a null scratch");
		test.expect(model.forward(in.data(), out.data(), work.data()), label + " refused a valid forward pass");
		test.expect(model.forward_pass({0.5f}).empty(), label + " accepted a float input of the wrong width");
	}

	// Building does not touch the float network, two builds agree exactly, and the integer path is
	// repeatable call after call
	template <typename Model>
	inline void check_quantised_determinism(context &test, const std::string &label)
	{
		neutron::network net = small_network();
		const neutron::network before = net;
		const std::vector<std::vector<float>> samples = small_samples();

		Model first;
		Model second;
		if (!test.expect(first.build(net, samples) && second.build(net, samples), label + " small network did not quantise"))
		{
			return;
		}
		test.expect(net.layers[0].weights == before.layers[0].weights, label + " build changed the float weights");
		test.expect(net.layers[1].biases == before.layers[1].biases, label + " build changed the float biases");
		test.expect(first.input_scale() == second.input_scale(), label + " two builds chose different input scales");
		test.expect(first.output_scale() == second.output_scale(), label + " two builds chose different output scales");
		for (const std::vector<float> &sample : samples)
		{
			test.expect(first.forward_pass(sample) == second.forward_pass(sample), label + " two builds of one network disagree");
		}

		std::vector<typename Model::code_type> input(first.input_size(), 0);
		std::vector<typename Model::code_type> one(first.output_size(), 0);
		std::vector<typename Model::code_type> two(first.output_size(), 0);
		std::vector<typename Model::code_type> scratch(first.scratch_size(), 0);
		first.quantise_input(samples[3].data(), input.data());
		first.forward(input.data(), one.data(), scratch.data());
		first.forward(input.data(), two.data(), scratch.data());
		test.expect(one == two, label + " two identical forward passes disagree");
	}

	inline bool quantised_input_rounding()
	{
		context test("precision: quantised_input_rounding");
		check_input_rounding<neutron::int4_model>(test, "int4");
		check_input_rounding<neutron::int8_model>(test, "int8");
		check_input_rounding<neutron::int16_model>(test, "int16");
		return test.passed();
	}

	inline bool quantised_validation()
	{
		context test("precision: quantised_validation");
		check_quantised_validation<neutron::int4_model>(test, "int4");
		check_quantised_validation<neutron::int8_model>(test, "int8");
		check_quantised_validation<neutron::int16_model>(test, "int16");
		return test.passed();
	}

	inline bool quantised_determinism()
	{
		context test("precision: quantised_determinism");
		check_quantised_determinism<neutron::int4_model>(test, "int4");
		check_quantised_determinism<neutron::int8_model>(test, "int8");
		check_quantised_determinism<neutron::int16_model>(test, "int16");
		return test.passed();
	}

	inline bool float_formats()
	{
		context test("precision: float_formats");

		neutron::network net = small_network();
		const std::vector<std::vector<float>> samples = small_samples();

		neutron::fp32_model single;
		neutron::fp16_model half;
		neutron::bf16_model brain;
		if (!test.expect(single.build(net) && half.build(net) && brain.build(net), "the small network did not fit a float model"))
		{
			return test.passed();
		}

		// 17 values in the network: 4 bytes each in fp32, 2 bytes each in fp16 and bf16
		test.expect(single.weight_bytes() == 17 * 4, "the fp32 model is not 68 bytes");
		test.expect(half.weight_bytes() == 17 * 2, "the fp16 model is not 34 bytes");
		test.expect(brain.weight_bytes() == 17 * 2, "the bf16 model is not 34 bytes");
		test.expect(single.scratch_size() == 6 && half.scratch_size() == 6 && brain.scratch_size() == 6, "a float model scratch size is not twice the widest layer (3 neurons)");

		const float err32 = worst_error(single, net, samples);
		const float err16 = worst_error(half, net, samples);
		const float err8 = worst_error(brain, net, samples);
		test.expect(err32 >= 0.0f && err16 >= 0.0f && err8 >= 0.0f, "a float model returned the wrong amount of outputs");
		test.expect(err32 < 1e-5f, "fp32 drifted from the float network (" + std::to_string(err32) + ")");
		test.expect(err16 < 0.01f, "fp16 drifted too far (" + std::to_string(err16) + ")");
		test.expect(err8 < 0.03f, "bf16 drifted too far (" + std::to_string(err8) + ")");
		test.expect(err32 < err16 && err16 < err8, "the float formats are not ordered by precision: fp32 " + std::to_string(err32) + ", fp16 " + std::to_string(err16) + ", bf16 " + std::to_string(err8));

		// The raw scalar path agrees exactly with the float convenience one
		using scalar = neutron::fp16_model::scalar;
		std::vector<scalar> encoded(half.input_size(), static_cast<scalar>(0.0f));
		std::vector<scalar> raw(half.output_size(), static_cast<scalar>(0.0f));
		std::vector<scalar> scratch(half.scratch_size(), static_cast<scalar>(0.0f));
		for (const std::vector<float> &sample : samples)
		{
			half.encode_input(sample.data(), encoded.data());
			test.expect(half.forward(encoded.data(), raw.data(), scratch.data()), "the raw fp16 forward failed");
			const std::vector<float> convenient = half.forward_pass(sample);
			std::vector<float> widened(half.output_size(), 0.0f);
			half.decode_output(raw.data(), widened.data());
			test.expect(widened == convenient, "the raw and convenient fp16 passes disagree");
		}

		// Widening an encoded input lands within the format's precision
		using bfloat_scalar = neutron::bf16_model::scalar;
		std::vector<bfloat_scalar> bfloat_encoded(half.input_size(), static_cast<bfloat_scalar>(0.0f));
		for (const float value : {0.25f, -0.5f, 0.75f})
		{
			std::vector<float> input(half.input_size(), value);
			half.encode_input(input.data(), encoded.data());
			test.expect_near(static_cast<float>(encoded[0]), value, 0.005f, "an fp16 input did not round trip");
			brain.encode_input(input.data(), bfloat_encoded.data());
			test.expect_near(static_cast<float>(bfloat_encoded[0]), value, 0.02f, "a bf16 input did not round trip");
		}

		return test.passed();
	}

	inline bool float_xor()
	{
		context test("precision: float_xor");

		neutron::network net = trained_xor();
		const std::vector<std::vector<float>> inputs = xor_inputs();
		const std::vector<std::vector<float>> targets = xor_targets();

		neutron::fp32_model single;
		neutron::fp16_model half;
		neutron::bf16_model brain;
		if (!test.expect(single.build(net) && half.build(net) && brain.build(net), "the XOR network did not fit the float models"))
		{
			return test.passed();
		}
		test.expect(single.weight_bytes() == (12 + 5) * 4, "the fp32 model is not 68 bytes");
		test.expect(half.weight_bytes() == (12 + 5) * 2, "the fp16 model is not 34 bytes");
		test.expect(brain.weight_bytes() == (12 + 5) * 2, "the bf16 model is not 34 bytes");

		for (size_t s = 0; s < inputs.size(); s++)
		{
			const float expected = net.forward_pass(inputs[s]).outputs[0];
			const std::vector<float> from_single = single.forward_pass(inputs[s]);
			const std::vector<float> from_half = half.forward_pass(inputs[s]);
			const std::vector<float> from_brain = brain.forward_pass(inputs[s]);
			test.expect_near(from_single[0], expected, 0.001f, "an fp32 XOR output drifted");
			test.expect_near(from_half[0], expected, 0.05f, "an fp16 XOR output drifted");
			test.expect_near(from_brain[0], expected, 0.05f, "a bf16 XOR output drifted");
			test.expect_near(from_half[0], targets[s][0], 0.05f, "an fp16 XOR output is on the wrong side");
			test.expect_near(from_brain[0], targets[s][0], 0.05f, "a bf16 XOR output is on the wrong side");
		}

		return test.passed();
	}

	inline bool float_validation()
	{
		context test("precision: float_validation");

		using scalar = neutron::fp16_model::scalar;
		neutron::fp16_model empty;
		std::vector<scalar> input(2, static_cast<scalar>(0.0f));
		std::vector<scalar> output(1, static_cast<scalar>(0.0f));
		std::vector<scalar> scratch(2, static_cast<scalar>(0.0f));
		test.expect(!empty.forward(input.data(), output.data(), scratch.data()), "an unbuilt float model accepted a forward pass");
		test.expect(empty.forward_pass({0.5f, 0.5f}).empty(), "an unbuilt float model accepted a float forward pass");
		test.expect(empty.scratch_size() == 0 && empty.weight_bytes() == 0, "an unbuilt float model reports scratch or weights");
		test.expect(!empty.build(neutron::network{}), "an empty network was copied into a float model");

		neutron::fp16_model model;
		if (!test.expect(model.build(small_network()), "the small network did not fit the fp16 model"))
		{
			return test.passed();
		}
		input.resize(model.input_size());
		output.resize(model.output_size());
		scratch.resize(model.scratch_size());
		test.expect(!model.forward(nullptr, output.data(), scratch.data()), "a null input was accepted");
		test.expect(!model.forward(input.data(), nullptr, scratch.data()), "a null output was accepted");
		test.expect(!model.forward(input.data(), output.data(), nullptr), "a null scratch was accepted");
		test.expect(model.forward(input.data(), output.data(), scratch.data()), "a valid forward pass was refused");
		test.expect(model.forward_pass({0.5f}).empty(), "a float input of the wrong width was accepted");

		// Determinism: two builds agree, and nothing happened to the float network
		neutron::network net = small_network();
		const neutron::network before = net;
		neutron::fp16_model first;
		neutron::fp16_model second;
		test.expect(first.build(net) && second.build(net), "the small network did not fit the fp16 model");
		test.expect(net.layers[0].weights == before.layers[0].weights, "building a float model changed the network");
		for (const std::vector<float> &sample : small_samples())
		{
			test.expect(first.forward_pass(sample) == second.forward_pass(sample), "two fp16 builds of one network disagree");
		}

		return test.passed();
	}

	inline bool precision()
	{
		return testman::run_suite("precision", {
			{"quantised_xor", quantised_xor},
			{"quantised_row_scales", quantised_row_scales},
			{"quantised_small_network", quantised_small_network},
			{"quantised_width_ordering", quantised_width_ordering},
			{"quantised_input_rounding", quantised_input_rounding},
			{"quantised_validation", quantised_validation},
			{"quantised_determinism", quantised_determinism},
			{"float_formats", float_formats},
			{"float_xor", float_xor},
			{"float_validation", float_validation},
		});
	}
}

#endif




