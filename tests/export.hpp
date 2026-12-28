#ifndef EXPORT_TESTS_HPP
#define EXPORT_TESTS_HPP

#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>
#include "harness.hpp"
#include "../export.hpp"

namespace exporting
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

	// Pulls the numbers out of one generated table
	inline std::vector<long long> table_values(const std::string &text, const std::string &name)
	{
		std::vector<long long> values;
		const std::string marker = " " + name + "[] NEUTRON_MODEL_PROGMEM = {";
		const size_t start = text.find(marker);
		if (start == std::string::npos)
		{
			return values;
		}
		const size_t open = start + marker.size();
		const size_t close = text.find("};", open);
		if (close == std::string::npos)
		{
			return values;
		}
		const std::string body = text.substr(open, close - open);
		const char *p = body.c_str();
		const char *end = p + body.size();
		while (p < end)
		{
			while (p < end && (*p == ' ' || *p == '\n' || *p == '\t' || *p == ','))
			{
				p++;
			}
			if (p >= end)
			{
				break;
			}
			char *stop = nullptr;
			const long long value = std::strtoll(p, &stop, 10);
			if (stop == p)
			{
				break;
			}
			values.push_back(value);
			p = stop;
		}
		return values;
	}

	// A generated table holds exactly the values the quantised model holds, in the same order
	template <typename T>
	inline bool same_table(context &test, const std::string &text, const std::string &name, const std::vector<T> &expected, const std::string &label)
	{
		const std::vector<long long> got = table_values(text, name);
		bool same = got.size() == expected.size();
		for (size_t i = 0; same && i < got.size(); i++)
		{
			same = got[i] == static_cast<long long>(expected[i]);
		}
		return test.expect(same, label + " does not match the quantised model (" + std::to_string(got.size()) + " values, expected " + std::to_string(expected.size()) + ")");
	}
	// Checks one exported width: macros, table types, and every table against the quantised model
	template <int WeightBits>
	inline void check_export(context &test, const std::string &label, const std::string &weight_type, const std::string &bias_type, const std::string &multiplier_type)
	{
		typedef neutron::quantised_model<WeightBits> model_type;

		neutron::codegen::header_options options;
		options.weight_bits = WeightBits;
		options.file_name = "dir/small_model.h";
		options.name = "small";
		options.description = "a 2-3-2 test network";
		std::string text;
		std::string error;
		neutron::codegen::header_stats stats;
		if (!test.expect(neutron::codegen::make_header(small_network(), small_samples(), {}, options, text, error, &stats), label + " did not export: " + error))
		{
			return;
		}

		test.expect(text.find("#ifndef SMALL_MODEL_H") != std::string::npos && text.find("#define SMALL_MODEL_H") != std::string::npos, label + " include guard is not taken from the file name");
		test.expect(text.find("#define NEUTRON_MODEL_WEIGHT_BITS " + std::to_string(WeightBits)) != std::string::npos, label + " weight bits macro is wrong");
		test.expect(text.find("#define NEUTRON_MODEL_LAYER_COUNT 2") != std::string::npos, label + " layer count macro is wrong");
		test.expect(text.find("#define NEUTRON_MODEL_INPUT_SIZE 2") != std::string::npos, label + " input size macro is wrong");
		test.expect(text.find("#define NEUTRON_MODEL_OUTPUT_SIZE 2") != std::string::npos, label + " output size macro is wrong");
		test.expect(text.find("#define NEUTRON_MODEL_WIDEST 3") != std::string::npos, label + " widest macro is wrong");
		test.expect(text.find("#define NEUTRON_MODEL_SCRATCH_SIZE 6") != std::string::npos, label + " scratch size macro is wrong");
		test.expect(text.find("#define NEUTRON_MODEL_VECTOR_COUNT 0") != std::string::npos, label + " vector count macro is wrong");
		test.expect(text.find("#define NEUTRON_MODEL_INPUT_SCALE ") != std::string::npos && text.find("#define NEUTRON_MODEL_OUTPUT_SCALE ") != std::string::npos, label + " scale macros are missing");
		test.expect(text.find("// Name: small") != std::string::npos && text.find("// Description: a 2-3-2 test network") != std::string::npos, label + " name and description are not in the comment");
		test.expect(text.find("#include <stddef.h>") != std::string::npos, label + " does not include stddef.h for size_t");
		test.expect(text.find("template <size_t TableSize>\nstatic inline void neutron_model_layers(neutron::mcu::layer (&layers)[TableSize])") != std::string::npos, label + " layer table helper is missing or not sized");
		test.expect(text.find("static_assert(TableSize >= NEUTRON_MODEL_LAYER_COUNT") != std::string::npos, label + " layer table helper does not check the table size");
		test.expect(text.find("static const " + weight_type + " NEUTRON_MODEL_L0_WEIGHTS[]") != std::string::npos, label + " weight table has the wrong type");
		test.expect(text.find("static const " + bias_type + " NEUTRON_MODEL_L0_BIASES[]") != std::string::npos, label + " bias table has the wrong type");
		test.expect(text.find("static const " + multiplier_type + " NEUTRON_MODEL_L0_MULTIPLIERS[]") != std::string::npos, label + " multiplier table has the wrong type");
		test.expect(text.find("static const uint8_t NEUTRON_MODEL_L0_PRE_SHIFTS[]") != std::string::npos, label + " pre-shift table has the wrong type");
		test.expect(text.find("static const uint8_t NEUTRON_MODEL_L0_POST_SHIFTS[]") != std::string::npos, label + " post-shift table has the wrong type");
		test.expect(text.find("NEUTRON_MODEL_VECTOR_INPUTS") == std::string::npos, label + " wrote golden vector tables without golden vectors");

		model_type model;
		if (!test.expect(model.build(small_network(), small_samples()), label + " did not quantise"))
		{
			return;
		}
		test.expect(stats.table_bytes == model.weight_bytes(), label + " reported the wrong table size");
		test.expect(stats.scratch_bytes == model.scratch_size() * sizeof(typename model_type::code_type), label + " reported the wrong scratch size");
		test.expect(stats.vector_bytes == 0 && stats.worst_output_error == 0.0f, label + " reported vector stats without golden vectors");
		for (size_t i = 0; i < model.layer_count(); i++)
		{
			const typename model_type::layer &current = model.layer_at(i);
			const std::string prefix = "NEUTRON_MODEL_L" + std::to_string(i) + "_";
			same_table(test, text, prefix + "WEIGHTS", current.weights, label + " " + prefix + "WEIGHTS");
			same_table(test, text, prefix + "BIASES", current.biases, label + " " + prefix + "BIASES");
			same_table(test, text, prefix + "MULTIPLIERS", current.multipliers, label + " " + prefix + "MULTIPLIERS");
			same_table(test, text, prefix + "PRE_SHIFTS", current.pre_shifts, label + " " + prefix + "PRE_SHIFTS");
			same_table(test, text, prefix + "POST_SHIFTS", current.post_shifts, label + " " + prefix + "POST_SHIFTS");
		}
	}
	inline bool export_widths()
	{
		context test("export: export_widths");
		check_export<4>(test, "int4", "uint8_t", "int32_t", "uint16_t");
		check_export<8>(test, "int8", "int8_t", "int32_t", "uint16_t");
		check_export<16>(test, "int16", "int16_t", "int64_t", "int64_t");
		return test.passed();
	}

	inline bool export_golden_vectors()
	{
		context test("export: export_golden_vectors");

		const neutron::network net = small_network();
		const std::vector<std::vector<float>> samples = small_samples();
		neutron::codegen::header_options options;
		options.weight_bits = 8;
		options.file_name = "vector_model.h";
		std::string text;
		std::string error;
		neutron::codegen::header_stats stats;
		if (!test.expect(neutron::codegen::make_header(net, samples, samples, options, text, error, &stats), "the vector export failed: " + error))
		{
			return test.passed();
		}
		test.expect(text.find("#define NEUTRON_MODEL_VECTOR_COUNT 6") != std::string::npos, "the vector count is wrong");
		test.expect(text.find("static const int8_t NEUTRON_MODEL_VECTOR_INPUTS[]") != std::string::npos, "the vector inputs have the wrong type");
		test.expect(text.find("static const int8_t NEUTRON_MODEL_VECTOR_OUTPUTS[]") != std::string::npos, "the vector outputs have the wrong type");

		// the codes in the tables are exactly the desktop model's
		neutron::int8_model model;
		if (!test.expect(model.build(net, samples), "the small network did not quantise"))
		{
			return test.passed();
		}
		std::vector<int8_t> expected_inputs;
		std::vector<int8_t> expected_outputs;
		for (size_t s = 0; s < samples.size(); s++)
		{
			std::vector<int8_t> input(model.input_size());
			std::vector<int8_t> output(model.output_size());
			std::vector<int8_t> scratch(model.scratch_size());
			model.quantise_input(samples[s].data(), input.data());
			model.forward(input.data(), output.data(), scratch.data());
			expected_inputs.insert(expected_inputs.end(), input.begin(), input.end());
			expected_outputs.insert(expected_outputs.end(), output.begin(), output.end());
		}
		same_table(test, text, "NEUTRON_MODEL_VECTOR_INPUTS", expected_inputs, "int8 vector inputs");
		same_table(test, text, "NEUTRON_MODEL_VECTOR_OUTPUTS", expected_outputs, "int8 vector outputs");

		// the reported worst output error is the largest gap between the quantised and float outputs
		float expected_worst = 0.0f;
		for (size_t s = 0; s < samples.size(); s++)
		{
			const std::vector<float> quantised = model.forward_pass(samples[s]);
			const neutron::network::output reference = net.forward_pass(samples[s]);
			for (size_t i = 0; i < quantised.size() && i < reference.outputs.size(); i++)
			{
				const float difference = quantised[i] - reference.outputs[i];
				const float magnitude = difference < 0.0f ? -difference : difference;
				if (magnitude > expected_worst)
				{
					expected_worst = magnitude;
				}
			}
		}
		test.expect(stats.vector_bytes == static_cast<uint32_t>(samples.size() * (model.input_size() + model.output_size()) * sizeof(int8_t)), "the golden vector tables' byte count is wrong");
		test.expect(std::fabs(stats.worst_output_error - expected_worst) <= 1e-6f, "the reported worst output error is wrong (" + std::to_string(stats.worst_output_error) + ", expected " + std::to_string(expected_worst) + ")");
		test.expect(stats.worst_output_error > 0.0f, "the worst output error is zero for a quantised model");

		// 16 bit models use int16 tables
		options.weight_bits = 16;
		options.file_name = "wide_model.h";
		error.clear();
		if (test.expect(neutron::codegen::make_header(small_network(), small_samples(), small_samples(), options, text, error), "the int16 vector export failed: " + error))
		{
			test.expect(text.find("static const int16_t NEUTRON_MODEL_VECTOR_INPUTS[]") != std::string::npos, "the int16 vector inputs have the wrong type");
			test.expect(text.find("static const int16_t NEUTRON_MODEL_VECTOR_OUTPUTS[]") != std::string::npos, "the int16 vector outputs have the wrong type");
		}

		return test.passed();
	}

	inline bool export_errors()
	{
		context test("export: export_errors");

		neutron::codegen::header_options options;
		options.file_name = "model.h";
		std::string text = "something";
		std::string error;
		test.expect(!neutron::codegen::make_header(neutron::network{}, small_samples(), {}, options, text, error) && !error.empty() && text.empty(), "an empty network exported");
		error.clear();
		test.expect(!neutron::codegen::make_header(small_network(), {}, {}, options, text, error) && !error.empty(), "a model with no calibration samples exported");
		error.clear();
		test.expect(!neutron::codegen::make_header(small_network(), small_samples(), {{0.5f}}, options, text, error) && error.find("golden vector") != std::string::npos, "a golden vector of the wrong width exported");
		error.clear();
		options.weight_bits = 3;
		test.expect(!neutron::codegen::make_header(small_network(), small_samples(), {}, options, text, error) && error.find("4, 8 or 16") != std::string::npos, "weight bits of 3 exported");

		// a layer wider than the kernel's 16 bit sizes is refused rather than silently truncated
		options.weight_bits = 8;
		neutron::network wide({32768, 1}, 1u);
		const std::vector<std::vector<float>> samples(1, std::vector<float>(32768, 0.25f));
		error.clear();
		test.expect(!neutron::codegen::make_header(wide, samples, {}, options, text, error) && error.find("16 bit") != std::string::npos, "a 32768 wide layer exported");

		// a NaN or an infinity anywhere the model is measured or driven with is refused
		neutron::network not_finite = small_network();
		not_finite.layers[0].weights[0] = std::numeric_limits<float>::quiet_NaN();
		error.clear();
		test.expect(!neutron::codegen::make_header(not_finite, small_samples(), {}, options, text, error) && error.find("finite") != std::string::npos, "a network with a NaN weight exported");
		std::vector<std::vector<float>> bad_samples = small_samples();
		bad_samples[1][0] = std::numeric_limits<float>::infinity();
		error.clear();
		test.expect(!neutron::codegen::make_header(small_network(), bad_samples, {}, options, text, error) && error.find("finite") != std::string::npos, "a calibration sample with an infinity exported");
		std::vector<std::vector<float>> bad_vectors = small_samples();
		bad_vectors[2][1] = -std::numeric_limits<float>::infinity();
		error.clear();
		test.expect(!neutron::codegen::make_header(small_network(), small_samples(), bad_vectors, options, text, error) && error.find("finite") != std::string::npos, "a golden vector with an infinity exported");

		return test.passed();
	}

	inline bool exporting()
	{
		return testman::run_suite("export", {
			{"export_widths", export_widths},
			{"export_golden_vectors", export_golden_vectors},
			{"export_errors", export_errors},
		});
	}
}

#endif
