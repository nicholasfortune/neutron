#ifndef NATIVE_TESTS_HPP
#define NATIVE_TESTS_HPP

#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "harness.hpp"
#include "../neutron.hpp"

namespace native_tests
{
	using testman::context;
	using testman::temp_file;

	inline neutron::network trained_xor()
	{
		neutron::network net({2, 4, 1}, 36u);
		net.layers.back().activation = neutron::helper::activation_type::linear;
		const std::vector<std::vector<float>> inputs = {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
		const std::vector<std::vector<float>> targets = {{0.0f}, {1.0f}, {1.0f}, {0.0f}};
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

	inline std::vector<std::vector<float>> xor_samples()
	{
		return {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.25f, 0.75f}, {-0.5f, 0.5f}};
	}

	inline neutron::network softmax_network()
	{
		neutron::network net({2, 3, 2}, 7u);
		net.layers[0].weights = {0.5f, -0.25f, 1.0f, -1.0f, 0.75f, 0.125f};
		net.layers[0].biases = {0.1f, -0.2f, 0.05f};
		net.layers[1].weights = {0.5f, -0.5f, 0.25f, 1.0f, -0.75f, 0.125f};
		net.layers[1].biases = {0.25f, -0.5f};
		net.layers.back().activation = neutron::helper::activation_type::softmax;
		return net;
	}

	inline neutron::binary::execution_plan sample_plan()
	{
		neutron::binary::execution_plan plan;
		plan.input_size = 2;
		plan.input_scale = 0.01f;
		plan.layers.resize(2);
		for (size_t i = 0; i < plan.layers.size(); i++)
		{
			neutron::binary::execution_plan_layer &layer = plan.layers[i];
			layer.input_size = i == 0 ? 2 : 3;
			layer.output_size = i == 0 ? 3 : 2;
			layer.weight_type = static_cast<uint8_t>(neutron::binary::dtype::int8);
			layer.activation = i == 0 ? static_cast<uint8_t>(neutron::helper::activation_type::relu)
									  : static_cast<uint8_t>(neutron::helper::activation_type::linear);
			layer.input_scale = i == 0 ? plan.input_scale : plan.layers[i - 1].output_scale;
			layer.output_scale = i == 0 ? 0.02f : 0.03f;
			layer.weight_scale = 0.005f;
			layer.weight_zero_point = 0;
			layer.weight_crc32 = 0x12345678u + static_cast<uint32_t>(i);
			layer.bias_crc32 = 0x87654321u + static_cast<uint32_t>(i);
			layer.biases.assign(layer.output_size, 1);
			if (layer.output_size > 1) layer.biases[1] = -2;
			layer.multipliers.assign(layer.output_size, 30000);
			layer.pre_shifts.assign(layer.output_size, 2);
			layer.post_shifts.assign(layer.output_size, 15);
		}
		return plan;
	}

	inline bool plan_roundtrip()
	{
		context test("native: plan_roundtrip");
		const neutron::binary::execution_plan plan = sample_plan();
		std::vector<uint8_t> payload;
		std::string error;
		if (!test.expect(neutron::binary::encode_execution_plan(plan, payload, error), "a valid plan did not encode: " + error))
		{
			return test.passed();
		}
		neutron::binary::execution_plan decoded;
		if (!test.expect(neutron::binary::decode_execution_plan(payload.data(), payload.size(), decoded), "the encoded plan did not decode"))
		{
			return test.passed();
		}
		test.expect(decoded.input_size == plan.input_size && decoded.input_scale == plan.input_scale && decoded.layers.size() == plan.layers.size(),
					"the plan header did not round-trip");
		if (decoded.layers.size() == plan.layers.size())
		{
			for (size_t i = 0; i < plan.layers.size(); i++)
			{
				const neutron::binary::execution_plan_layer &a = plan.layers[i];
				const neutron::binary::execution_plan_layer &b = decoded.layers[i];
				test.expect(a.input_size == b.input_size && a.output_size == b.output_size && a.weight_type == b.weight_type &&
							a.activation == b.activation && a.input_scale == b.input_scale && a.output_scale == b.output_scale &&
							a.weight_scale == b.weight_scale && a.weight_zero_point == b.weight_zero_point &&
							a.weight_crc32 == b.weight_crc32 && a.bias_crc32 == b.bias_crc32,
							"a plan layer's fixed fields did not round-trip");
				test.expect(a.biases == b.biases && a.multipliers == b.multipliers && a.pre_shifts == b.pre_shifts && a.post_shifts == b.post_shifts,
							"a plan layer's arrays did not round-trip");
			}
		}
		test.expect(!neutron::binary::decode_execution_plan(payload.data(), payload.size() - 1, decoded), "a truncated plan decoded");
		test.expect(!neutron::binary::decode_execution_plan(payload.data(), 12, decoded), "a short plan header decoded");

		neutron::binary::execution_plan bad = plan;
		bad.input_scale = 0.0f;
		test.expect(!neutron::binary::encode_execution_plan(bad, payload, error) && !error.empty(), "a zero input scale encoded");
		bad = plan;
		bad.layers[0].weight_scale = -1.0f;
		test.expect(!neutron::binary::encode_execution_plan(bad, payload, error), "a negative weight scale encoded");
		bad = plan;
		bad.layers[1].input_scale = 0.5f;
		test.expect(!neutron::binary::encode_execution_plan(bad, payload, error), "a broken layer chain encoded");
		return test.passed();
	}

	inline bool plan_metadata_roundtrip()
	{
		context test("native: plan_metadata_roundtrip");
		const neutron::binary::execution_plan plan = sample_plan();
		neutron::binary::model_info info;
		info.name = "planned";
		const std::vector<uint8_t> metadata = neutron::binary::build_metadata(2, {{2, 3, 0}, {3, 2, 1}}, info, &plan);
		std::vector<neutron::binary::metadata_record> records;
		if (!test.expect(neutron::binary::metadata_parse(metadata.data(), metadata.size(), records), "metadata with a plan did not parse"))
		{
			return test.passed();
		}
		neutron::binary::metadata_record record;
		if (!test.expect(neutron::binary::metadata_find(records, neutron::binary::tag_execution_plan, record), "the plan tag is missing"))
		{
			return test.passed();
		}
		neutron::binary::execution_plan decoded;
		test.expect(neutron::binary::decode_execution_plan(record.payload, record.length, decoded), "the plan metadata did not decode");
		test.expect(decoded.layers.size() == plan.layers.size() && decoded.input_size == plan.input_size, "the plan metadata changed");
		return test.passed();
	}

	inline bool plan_preserves_tensors()
	{
		context test("native: plan_preserves_tensors");
		const neutron::network net = trained_xor();
		neutron::binary::save_options options;
		options.weights_dtype = neutron::binary::dtype::int8;
		options.info.name = "before plan";
		options.info.description = "raw tensor preservation";
		std::vector<uint8_t> base;
		if (!test.expect(net.save_bytes(base, options), "the base image did not save"))
		{
			return test.passed();
		}
		neutron::binary::image base_view;
		if (!test.expect(base_view.parse(base.data(), base.size()) && base_view.verify(), "the base image did not verify"))
		{
			return test.passed();
		}
		neutron::binary::execution_plan plan;
		std::string error;
		const neutron::network decoded = neutron::network::from_bytes(base.data(), base.size());
		if (!test.expect(neutron::make_execution_plan(base_view, decoded, xor_samples(), plan, error), "the plan did not build: " + error))
		{
			return test.passed();
		}
		std::vector<uint8_t> planned;
		if (!test.expect(neutron::binary::build_image_with_plan(base_view, plan, planned, error), "the planned image did not build: " + error))
		{
			return test.passed();
		}
		neutron::binary::image planned_view;
		if (!test.expect(planned_view.parse(planned.data(), planned.size()) && planned_view.verify(), "the planned image did not verify"))
		{
			return test.passed();
		}
		neutron::binary::execution_plan read_plan;
		test.expect(neutron::binary::read_execution_plan(planned_view, read_plan), "the planned image has no plan");
		test.expect(!neutron::binary::read_execution_plan(base_view, read_plan), "the base image unexpectedly has a plan");

		test.expect(base_view.head.map_count == planned_view.head.map_count, "the tensor map count changed");
		for (uint32_t i = 0; i < base_view.head.map_count; i++)
		{
			neutron::binary::tensor_entry before;
			neutron::binary::tensor_entry after;
			if (!test.expect(base_view.entry_at(i, before) && planned_view.entry_at(i, after), "a tensor map entry went missing"))
			{
				continue;
			}
			const uint64_t packed = neutron::binary::dtype_packed_bytes(static_cast<neutron::binary::dtype>(before.type), before.elements);
			test.expect(before.layer == after.layer && before.role == after.role && before.type == after.type &&
						before.elements == after.elements && before.scale == after.scale && before.zero_point == after.zero_point,
						"a tensor map entry changed while adding a plan");
			test.expect(std::memcmp(base_view.data + before.offset, planned_view.data + after.offset, static_cast<size_t>(packed)) == 0,
						"stored tensor bytes changed while adding a plan");
		}

		temp_file file("native_plan");
		std::ofstream out(file.name(), std::ios::binary | std::ios::trunc);
		out.write(reinterpret_cast<const char *>(planned.data()), static_cast<std::streamsize>(planned.size()));
		out.close();
		neutron::binary::model_info info;
		test.expect(neutron::binary::read_model_info(file.name(), info) && info.name == "before plan" &&
					info.description == "raw tensor preservation", "tier-one metadata changed while adding a plan");
		const neutron::network reread = neutron::network::read_network(file.name());
		test.expect(!reread.layers.empty() && reread.layers.size() == net.layers.size(), "the planned file is no longer readable by read_network");
		return test.passed();
	}

	template <int WeightBits>
	inline void check_native_type(context &test, const neutron::network &net, const std::vector<std::vector<float>> &samples,
								  neutron::binary::dtype type, float tolerance, const std::string &label)
	{
		neutron::binary::save_options options;
		options.weights_dtype = type;
		std::vector<uint8_t> bytes;
		std::string error;
		if (!test.expect(net.save_bytes_with_plan(bytes, options, samples, &error), label + " did not save with a plan: " + error))
		{
			return;
		}
		neutron::native_model<WeightBits> model;
		if (!test.expect(model.load(bytes.data(), bytes.size()), label + " did not load"))
		{
			return;
		}
		test.expect(model.input_size() == net.layers.front().input_size && model.output_size() == net.layers.back().output_size &&
					model.layer_count() == net.layers.size() && model.scratch_size() > 0 && model.weight_bytes() > 0,
					label + " reports the wrong dimensions or sizes");
		test.expect(!model.has_softmax_output(), label + " unexpectedly reports a softmax output");

		neutron::binary::image view;
		if (test.expect(view.parse(bytes.data(), bytes.size()) && view.verify(), label + " image did not verify"))
		{
			neutron::binary::tensor_entry entry;
			if (test.expect(view.find(0, static_cast<uint8_t>(neutron::binary::role::weights), entry), label + " has no first weight tensor"))
			{
				const size_t packed = static_cast<size_t>(neutron::binary::dtype_packed_bytes(type, entry.elements));
				test.expect(model.layer_at(0).weights.size() == packed &&
							std::memcmp(model.layer_at(0).weights.data(), view.data + entry.offset, packed) == 0,
							label + " did not copy the stored weight bytes verbatim");
			}
		}

		using model_type = neutron::native_model<WeightBits>;
		using code_type = typename model_type::code_type;
		std::vector<code_type> input(model.input_size());
		std::vector<code_type> codes(model.output_size());
		std::vector<code_type> scratch(model.scratch_size());
		test.expect(!model.forward(nullptr, codes.data(), scratch.data()), label + " accepted a null input");
		test.expect(!model.forward(input.data(), nullptr, scratch.data()), label + " accepted a null output");
		test.expect(!model.forward(input.data(), codes.data(), nullptr), label + " accepted a null scratch");

		for (const std::vector<float> &sample : samples)
		{
			const std::vector<float> expected = net.forward_pass(sample).outputs;
			const std::vector<float> got = model.forward_pass(sample);
			test.expect_vec_near(got, expected, tolerance, label + " forward_pass drifted from the float network");
			model.quantise_input(sample.data(), input.data());
			const std::vector<float> first = model.forward_pass(sample);
			test.expect(first == got, label + " is not deterministic");
			if (test.expect(model.forward(input.data(), codes.data(), scratch.data()), label + " integer forward failed"))
			{
				for (size_t j = 0; j < codes.size() && j < got.size(); j++)
				{
					test.expect_near(model.dequantise_output(codes[j]), got[j], 1e-5f, label + " code dequantisation disagrees with forward_pass");
				}
			}
		}

		neutron::native_model<WeightBits == 4 ? 16 : 4> wrong_width;
		test.expect(!wrong_width.load(bytes.data(), bytes.size()), label + " loaded into the wrong native width");
	}

	inline bool native_models()
	{
		context test("native: native_models");
		const neutron::network net = trained_xor();
		const std::vector<std::vector<float>> samples = xor_samples();
		check_native_type<4>(test, net, samples, neutron::binary::dtype::int4, 0.3f, "int4");
		check_native_type<4>(test, net, samples, neutron::binary::dtype::uint4, 0.3f, "uint4");
		check_native_type<8>(test, net, samples, neutron::binary::dtype::int8, 0.05f, "int8");
		check_native_type<8>(test, net, samples, neutron::binary::dtype::uint8, 0.05f, "uint8");
		check_native_type<16>(test, net, samples, neutron::binary::dtype::int16, 0.01f, "int16");

		// Odd input widths exercise int4/uint4 nibbles that cross row boundaries in the flat
		// tensor payload (the .neu format packs elements continuously, not one row per byte).
		neutron::network odd({3, 4, 1}, 9u);
		odd.layers[0].weights = {0.5f, -0.25f, 0.75f, 1.0f, -0.5f, 0.25f, 0.75f, 0.125f, -0.75f, 0.25f, -0.5f, 0.5f};
		odd.layers[0].biases = {0.1f, -0.2f, 0.05f, 0.15f};
		odd.layers[1].weights = {0.5f, -0.25f, 0.75f, 0.125f};
		odd.layers[1].biases = {0.1f};
		odd.layers.back().activation = neutron::helper::activation_type::linear;
		const std::vector<std::vector<float>> odd_samples = {
			{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
			{0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {-1.0f, 0.5f, 0.25f}};
		check_native_type<4>(test, odd, odd_samples, neutron::binary::dtype::int4, 0.3f, "int4 odd input");
		check_native_type<4>(test, odd, odd_samples, neutron::binary::dtype::uint4, 0.3f, "uint4 odd input");
		check_native_type<8>(test, odd, odd_samples, neutron::binary::dtype::int8, 0.05f, "int8 odd input");

		// save_network_with_plan writes a file that native_model can load directly
		temp_file file("native_saved");
		neutron::binary::save_options options;
		options.weights_dtype = neutron::binary::dtype::int8;
		std::string error;
		if (test.expect(net.save_network_with_plan(file.name(), options, samples, &error), "save_network_with_plan failed: " + error))
		{
			neutron::native_int8_model loaded;
			test.expect(loaded.load(file.name()), "a file written by save_network_with_plan did not load natively");
		}
		return test.passed();
	}

	inline bool plan_keeps_ecc_and_replaces_plan()
	{
		context test("native: plan_keeps_ecc_and_replaces_plan");
		const neutron::network net = trained_xor();
		neutron::binary::save_options options;
		options.weights_dtype = neutron::binary::dtype::int8;
		options.checksums = false;
		options.ecc_strength = 4;
		options.info.name = "ecc plan";
		std::vector<uint8_t> base;
		if (!test.expect(net.save_bytes(base, options), "the ECC base image did not save"))
		{
			return test.passed();
		}
		neutron::binary::image base_view;
		if (!test.expect(base_view.parse(base.data(), base.size()) && base_view.verify(), "the ECC base image did not verify"))
		{
			return test.passed();
		}
		const neutron::network decoded = neutron::network::from_bytes(base.data(), base.size());
		neutron::binary::execution_plan plan;
		std::string error;
		if (!test.expect(neutron::make_execution_plan(base_view, decoded, xor_samples(), plan, error), "the ECC plan did not build: " + error))
		{
			return test.passed();
		}
		std::vector<uint8_t> planned;
		if (!test.expect(neutron::binary::build_image_with_plan(base_view, plan, planned, error), "the ECC planned image did not build: " + error))
		{
			return test.passed();
		}
		neutron::binary::image planned_view;
		if (!test.expect(planned_view.parse(planned.data(), planned.size()) && planned_view.verify(), "the ECC planned image did not verify"))
		{
			return test.passed();
		}
		test.expect(planned_view.head.checksum_algo == neutron::binary::checksum_none, "adding a plan turned checksums on");
		test.expect(planned_view.head.ecc_scheme == neutron::binary::ecc_reed_solomon && planned_view.head.ecc_strength == 4,
					"adding a plan changed the ECC settings");

		neutron::binary::execution_plan read_plan;
		test.expect(neutron::binary::read_execution_plan(planned_view, read_plan), "the ECC planned image has no plan");
		// Replacing an existing plan must not leave two tag 13 records behind
		std::vector<uint8_t> again;
		if (test.expect(neutron::binary::build_image_with_plan(planned_view, plan, again, error), "replacing the plan failed: " + error))
		{
			neutron::binary::image again_view;
			if (test.expect(again_view.parse(again.data(), again.size()) && again_view.verify(), "the replaced-plan image did not verify"))
			{
				std::vector<neutron::binary::metadata_record> records;
				test.expect(neutron::binary::metadata_parse(again_view.metadata(), again_view.head.meta_size, records) &&
							neutron::binary::read_execution_plan(again_view, read_plan),
							"replacing the plan left invalid metadata");
			}
		}

		neutron::native_int8_model model;
		test.expect(model.load(planned.data(), planned.size()), "the ECC planned image did not load natively");
		return test.passed();
	}

	inline bool native_softmax_and_errors()
	{
		context test("native: native_softmax_and_errors");
		const neutron::network net = softmax_network();
		const std::vector<std::vector<float>> samples = {{0.0f, 0.0f}, {0.5f, 0.25f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {-0.5f, 0.75f}};
		neutron::binary::save_options options;
		options.weights_dtype = neutron::binary::dtype::int8;
		std::vector<uint8_t> bytes;
		std::string error;
		if (!test.expect(net.save_bytes_with_plan(bytes, options, samples, &error), "the softmax model did not save with a plan: " + error))
		{
			return test.passed();
		}
		neutron::native_int8_model model;
		if (!test.expect(model.load(bytes.data(), bytes.size()), "the softmax model did not load natively"))
		{
			return test.passed();
		}
		test.expect(model.has_softmax_output(), "the softmax output flag was not loaded");
		test.expect(model.layer_at(model.layer_count() - 1).activation == neutron::helper::activation_type::linear,
					"the output layer was not treated as linear logits");
		using code_type = neutron::int8_model::code_type;
		std::vector<code_type> input(model.input_size());
		std::vector<code_type> codes(model.output_size());
		std::vector<code_type> scratch(model.scratch_size());
		for (const std::vector<float> &sample : samples)
		{
			const std::vector<float> expected = net.forward_pass(sample).outputs;
			const std::vector<float> got = model.forward_pass(sample);
			test.expect_vec_near(got, expected, 0.05f, "softmax probabilities drifted from the float network");
			float sum = 0.0f;
			for (const float value : got) sum += value;
			test.expect_near(sum, 1.0f, 1e-4f, "native softmax probabilities do not sum to one");

			size_t expected_argmax = 0;
			size_t got_argmax = 0;
			for (size_t j = 1; j < expected.size() && j < got.size(); j++)
			{
				if (expected[j] > expected[expected_argmax]) expected_argmax = j;
				if (got[j] > got[got_argmax]) got_argmax = j;
			}
			test.expect(expected_argmax == got_argmax, "native softmax picked a different class");

			model.quantise_input(sample.data(), input.data());
			if (test.expect(model.forward(input.data(), codes.data(), scratch.data()), "the softmax integer forward failed"))
			{
				std::vector<float> logits(codes.size());
				for (size_t j = 0; j < codes.size(); j++) logits[j] = model.dequantise_output(codes[j]);
				neutron::helper::softmax(logits.data(), logits.size(), logits.data());
				test.expect_vec_near(logits, got, 1e-5f, "forward() logits and forward_pass() probabilities disagree");
			}
		}

		// Loading from a file path works too
		temp_file file("native_softmax");
		std::ofstream out(file.name(), std::ios::binary | std::ios::trunc);
		out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
		out.close();
		neutron::native_int8_model from_file;
		test.expect(from_file.load(file.name()), "a planned file did not load natively from disk");

		// A file without a plan is not accepted by native_model
		std::vector<uint8_t> base;
		if (test.expect(net.save_bytes(base, options), "the base softmax image did not save"))
		{
			neutron::native_int8_model unplanned;
			test.expect(!unplanned.load(base.data(), base.size()), "a file with no execution plan loaded natively");
		}

		// A corrupted payload fails the image verification
		if (test.expect(bytes.size() > 64, "the planned image is too small"))
		{
			std::vector<uint8_t> corrupted = bytes;
			neutron::binary::image view;
			if (test.expect(view.parse(bytes.data(), bytes.size()), "the planned image did not parse"))
			{
				neutron::binary::tensor_entry entry;
				if (test.expect(view.find(0, static_cast<uint8_t>(neutron::binary::role::weights), entry), "the planned image has no weights"))
				{
					corrupted[static_cast<size_t>(entry.offset)] ^= 0x01;
					neutron::native_int8_model bad;
					test.expect(!bad.load(corrupted.data(), corrupted.size()), "a corrupted planned image loaded natively");
				}
			}
		}

		// A plan whose tensor checksum does not match the stored tensors is rejected
		{
			neutron::binary::image view;
			if (test.expect(view.parse(bytes.data(), bytes.size()), "the planned image did not parse for mismatch"))
			{
				neutron::binary::execution_plan plan;
				if (test.expect(neutron::binary::read_execution_plan(view, plan), "the planned image has no plan for mismatch"))
				{
					plan.layers[0].weight_crc32 ^= 1u;
					std::vector<uint8_t> mismatched;
					std::string mismatch_error;
					if (test.expect(neutron::binary::build_image_with_plan(view, plan, mismatched, mismatch_error),
									"the mismatched plan image did not build: " + mismatch_error))
					{
						neutron::native_int8_model bad;
						test.expect(!bad.load(mismatched.data(), mismatched.size()), "a plan with a mismatched weight checksum loaded");
					}
				}
			}
		}

		// Float storage has no integer plan; asking for one is a clean failure
		neutron::binary::save_options floating;
		floating.weights_dtype = neutron::binary::dtype::fp32;
		std::vector<uint8_t> unused;
		test.expect(!net.save_bytes_with_plan(unused, floating, samples, &error) && !error.empty(),
					"a floating model unexpectedly built an integer plan");
		return test.passed();
	}

	inline bool native_tests()
	{
		return testman::run_suite("native", {
			{"plan_roundtrip", plan_roundtrip},
			{"plan_metadata_roundtrip", plan_metadata_roundtrip},
			{"plan_preserves_tensors", plan_preserves_tensors},
			{"plan_keeps_ecc_and_replaces_plan", plan_keeps_ecc_and_replaces_plan},
			{"native_models", native_models},
			{"native_softmax_and_errors", native_softmax_and_errors},
		});
	}
}

#endif
