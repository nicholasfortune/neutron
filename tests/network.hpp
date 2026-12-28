#ifndef NETWORK_HPP
#define NETWORK_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "harness.hpp"
#include "binary.hpp"
#include "../neutron.hpp"

namespace network
{
	using testman::context;
	using testman::temp_file;

	inline bool any_nonzero(const std::vector<float> &values)
	{
		for (float value : values)
		{
			if (value != 0.0f)
			{
				return true;
			}
		}
		return false;
	}

	/*
		A small deterministic 2 -> 2 -> 2 network:

		layer 0: weights {1, 2, 2, 1} (neuron-major), biases {3, 1}
		layer 1: weights {3, 2, 1, 3},                biases {2, 3}
	*/
	inline neutron::network fixed_network()
	{
		neutron::network machine({2, 2, 2});

		machine.layers[0].weights = {1.0f, 2.0f, 2.0f, 1.0f};
		machine.layers[0].biases = {3.0f, 1.0f};
		machine.layers[1].weights = {3.0f, 2.0f, 1.0f, 3.0f};
		machine.layers[1].biases = {2.0f, 3.0f};

		return machine;
	}

	inline bool create_network()
	{
		context test("network: create_network");

		/*
			Expected data:
			layers: two layer instances (layers[0] of the size list is the input size, not a layer)

			layer 0: weights: 6, biases: 3, input size: 2, output size: 3
			layer 1: weights: 6, biases: 2, input size: 3, output size: 2
		*/
		neutron::network machine({2, 3, 2});

		if (!test.expect(machine.layers.size() == 2, "the amount of layers is not 2"))
		{
			return test.passed();
		}

		const neutron::network::layer &layer0 = machine.layers[0];
		test.expect(layer0.input_size == 2, "layer 0 input size is not 2");
		test.expect(layer0.output_size == 3, "layer 0 output size is not 3");
		test.expect(layer0.weights.size() == 6, "layer 0 does not have 6 weights");
		test.expect(layer0.biases == std::vector<float>{0.01f, 0.01f, 0.01f}, "layer 0 biases are not initialized to 0.01");
		test.expect(any_nonzero(layer0.weights), "layer 0 weights were not initialized");
		test.expect(layer0.activation == neutron::helper::activation_type::relu, "layer 0 does not default to relu");

		const neutron::network::layer &layer1 = machine.layers[1];
		test.expect(layer1.input_size == 3, "layer 1 input size is not 3");
		test.expect(layer1.output_size == 2, "layer 1 output size is not 2");
		test.expect(layer1.weights.size() == 6, "layer 1 does not have 6 weights");
		test.expect(layer1.biases == std::vector<float>{0.01f, 0.01f}, "layer 1 biases are not initialized to 0.01");
		test.expect(any_nonzero(layer1.weights), "layer 1 weights were not initialized");
		test.expect(layer1.activation == neutron::helper::activation_type::relu, "layer 1 does not default to relu");

		// A size list without at least an input size and one layer produces no layers
		neutron::network too_small({2});
		test.expect(too_small.layers.empty(), "a network created without a layer is not empty");

		// An empty size list produces nothing at all
		neutron::network nothing(std::vector<uint32_t>{});
		test.expect(nothing.layers.empty(), "a network created from an empty size list is not empty");

		return test.passed();
	}

	inline bool save_network()
	{
		context test("network: save_network");
		temp_file file("save_network");

		neutron::network saved = fixed_network();
		saved.save_network(file.name());

		/*
			Two layers means four tensors in the map, in layer order: layer 0's weights, layer 0's
			biases, layer 1's weights and layer 1's biases.
		*/
		const std::vector<uint8_t> bytes = binary::read_file(file.name());
		const binary::v3_header header = binary::read_v3_header(bytes);
		test.expect(header.magic == 0x3355454Eu && header.version == 300, "the file is not a v3 neutron file");
		test.expect(header.map_count == 4, "the map does not have 4 tensors");
		test.expect(header.ecc_scheme == 0, "a plain save wrote an ecc section");

		const std::vector<binary::v3_entry> entries = binary::read_v3_map(bytes);
		if (!test.expect(entries.size() == 4, "the map did not parse 4 entries"))
		{
			return test.passed();
		}

		const uint8_t roles[] = {0, 1, 0, 1};
		const std::vector<float> *expected[] = {&saved.layers[0].weights, &saved.layers[0].biases, &saved.layers[1].weights, &saved.layers[1].biases};
		for (size_t i = 0; i < 4; i++)
		{
			test.expect(entries[i].layer == i / 2 && entries[i].role == roles[i], "the tensor order or role is wrong");
			test.expect(entries[i].type == 0, "a plain save did not use fp32");
			test.expect(entries[i].elements == expected[i]->size(), "the element count is wrong");
			test.expect(binary::v3_floats(bytes, entries[i]) == *expected[i], "the tensor's floats do not match the layer");
		}

		// The architecture metadata: input size and the layer table
		std::vector<uint8_t> payload;
		test.expect(binary::find_v3_metadata(bytes, header, 1, payload) && payload.size() == 4 && binary::le32(payload, 0) == 2, "the input size record is wrong");
		test.expect(binary::find_v3_metadata(bytes, header, 2, payload) && payload.size() == 4 + 2 * 12, "the layer table record is wrong");
		if (payload.size() == 4 + 2 * 12)
		{
			test.expect(binary::le32(payload, 0) == 2, "the layer count is wrong");
			test.expect(binary::le32(payload, 4) == 2 && binary::le32(payload, 8) == 2 && binary::le32(payload, 12) == 0, "layer 0 is wrong in the layer table");
			test.expect(binary::le32(payload, 16) == 2 && binary::le32(payload, 20) == 2 && binary::le32(payload, 24) == 0, "layer 1 is wrong in the layer table");
		}
		// A plain save carries no tier one info
		test.expect(!binary::find_v3_metadata(bytes, header, 3, payload), "a plain save wrote a name record");

		return test.passed();
	}

	inline bool read_network()
	{
		context test("network: read_network");

		/*
			Hand-built with the low level writer so the expectations do not come from save_network():
			2 -> 2 -> 1, relu hidden layer, linear output.
		*/
		{
			temp_file file("read_network");
			std::vector<neutron::binary::tensor_data> tensors(4);
			tensors[0].layer = 0;
			tensors[0].role = 0;
			tensors[0].values = {1.0f, 2.0f, 3.0f, 4.0f};
			tensors[1].layer = 0;
			tensors[1].role = 1;
			tensors[1].values = {0.5f, -0.5f};
			tensors[2].layer = 1;
			tensors[2].role = 0;
			tensors[2].values = {0.25f, -0.25f};
			tensors[3].layer = 1;
			tensors[3].role = 1;
			tensors[3].values = {1.5f};

			const std::vector<neutron::binary::layer_info> layers = {{2, 2, 0}, {2, 1, 1}};
			const std::vector<uint8_t> metadata = neutron::binary::build_metadata(2, layers, neutron::binary::model_info{});
			neutron::binary::save_options options;
			test.expect(neutron::binary::write_image(file.name(), tensors, metadata, options), "write_image failed");

			neutron::network loaded = neutron::network::read_network(file.name());
			if (!test.expect(loaded.layers.size() == 2, "the wrong amount of layers was read back"))
			{
				return test.passed();
			}

			test.expect(loaded.layers[0].weights == std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, "layer 0 weights were not read back");
			test.expect(loaded.layers[0].biases == std::vector<float>{0.5f, -0.5f}, "layer 0 biases were not read back");
			test.expect(loaded.layers[0].input_size == 2 && loaded.layers[0].output_size == 2, "layer 0 dimensions were not restored");
			test.expect(loaded.layers[0].activation == neutron::helper::activation_type::relu, "layer 0 activation was not read back");

			test.expect(loaded.layers[1].weights == std::vector<float>{0.25f, -0.25f}, "layer 1 weights were not read back");
			test.expect(loaded.layers[1].biases == std::vector<float>{1.5f}, "layer 1 biases were not read back");
			test.expect(loaded.layers[1].input_size == 2 && loaded.layers[1].output_size == 1, "layer 1 dimensions were not restored");
			test.expect(loaded.layers[1].activation == neutron::helper::activation_type::linear, "layer 1 activation was not read back");
		}

		// An unknown activation code falls back to relu instead of being taken literally
		{
			temp_file file("read_network_unknown_activation");
			std::vector<neutron::binary::tensor_data> tensors(2);
			tensors[0].layer = 0;
			tensors[0].role = 0;
			tensors[0].values = {1.0f};
			tensors[1].layer = 0;
			tensors[1].role = 1;
			tensors[1].values = {0.5f};
			const std::vector<neutron::binary::layer_info> layers = {{1, 1, 7}};
			const std::vector<uint8_t> metadata = neutron::binary::build_metadata(1, layers, neutron::binary::model_info{});
			neutron::binary::save_options options;
			test.expect(neutron::binary::write_image(file.name(), tensors, metadata, options), "write_image failed for the unknown activation");

			neutron::network loaded = neutron::network::read_network(file.name());
			if (test.expect(loaded.layers.size() == 1, "a file with an unknown activation code did not load"))
			{
				test.expect(loaded.layers[0].activation == neutron::helper::activation_type::relu, "an unknown activation code was not treated as relu");
			}
		}

		// Files that do not describe a network are refused rather than half read
		{
			temp_file file("read_network_no_metadata");
			std::vector<neutron::binary::tensor_data> tensors(1);
			tensors[0].layer = 0;
			tensors[0].role = 0;
			tensors[0].values = {1.0f};
			neutron::binary::save_options options;
			test.expect(neutron::binary::write_image(file.name(), tensors, {}, options), "write_image failed for the metadata free file");
			test.expect(neutron::network::read_network(file.name()).layers.empty(), "a file without architecture metadata was read as a network");
		}
		{
			temp_file file("read_network_not_a_neutron_file");
			binary::write_file(file.name(), {1, 2, 3, 4, 5});
			test.expect(neutron::network::read_network(file.name()).layers.empty(), "a file that is not a neutron file was read as a network");
		}
		{
			char missing[] = "/tmp/neutron_no_such_network_file.neu";
			test.expect(neutron::network::read_network(missing).layers.empty(), "a missing file was read as a network");
		}

		return test.passed();
	}

	inline bool linear_activation()
	{
		context test("network: linear_activation");

		/*
			1 -> 1 network with weight 2 and bias -5, input 1: z = 2*1 - 5 = -3
			relu clamps that to 0, linear keeps -3.
		*/
		neutron::network machine({1, 1});
		machine.layers[0].weights = {2.0f};
		machine.layers[0].biases = {-5.0f};

		test.expect_vec_near(machine.forward_pass({1.0f}).outputs, {0.0f}, 0.01f, "relu did not clamp a negative pre-activation");

		machine.layers[0].activation = neutron::helper::activation_type::linear;
		test.expect_vec_near(machine.forward_pass({1.0f}).outputs, {-3.0f}, 0.01f, "linear output was clamped");

		/*
			Backpropagation must not gate a linear output either. Same shape, weight 1, bias 0,
			input -1, target 1: z = a = -1
				relu:   delta = (0 - 1) * relu'(-1) = 0      -> no gradients at all
				linear: delta = (-1 - 1) * 1 = -2           -> dW = -2 * -1 = 2, dB = -2
		*/
		neutron::network gated({1, 1});
		gated.layers[0].weights = {1.0f};
		gated.layers[0].biases = {0.0f};
		neutron::network::output gated_output = gated.forward_pass({-1.0f});
		neutron::network::backprop_gradients gated_gradients = gated.backpropagation(gated_output, {1.0f});
		test.expect_vec_near(gated_gradients.weights[0], {0.0f}, 0.01f, "relu let the error through a clipped output");
		test.expect_vec_near(gated_gradients.biases[0], {0.0f}, 0.01f, "relu let the error through a clipped output's bias");

		neutron::network open({1, 1});
		open.layers[0].weights = {1.0f};
		open.layers[0].biases = {0.0f};
		open.layers[0].activation = neutron::helper::activation_type::linear;
		neutron::network::output open_output = open.forward_pass({-1.0f});
		neutron::network::backprop_gradients open_gradients = open.backpropagation(open_output, {1.0f});
		test.expect_vec_near(open_gradients.weights[0], {2.0f}, 0.01f, "the linear output weight gradient is wrong");
		test.expect_vec_near(open_gradients.biases[0], {-2.0f}, 0.01f, "the linear output bias gradient is wrong");

		return test.passed();
	}

	inline bool activation_roundtrip()
	{
		context test("network: activation_roundtrip");
		temp_file file("activation_roundtrip");

		/*
			2 -> 2 -> 1 network, relu hidden layer and a linear output layer, weights chosen to
			produce a negative output: layer 0 gives {0, 1}, layer 1 gives 3*0 + 2*1 - 5 = -3.
		*/
		neutron::network saved({2, 2, 1});
		saved.layers[0].weights = {0.0f, 0.0f, 0.0f, 1.0f}; // neuron 0 -> 0, neuron 1 -> input 1
		saved.layers[0].biases = {0.0f, 0.0f};
		saved.layers[1].weights = {3.0f, 2.0f};
		saved.layers[1].biases = {-5.0f};
		saved.layers[1].activation = neutron::helper::activation_type::linear;

		test.expect_vec_near(saved.forward_pass({1.0f, 1.0f}).outputs, {-3.0f}, 0.01f, "the untrained network does not produce the expected negative output");

		saved.save_network(file.name());
		neutron::network loaded = neutron::network::read_network(file.name());

		if (!test.expect(loaded.layers.size() == 2, "the wrong amount of layers was read back"))
		{
			return test.passed();
		}

		test.expect(loaded.layers[0].activation == neutron::helper::activation_type::relu, "the hidden layer's activation did not survive the roundtrip");
		test.expect(loaded.layers[1].activation == neutron::helper::activation_type::linear, "the output layer's activation did not survive the roundtrip");
		test.expect_vec_near(loaded.forward_pass({1.0f, 1.0f}).outputs, {-3.0f}, 0.01f, "the loaded network does not predict the same negative output");

		return test.passed();
	}

	inline bool save_read_roundtrip()
	{
		context test("network: save_read_roundtrip");
		temp_file file("roundtrip");

		neutron::network saved = fixed_network();
		saved.save_network(file.name());
		neutron::network loaded = neutron::network::read_network(file.name());

		if (!test.expect(loaded.layers.size() == saved.layers.size(), "the amount of layers did not survive the roundtrip"))
		{
			return test.passed();
		}

		for (size_t i = 0; i < saved.layers.size(); i++)
		{
			const std::string layer = "layer " + std::to_string(i);
			test.expect(loaded.layers[i].weights == saved.layers[i].weights, layer + " weights did not survive the roundtrip");
			test.expect(loaded.layers[i].biases == saved.layers[i].biases, layer + " biases did not survive the roundtrip");
			test.expect(loaded.layers[i].input_size == saved.layers[i].input_size, layer + " input size did not survive the roundtrip");
			test.expect(loaded.layers[i].output_size == saved.layers[i].output_size, layer + " output size did not survive the roundtrip");
		}

		return test.passed();
	}

	inline bool save_bytes_roundtrip()
	{
		context test("network: save_bytes_roundtrip");

		// save_bytes() and from_bytes() are the file-free pair for targets without file I/O; they
		// must produce the same networks as save_network() and read_network()
		neutron::network saved = fixed_network();

		neutron::binary::save_options plain;
		std::vector<uint8_t> plain_bytes;
		if (!test.expect(saved.save_bytes(plain_bytes), "save_bytes failed on a plain image"))
		{
			return test.passed();
		}
		neutron::network from_memory = neutron::network::from_bytes(plain_bytes.data(), plain_bytes.size());
		test.expect(from_memory.layers.size() == saved.layers.size(), "the layer count did not survive save_bytes/from_bytes");
		for (size_t i = 0; i < saved.layers.size() && i < from_memory.layers.size(); i++)
		{
			const std::string layer = "layer " + std::to_string(i);
			test.expect(from_memory.layers[i].weights == saved.layers[i].weights, layer + " weights did not survive save_bytes/from_bytes");
			test.expect(from_memory.layers[i].biases == saved.layers[i].biases, layer + " biases did not survive save_bytes/from_bytes");
			test.expect(from_memory.layers[i].input_size == saved.layers[i].input_size, layer + " input size did not survive save_bytes/from_bytes");
			test.expect(from_memory.layers[i].output_size == saved.layers[i].output_size, layer + " output size did not survive save_bytes/from_bytes");
		}

		// With options: quantised weights, checksums and error correction
		neutron::binary::save_options options;
		options.weights_dtype = neutron::binary::dtype::int8;
		options.ecc_strength = 4;
		options.info.name = "bytes";
		std::vector<uint8_t> fancy;
		test.expect(saved.save_bytes(fancy, options), "save_bytes failed with options");
		neutron::binary::image view;
		test.expect(view.parse(fancy.data(), fancy.size()), "the options image does not parse");
		test.expect(view.head.ecc_scheme == neutron::binary::ecc_reed_solomon && view.head.ecc_strength == 4, "the ecc parity is missing from the byte image");
		test.expect(view.head.meta_size > 0, "the metadata is missing from the byte image");

		temp_file file("bytes_roundtrip");
		saved.save_network(file.name(), options);
		neutron::network from_file = neutron::network::read_network(file.name());
		neutron::network fancy_memory = neutron::network::from_bytes(fancy.data(), fancy.size());
		test.expect(fancy_memory.layers.size() == from_file.layers.size(), "the file and byte images disagree on the layer count");
		for (size_t i = 0; i < from_file.layers.size() && i < fancy_memory.layers.size(); i++)
		{
			test.expect(fancy_memory.layers[i].weights == from_file.layers[i].weights, "the file and byte images disagree on the weights");
			test.expect(fancy_memory.layers[i].biases == from_file.layers[i].biases, "the file and byte images disagree on the biases");
		}

		// Rubbish is refused instead of being read as a network
		test.expect(neutron::network::from_bytes(plain_bytes.data(), 8).layers.empty(), "a truncated image was accepted");
		test.expect(neutron::network::from_bytes(nullptr, 0).layers.empty(), "an empty image was accepted");

		return test.passed();
	}

	inline bool single_layer_roundtrip()
	{
		context test("network: single_layer_roundtrip");
		temp_file file("single_layer");

		// A two entry size list is just an input size and a single hidden layer
		neutron::network saved({2, 3});
		if (!test.expect(saved.layers.size() == 1, "network({2, 3}) does not have exactly one layer"))
		{
			return test.passed();
		}

		saved.save_network(file.name());
		neutron::network loaded = neutron::network::read_network(file.name());

		if (!test.expect(loaded.layers.size() == 1, "a single layer network did not survive the roundtrip"))
		{
			return test.passed();
		}

		test.expect(loaded.layers[0].weights == saved.layers[0].weights, "weights did not survive the roundtrip");
		test.expect(loaded.layers[0].biases == saved.layers[0].biases, "biases did not survive the roundtrip");
		test.expect(loaded.layers[0].input_size == 2, "input size was not restored");
		test.expect(loaded.layers[0].output_size == 3, "output size was not restored");

		return test.passed();
	}

	inline bool forward_pass()
	{
		context test("network: forward_pass");

		/*
			Test network (fixed_network): ReLU, inputs 2 and 4

			layer 0:
				neuron 0: 3 + 1*2 + 2*4 = 13
				neuron 1: 1 + 2*2 + 1*4 = 9
			layer 1:
				neuron 0: 2 + 3*13 + 2*9 = 59
				neuron 1: 3 + 1*13 + 3*9 = 43

			Outputs: 59.0, 43.0
		*/
		neutron::network machine = fixed_network();
		neutron::network::output results = machine.forward_pass({2.0f, 4.0f});

		test.expect_vec_near(results.outputs, {59.0f, 43.0f}, 0.01f, "outputs are wrong");
		test.expect_vec_near(results.inputs, {2.0f, 4.0f}, 0.01f, "the inputs were not kept on the output");
		test.expect_vec_near(results.pre_activations, {13.0f, 9.0f, 59.0f, 43.0f}, 0.01f, "pre-activations are wrong");
		test.expect_vec_near(results.activations, {13.0f, 9.0f, 59.0f, 43.0f}, 0.01f, "activations are wrong");

		/*
			ReLU must clip negative values. 1 -> 2 -> 1 network, input 1:
				layer 0: neuron 0: -1*1 = -1, neuron 1: 2*1 = 2
				layer 1: neuron 0: 1 + 1*0 + 1*2 = 3
		*/
		neutron::network clipping({1, 2, 1});
		clipping.layers[0].weights = {-1.0f, 2.0f};
		clipping.layers[0].biases = {0.0f, 0.0f};
		clipping.layers[1].weights = {1.0f, 1.0f};
		clipping.layers[1].biases = {1.0f};
		neutron::network::output clipped = clipping.forward_pass({1.0f});

		test.expect_vec_near(clipped.pre_activations, {-1.0f, 2.0f, 3.0f}, 0.01f, "clipping pre-activations are wrong");
		test.expect_vec_near(clipped.activations, {0.0f, 2.0f, 3.0f}, 0.01f, "ReLU did not clip a negative pre-activation to zero");
		test.expect_vec_near(clipped.outputs, {3.0f}, 0.01f, "clipping outputs are wrong");

		// The wrong amount of inputs is refused
		neutron::network::output mismatched = machine.forward_pass({1.0f});
		test.expect(mismatched.outputs.empty(), "a wrong amount of inputs still produced outputs");
		test.expect(mismatched.activations.empty() && mismatched.pre_activations.empty(), "a wrong amount of inputs still produced activations");

		// A network without layers is refused
		neutron::network empty;
		test.expect(empty.forward_pass({1.0f, 2.0f}).outputs.empty(), "a network without layers still produced outputs");

		return test.passed();
	}

	inline bool backpropagation()
	{
		context test("network: backpropagation");

		neutron::network machine = fixed_network();
		neutron::network::output results = machine.forward_pass({2.0f, 4.0f});
		const std::vector<float> target = {59.0f, 43.0f};

		// An output with no activations is refused
		neutron::network::backprop_gradients no_activations = machine.backpropagation(neutron::network::output{}, target);
		test.expect(no_activations.weights.empty() && no_activations.biases.empty(), "an output with no activations was not refused");

		// An output with no pre-activations is refused
		neutron::network::output missing_pre_activations = results;
		missing_pre_activations.pre_activations.clear();
		neutron::network::backprop_gradients no_pre_activations = machine.backpropagation(missing_pre_activations, target);
		test.expect(no_pre_activations.weights.empty() && no_pre_activations.biases.empty(), "an output with no pre-activations was not refused");

		// A target that does not match the output size is refused
		neutron::network::backprop_gradients wrong_target = machine.backpropagation(results, {1.0f});
		test.expect(wrong_target.weights.empty() && wrong_target.biases.empty(), "a target output of the wrong size was not refused");

		// Activations that do not match the network are refused
		neutron::network::output short_activations = results;
		short_activations.activations.pop_back();
		neutron::network::backprop_gradients bad_activations = machine.backpropagation(short_activations, target);
		test.expect(bad_activations.weights.empty() && bad_activations.biases.empty(), "an activations array that does not match the network was not refused");

		// Pre-activations that do not match the network are refused
		neutron::network::output short_pre_activations = results;
		short_pre_activations.pre_activations.pop_back();
		neutron::network::backprop_gradients bad_pre_activations = machine.backpropagation(short_pre_activations, target);
		test.expect(bad_pre_activations.weights.empty() && bad_pre_activations.biases.empty(), "a pre-activations array that does not match the network was not refused");

		// A network without layers is refused
		neutron::network empty;
		neutron::network::backprop_gradients no_layers = empty.backpropagation(results, target);
		test.expect(no_layers.weights.empty() && no_layers.biases.empty(), "a network without layers was not refused");

		/*
			Fixed network (2 -> 2 -> 2), inputs {2, 4}, target {49, 33}:

				z0 = a0 = {13, 9},  z1 = a1 = {59, 43}  (see forward_pass)

				delta1 = (a1 - target) * relu'(z1) = {59-49, 43-33} * {1, 1} = {10, 10}
				db1    = delta1 = {10, 10}
				dW1    = delta1 (x) a0 = [10*13, 10*9, 10*13, 10*9] = {130, 90, 130, 90}

				W1     = [3, 2
				          1, 3]
				delta0 = (W1^T . delta1) * relu'(z0) = {3*10 + 1*10, 2*10 + 3*10} * {1, 1} = {40, 50}
				db0    = delta0 = {40, 50}
				dW0    = delta0 (x) inputs = [40*2, 40*4, 50*2, 50*4] = {80, 160, 100, 200}
		*/
		neutron::network::backprop_gradients gradients = machine.backpropagation(results, {49.0f, 33.0f});
		if (!test.expect(gradients.weights.size() == 2 && gradients.biases.size() == 2, "the gradients do not have one entry per layer"))
		{
			return test.passed();
		}
		test.expect_vec_near(gradients.biases[0], {40.0f, 50.0f}, 0.01f, "layer 0 bias gradients are wrong");
		test.expect_vec_near(gradients.weights[0], {80.0f, 160.0f, 100.0f, 200.0f}, 0.01f, "layer 0 weight gradients are wrong");
		test.expect_vec_near(gradients.biases[1], {10.0f, 10.0f}, 0.01f, "layer 1 bias gradients are wrong");
		test.expect_vec_near(gradients.weights[1], {130.0f, 90.0f, 130.0f, 90.0f}, 0.01f, "layer 1 weight gradients are wrong");

		// Predicting the target exactly leaves nothing to correct
		neutron::network::backprop_gradients no_error = machine.backpropagation(results, target);
		if (test.expect(no_error.weights.size() == 2 && no_error.biases.size() == 2, "the gradients do not have one entry per layer"))
		{
			for (const std::vector<float> &gradient : no_error.weights)
			{
				test.expect_vec_near(gradient, std::vector<float>(gradient.size(), 0.0f), 0.01f, "a perfect prediction still produced weight gradients");
			}
			for (const std::vector<float> &gradient : no_error.biases)
			{
				test.expect_vec_near(gradient, std::vector<float>(gradient.size(), 0.0f), 0.01f, "a perfect prediction still produced bias gradients");
			}
		}

		/*
			ReLU clipping gates the error. 1 -> 2 -> 1 network, input 1, target 5:
				z0 = {-1, 2}, a0 = {0, 2}, z1 = a1 = {3}

				delta1 = (3 - 5) * relu'(3) = -2
				db1 = {-2}, dW1 = -2 (x) {0, 2} = {0, -4}

				delta0 = (W1^T . -2) * relu'(z0) = {-2, -2} * {0, 1} = {0, -2}
				db0 = {0, -2}, dW0 = {0, -2} (x) {1} = {0, -2}
		*/
		neutron::network clipping({1, 2, 1});
		clipping.layers[0].weights = {-1.0f, 2.0f};
		clipping.layers[0].biases = {0.0f, 0.0f};
		clipping.layers[1].weights = {1.0f, 1.0f};
		clipping.layers[1].biases = {1.0f};
		neutron::network::output clipped = clipping.forward_pass({1.0f});
		neutron::network::backprop_gradients clipped_gradients = clipping.backpropagation(clipped, {5.0f});

		if (!test.expect(clipped_gradients.weights.size() == 2 && clipped_gradients.biases.size() == 2, "the gradients do not have one entry per layer"))
		{
			return test.passed();
		}
		test.expect_vec_near(clipped_gradients.biases[0], {0.0f, -2.0f}, 0.01f, "the clipped neuron's error still reached layer 0's biases");
		test.expect_vec_near(clipped_gradients.weights[0], {0.0f, -2.0f}, 0.01f, "layer 0 weight gradients are wrong for a clipped network");
		test.expect_vec_near(clipped_gradients.biases[1], {-2.0f}, 0.01f, "layer 1 bias gradients are wrong for a clipped network");
		test.expect_vec_near(clipped_gradients.weights[1], {0.0f, -4.0f}, 0.01f, "layer 1 weight gradients are wrong for a clipped network");

		// A single layer network has no hidden layers to walk back through
		neutron::network single({2, 2});
		single.layers[0].weights = {1.0f, 2.0f, 3.0f, 4.0f};
		single.layers[0].biases = {0.5f, -0.5f};
		neutron::network::output single_output = single.forward_pass({1.0f, 2.0f}); // outputs {5.5, 10.5}
		neutron::network::backprop_gradients single_gradients = single.backpropagation(single_output, {1.0f, 1.0f});

		if (!test.expect(single_gradients.weights.size() == 1 && single_gradients.biases.size() == 1, "a single layer network did not get exactly one gradient entry"))
		{
			return test.passed();
		}
		test.expect_vec_near(single_gradients.biases[0], {4.5f, 9.5f}, 0.01f, "single layer bias gradients are wrong");
		test.expect_vec_near(single_gradients.weights[0], {4.5f, 9.0f, 9.5f, 19.0f}, 0.01f, "single layer weight gradients are wrong");

		// A layer whose weights do not match its dimensions is refused
		neutron::network malformed = fixed_network();
		malformed.layers[0].weights.pop_back();
		neutron::network::backprop_gradients malformed_gradients = malformed.backpropagation(results, target);
		test.expect(malformed_gradients.weights.empty() && malformed_gradients.biases.empty(), "a layer with the wrong amount of weights was not refused");

		return test.passed();
	}

	inline bool apply_gradients()
	{
		context test("network: apply_gradients");

		/*
			fixed_network with inputs {2, 4} and target {49, 33} produces the gradients
			dW0 = {80, 160, 100, 200}, dB0 = {40, 50}, dW1 = {130, 90, 130, 90}, dB1 = {10, 10}.

			With a learning rate of 0.01:
				w0: {1 - 0.8, 2 - 1.6, 2 - 1.0, 1 - 2.0}    = {0.2, 0.4, 1.0, -1.0}
				b0: {3 - 0.4, 1 - 0.5}                      = {2.6, 0.5}
				w1: {3 - 1.3, 2 - 0.9, 1 - 1.3, 3 - 0.9}    = {1.7, 1.1, -0.3, 2.1}
				b1: {2 - 0.1, 3 - 0.1}                      = {1.9, 2.9}
		*/
		neutron::network machine = fixed_network();
		neutron::network::output results = machine.forward_pass({2.0f, 4.0f});
		neutron::network::backprop_gradients gradients = machine.backpropagation(results, {49.0f, 33.0f});

		// A learning rate of zero must not move anything
		machine.apply_gradients(gradients, 0.0f);
		test.expect(machine.layers[0].weights == fixed_network().layers[0].weights, "a learning rate of zero changed layer 0's weights");
		test.expect(machine.layers[1].biases == fixed_network().layers[1].biases, "a learning rate of zero changed layer 1's biases");

		machine.apply_gradients(gradients, 0.01f);
		test.expect_vec_near(machine.layers[0].weights, {0.2f, 0.4f, 1.0f, -1.0f}, 1e-3f, "layer 0 weights were nudged by the wrong amount");
		test.expect_vec_near(machine.layers[0].biases, {2.6f, 0.5f}, 1e-3f, "layer 0 biases were nudged by the wrong amount");
		test.expect_vec_near(machine.layers[1].weights, {1.7f, 1.1f, -0.3f, 2.1f}, 1e-3f, "layer 1 weights were nudged by the wrong amount");
		test.expect_vec_near(machine.layers[1].biases, {1.9f, 2.9f}, 1e-3f, "layer 1 biases were nudged by the wrong amount");

		// A gradient that does not fit the network is refused whole, never half applied
		neutron::network untouched = fixed_network();
		neutron::network::backprop_gradients missing_layer = gradients;
		missing_layer.weights.pop_back();
		untouched.apply_gradients(missing_layer, 0.01f);
		test.expect(untouched.layers[0].weights == fixed_network().layers[0].weights, "a gradient with a missing layer still changed layer 0");

		neutron::network::backprop_gradients short_weights = gradients;
		short_weights.weights[1].pop_back();
		untouched.apply_gradients(short_weights, 0.01f);
		test.expect(untouched.layers[0].weights == fixed_network().layers[0].weights, "a gradient with the wrong shape was half applied to layer 0");
		test.expect(untouched.layers[1].weights == fixed_network().layers[1].weights, "a gradient with the wrong shape was half applied to layer 1");

		return test.passed();
	}

	inline bool train_step()
	{
		context test("network: train_step");

		/*
			fixed_network with inputs {2, 4} predicts {59, 43} and the target is {49, 33}:
				loss = mean(loss_function(59, 49), loss_function(43, 33)) = mean(50, 50) = 50
			The weights after the step are the same ones as the apply_gradients test above.
		*/
		neutron::network machine = fixed_network();
		float loss = machine.train_step({2.0f, 4.0f}, {49.0f, 33.0f}, 0.01f);

		test.expect_near(loss, 50.0f, 1e-3f, "the reported loss is not the mean loss of the prediction");
		test.expect_vec_near(machine.layers[0].weights, {0.2f, 0.4f, 1.0f, -1.0f}, 1e-3f, "layer 0 weights were not stepped correctly");
		test.expect_vec_near(machine.layers[0].biases, {2.6f, 0.5f}, 1e-3f, "layer 0 biases were not stepped correctly");
		test.expect_vec_near(machine.layers[1].weights, {1.7f, 1.1f, -0.3f, 2.1f}, 1e-3f, "layer 1 weights were not stepped correctly");
		test.expect_vec_near(machine.layers[1].biases, {1.9f, 2.9f}, 1e-3f, "layer 1 biases were not stepped correctly");

		// A learning rate of zero reports the loss but leaves the network alone
		neutron::network repeated = fixed_network();
		test.expect_near(repeated.train_step({2.0f, 4.0f}, {49.0f, 33.0f}, 0.0f), 50.0f, 1e-3f, "a step with a learning rate of zero reported the wrong loss");
		test.expect(repeated.layers[0].weights == fixed_network().layers[0].weights, "a step with a learning rate of zero changed layer 0's weights");

		// A refused step reports -1.0f and leaves the network alone
		neutron::network refused = fixed_network();
		test.expect_near(refused.train_step({1.0f}, {49.0f, 33.0f}, 0.01f), -1.0f, 1e-3f, "a step with the wrong amount of inputs did not report -1.0");
		test.expect(refused.layers[0].weights == fixed_network().layers[0].weights, "a step with the wrong amount of inputs changed layer 0's weights");
		test.expect_near(refused.train_step({2.0f, 4.0f}, {1.0f}, 0.01f), -1.0f, 1e-3f, "a step with the wrong amount of targets did not report -1.0");
		test.expect(refused.layers[0].weights == fixed_network().layers[0].weights, "a step with the wrong amount of targets changed layer 0's weights");

		return test.passed();
	}

	inline bool seeded_construction()
	{
		context test("network: seeded_construction");

		// The same seed must build the exact same starting network
		neutron::network a({2, 4, 1}, 36u);
		neutron::network b({2, 4, 1}, 36u);
		neutron::network different({2, 4, 1}, 37u);

		if (!test.expect(a.layers.size() == b.layers.size() && a.layers.size() == 2, "the seeded networks do not have the same amount of layers"))
		{
			return test.passed();
		}

		for (size_t i = 0; i < a.layers.size(); i++)
		{
			const std::string layer = "layer " + std::to_string(i);
			test.expect(a.layers[i].weights == b.layers[i].weights, layer + " weights are not reproducible from the seed");
			test.expect(a.layers[i].biases == b.layers[i].biases, layer + " biases are not reproducible from the seed");
		}

		test.expect(a.layers[0].weights != different.layers[0].weights, "a different seed produced the same weights");

		// The unseeded constructor still builds a usable network
		neutron::network random({2, 4, 1});
		test.expect(random.layers.size() == 2 && random.layers[0].weights.size() == 8, "the unseeded constructor did not build the network");

		return test.passed();
	}

	inline bool train_xor()
	{
		context test("network: train_xor");

		/*
			Trains a 2 -> 4 -> 1 network on XOR with plain SGD. Seed 36 converges in about 170
			epochs; the budget below leaves a wide margin. A fixed seed keeps this deterministic,
			and the trajectory is identical at -O0, -O2 and -O3 on this compiler.
		*/
		neutron::network machine({2, 4, 1}, 36u);

		const std::vector<std::vector<float>> inputs = {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
		const std::vector<std::vector<float>> targets = {{0.0f}, {1.0f}, {1.0f}, {0.0f}};

		float loss = 0.0f;
		bool converged = false;
		for (uint32_t epoch = 0; epoch < 1000 && !converged; epoch++)
		{
			loss = 0.0f;
			for (size_t s = 0; s < inputs.size(); s++)
			{
				loss += machine.train_step(inputs[s], targets[s], 0.05f);
			}
			converged = loss < 1e-5f;
		}

		if (!test.expect(converged, "XOR did not converge within 1000 epochs (last total loss " + std::to_string(loss) + ")"))
		{
			return test.passed();
		}

		for (size_t s = 0; s < inputs.size(); s++)
		{
			neutron::network::output result = machine.forward_pass(inputs[s]);
			test.expect_near(result.outputs[0], targets[s][0], 0.02f, "sample " + std::to_string(s) + " is not predicted correctly after training");
		}

		return test.passed();
	}

	inline bool save_options()
	{
		context test("network: save_options");

		/*
			2 -> 2 -> 2 with known weights: layer 0 {1, 2, 2, 1}, biases {3, 1}, layer 1 {3, 2, 1, 3}, biases {2, 3}
			inputs {2, 4} predict {59, 43}.
		*/
		neutron::network reference = fixed_network();

		// 16 bit floats keep the prediction within a fraction of a percent
		{
			temp_file file("save_options_fp16");
			neutron::binary::save_options options;
			options.weights_dtype = neutron::binary::dtype::fp16;
			options.biases_dtype = neutron::binary::dtype::fp16;
			reference.save_network(file.name(), options);

			const std::vector<uint8_t> bytes = binary::read_file(file.name());
			const std::vector<binary::v3_entry> entries = binary::read_v3_map(bytes);
			test.expect(entries.size() == 4 && entries[0].type == 1 && entries[1].type == 1, "the fp16 save did not write fp16 entries");

			neutron::network loaded = neutron::network::read_network(file.name());
			test.expect_vec_near(loaded.forward_pass({2.0f, 4.0f}).outputs, {59.0f, 43.0f}, 0.5f, "an fp16 model predicts badly");

			temp_file fp32_file("save_options_fp32");
			reference.save_network(fp32_file.name());
			test.expect(bytes.size() < binary::read_file(fp32_file.name()).size(), "fp16 did not shrink the file");
		}

		// 8 bit weights still get close, and the file shrinks a lot
		{
			temp_file file("save_options_int8");
			neutron::binary::save_options options;
			options.weights_dtype = neutron::binary::dtype::int8;
			options.biases_dtype = neutron::binary::dtype::fp16;
			reference.save_network(file.name(), options);

			const std::vector<uint8_t> bytes = binary::read_file(file.name());
			const std::vector<binary::v3_entry> entries = binary::read_v3_map(bytes);
			test.expect(entries.size() == 4 && entries[0].type == 3 && entries[1].type == 1, "the int8 save did not write int8 weights and fp16 biases");

			neutron::network loaded = neutron::network::read_network(file.name());
			test.expect_vec_near(loaded.forward_pass({2.0f, 4.0f}).outputs, {59.0f, 43.0f}, 3.0f, "an int8 model predicts badly");
			test.expect(loaded.layers[0].weights.size() == 4 && loaded.layers[0].biases.size() == 2, "the quantised model lost its shape");
		}

		// Weight dtype only: biases stay fp32, which keeps the outputs close to the fp32 model
		{
			temp_file file("save_options_weights_only");
			neutron::binary::save_options options;
			options.weights_dtype = neutron::binary::dtype::int8;
			reference.save_network(file.name(), options);

			const std::vector<uint8_t> bytes = binary::read_file(file.name());
			const std::vector<binary::v3_entry> entries = binary::read_v3_map(bytes);
			test.expect(entries.size() == 4 && entries[0].type == 3 && entries[1].type == 0, "the weights are not int8 or the biases are not fp32");
			test.expect(entries[2].type == 3 && entries[3].type == 0, "the second layer's dtypes are wrong");

			neutron::network loaded = neutron::network::read_network(file.name());
			test.expect_vec_near(loaded.forward_pass({2.0f, 4.0f}).outputs, {59.0f, 43.0f}, 0.2f, "int8 weights with fp32 biases drifted too far");
		}

		// 4 bit weights: coarser, same shape
		{
			temp_file file("save_options_int4");
			neutron::binary::save_options options;
			options.weights_dtype = neutron::binary::dtype::int4;
			reference.save_network(file.name(), options);

			const std::vector<uint8_t> bytes = binary::read_file(file.name());
			const std::vector<binary::v3_entry> entries = binary::read_v3_map(bytes);
			test.expect(entries.size() == 4 && entries[0].type == 5, "the int4 save did not write int4 weights");
			test.expect(entries[0].size == 4 && entries[2].size == 4, "the int4 tensors are not padded to 4 bytes");

			neutron::network loaded = neutron::network::read_network(file.name());
			test.expect(loaded.layers[0].weights.size() == 4, "the int4 model lost its shape");
			test.expect_vec_near(loaded.forward_pass({2.0f, 4.0f}).outputs, {59.0f, 43.0f}, 8.0f, "an int4 model predicts badly");
		}

		// An ecc protected model loads and its weights can be repaired
		{
			temp_file file("save_options_ecc");
			neutron::binary::save_options options;
			options.ecc_strength = 16;
			reference.save_network(file.name(), options);

			const std::vector<uint8_t> good = binary::read_file(file.name());
			const binary::v3_header header = binary::read_v3_header(good);
			test.expect(header.ecc_scheme == 1 && header.ecc_strength == 16, "the ecc header fields are not set");

			std::vector<uint8_t> bad = good;
			bad[200] ^= 0x5A;
			uint32_t corrected = 0;
			test.expect(neutron::binary::repair_bytes(bad, corrected) && bad == good && corrected == 1, "a corrupted byte was not repaired");

			neutron::network loaded = neutron::network::read_network(file.name());
			test.expect_vec_near(loaded.forward_pass({2.0f, 4.0f}).outputs, {59.0f, 43.0f}, 0.01f, "the ecc protected model predicts badly");
		}

		return test.passed();
	}

	inline bool model_info_roundtrip()
	{
		context test("network: model_info_roundtrip");
		temp_file file("model_info_roundtrip");

		neutron::network machine = fixed_network();
		neutron::binary::save_options options;
		options.info.name = "fixed";
		options.info.description = "the test network";
		options.info.license = "GPL-3.0";
		options.info.producer = "neutron tests";
		options.info.created = 1700000000ull;
		options.info.has_training = true;
		options.info.training.seed = 7;
		options.info.training.epochs = 500;
		options.info.training.learning_rate = 0.01f;
		options.info.training.final_loss = 0.5f;
		options.info.training.samples = 4;
		machine.save_network(file.name(), options);

		neutron::binary::model_info read_back;
		test.expect(neutron::binary::read_model_info(file.name(), read_back), "read_model_info failed");
		test.expect(read_back.name == "fixed", "the name did not survive");
		test.expect(read_back.description == "the test network", "the description did not survive");
		test.expect(read_back.license == "GPL-3.0", "the license did not survive");
		test.expect(read_back.producer == "neutron tests", "the producer did not survive");
		test.expect(read_back.created == 1700000000ull, "the created time did not survive");
		test.expect(read_back.has_training, "the training record did not survive");
		test.expect(read_back.training.seed == 7 && read_back.training.epochs == 500 && read_back.training.samples == 4, "the training numbers did not survive");
		test.expect_near(read_back.training.learning_rate, 0.01f, 1e-6f, "the learning rate did not survive");
		test.expect_near(read_back.training.final_loss, 0.5f, 1e-6f, "the final loss did not survive");

		// The weights still round trip with metadata present
		neutron::network loaded = neutron::network::read_network(file.name());
		test.expect_vec_near(loaded.forward_pass({2.0f, 4.0f}).outputs, {59.0f, 43.0f}, 0.01f, "the described model does not predict the same");

		return test.passed();
	}

	inline bool train_workspace_reuse()
	{
		context test("network: train_workspace_reuse");

		// The workspace path must train exactly like the plain call, and a reused output buffer must
		// predict exactly like the returned one.
		neutron::network plain = fixed_network();
		neutron::network buffered = fixed_network();
		neutron::network::train_workspace workspace;

		for (int step = 0; step < 25; step++)
		{
			const float plain_loss = plain.train_step({2.0f, 4.0f}, {49.0f, 33.0f}, 0.01f);
			const float workspace_loss = buffered.train_step({2.0f, 4.0f}, {49.0f, 33.0f}, 0.01f, workspace);
			test.expect(plain_loss == workspace_loss, "the workspace train_step reported a different loss");
		}
		test.expect(plain.layers[0].weights == buffered.layers[0].weights, "the workspace train_step trained to different weights");
		test.expect(plain.layers[1].biases == buffered.layers[1].biases, "the workspace train_step trained to different biases");

		// Feeding an existing output buffer: the second call must overwrite it in place
		neutron::network::output buffer;
		test.expect(buffered.forward_pass({2.0f, 4.0f}, buffer), "the buffer forward_pass failed");
		const std::vector<float> first = buffer.outputs;
		test.expect(buffered.forward_pass({1.0f, 1.0f}, buffer), "the buffer forward_pass failed on the second call");
		test.expect(buffer.outputs != first, "the buffer forward_pass did not overwrite its output");
		test.expect(buffer.outputs == buffered.forward_pass({1.0f, 1.0f}).outputs, "the buffer forward_pass disagrees with the returning one");
		test.expect(buffer.inputs == std::vector<float>({1.0f, 1.0f}), "the buffer forward_pass did not record its inputs");
		test.expect(buffer.activations.size() == 4 && buffer.pre_activations.size() == 4, "the buffer forward_pass has the wrong activation count");

		// A wrong input count is refused
		test.expect(!buffered.forward_pass({1.0f}, buffer), "a wrong input count was accepted by the buffer forward_pass");

		return test.passed();
	}

	inline bool speed()
	{
		context test("network: speed");

		/*
			Reports what one inference and one training step cost on a 16-64-64-4 network. This is a
			measurement rather than a threshold, so it only fails if the loop goes wrong.
		*/
		neutron::network machine({16, 64, 64, 4}, 3u);
		const std::vector<float> input(16, 0.5f);
		const std::vector<float> target(4, 0.25f);

		const int inference_runs = 20000;
		const int training_runs = 5000;

		float sink = 0.0f;
		const auto inference_start = std::chrono::steady_clock::now();
		for (int i = 0; i < inference_runs; i++)
		{
			neutron::network::output result = machine.forward_pass(input);
			sink += result.outputs[0];
		}
		const auto inference_end = std::chrono::steady_clock::now();

		float loss = 0.0f;
		const auto training_start = std::chrono::steady_clock::now();
		for (int i = 0; i < training_runs; i++)
		{
			loss += machine.train_step(input, target, 0.001f);
		}
		const auto training_end = std::chrono::steady_clock::now();

		neutron::network::train_workspace workspace;
		const auto workspace_start = std::chrono::steady_clock::now();
		for (int i = 0; i < training_runs; i++)
		{
			loss += machine.train_step(input, target, 0.001f, workspace);
		}
		const auto workspace_end = std::chrono::steady_clock::now();

		const double inference_us = std::chrono::duration<double, std::micro>(inference_end - inference_start).count() / inference_runs;
		const double training_us = std::chrono::duration<double, std::micro>(training_end - training_start).count() / training_runs;
		const double workspace_us = std::chrono::duration<double, std::micro>(workspace_end - workspace_start).count() / training_runs;

		std::printf("    inference: %.3f us per forward_pass\n", inference_us);
		std::printf("    training:  %.3f us per train_step (forward + backprop + update)\n", training_us);
		std::printf("    training:  %.3f us per train_step with a reused workspace\n", workspace_us);

		// A larger network too, so the numbers are not only about a toy model
		neutron::network large({784, 128, 64, 10}, 5u);
		const std::vector<float> large_input(784, 0.5f);
		const std::vector<float> large_target(10, 0.1f);
		const int large_runs = 30;

		const auto large_inference_start = std::chrono::steady_clock::now();
		for (int i = 0; i < large_runs; i++)
		{
			neutron::network::output result = large.forward_pass(large_input);
			sink += result.outputs[0];
		}
		const auto large_inference_end = std::chrono::steady_clock::now();

		const auto large_training_start = std::chrono::steady_clock::now();
		for (int i = 0; i < large_runs; i++)
		{
			loss += large.train_step(large_input, large_target, 0.0001f, workspace);
		}
		const auto large_training_end = std::chrono::steady_clock::now();

		const double large_inference_us = std::chrono::duration<double, std::micro>(large_inference_end - large_inference_start).count() / large_runs;
		const double large_training_us = std::chrono::duration<double, std::micro>(large_training_end - large_training_start).count() / large_runs;
		std::printf("    784-128-64-10: %.1f us per forward_pass, %.1f us per train_step\n", large_inference_us, large_training_us);


		// Saving and loading the same network, which is where the checksumming and codecs show up
		temp_file file("speed");
		const auto save_start = std::chrono::steady_clock::now();
		machine.save_network(file.name());
		const auto save_end = std::chrono::steady_clock::now();
		const auto read_start = std::chrono::steady_clock::now();
		neutron::network reloaded = neutron::network::read_network(file.name());
		const auto read_end = std::chrono::steady_clock::now();
		const double save_ms = std::chrono::duration<double, std::milli>(save_end - save_start).count();
		const double read_ms = std::chrono::duration<double, std::milli>(read_end - read_start).count();
		std::printf("    storage:   %.3f ms to save, %.3f ms to read the 16-64-64-4 network\n", save_ms, read_ms);
		test.expect(!reloaded.layers.empty(), "the network did not survive a save and read");

		test.expect(std::isfinite(sink) && std::isfinite(loss), "the timing loop produced a non-finite result");
		return test.passed();
	}

	inline bool softmax_activation()
	{
		context test("network: softmax_activation");

		// Equal logits give a uniform distribution and the logits stay in pre_activations
		neutron::network equal({1, 2});
		equal.layers[0].weights = {0.0f, 0.0f};
		equal.layers[0].biases = {0.0f, 0.0f};
		equal.layers[0].activation = neutron::helper::activation_type::softmax;
		neutron::network::output result = equal.forward_pass({1.0f});
		test.expect_vec_near(result.outputs, {0.5f, 0.5f}, 1e-6f, "softmax of equal logits is not uniform");
		test.expect_vec_near(result.pre_activations, {0.0f, 0.0f}, 0.0f, "softmax did not keep the logits as pre-activations");

		// Large logits do not overflow
		equal.layers[0].biases = {1000.0f, -1000.0f};
		result = equal.forward_pass({1.0f});
		test.expect(std::isfinite(result.outputs[0]) && std::isfinite(result.outputs[1]) && std::fabs(result.outputs[0] - 1.0f) < 1e-5f,
					"softmax overflowed on large logits");

		// Exact gradients: logits (1, 1), probabilities (0.5, 0.5), target (1, 0), input 1
		neutron::network exact({1, 2});
		exact.layers[0].weights = {1.0f, 1.0f};
		exact.layers[0].biases = {0.0f, 0.0f};
		exact.layers[0].activation = neutron::helper::activation_type::softmax;
		result = exact.forward_pass({1.0f});
		test.expect_vec_near(result.outputs, {0.5f, 0.5f}, 1e-6f, "softmax outputs are wrong");
		test.expect_near(exact.sample_loss(result, {1.0f, 0.0f}), 0.3465736f, 1e-4f, "the cross-entropy loss is wrong");
		neutron::network::backprop_gradients gradients = exact.backpropagation(result, {1.0f, 0.0f});
		if (test.expect(gradients.weights.size() == 1 && gradients.biases.size() == 1, "softmax backpropagation produced no gradients"))
		{
			test.expect_vec_near(gradients.biases[0], {-0.5f, 0.5f}, 1e-5f, "softmax bias gradients are wrong");
			test.expect_vec_near(gradients.weights[0], {-0.5f, 0.5f}, 1e-5f, "softmax weight gradients are wrong");
		}

		// A confident correct prediction has almost no loss and almost no gradient
		exact.layers[0].biases = {10.0f, -10.0f};
		result = exact.forward_pass({1.0f});
		test.expect(exact.sample_loss(result, {1.0f, 0.0f}) < 1e-4f, "a confident correct prediction still has a large loss");
		gradients = exact.backpropagation(result, {1.0f, 0.0f});
		if (test.expect(gradients.biases.size() == 1, "the confident prediction produced no gradients"))
		{
			test.expect_vec_near(gradients.biases[0], {0.0f, 0.0f}, 1e-4f, "a confident correct prediction still produced bias gradients");
		}

		// Hidden softmax is refused by the forward pass, training and file loading
		neutron::network hidden({1, 2, 1});
		hidden.layers[0].activation = neutron::helper::activation_type::softmax;
		test.expect(hidden.forward_pass({1.0f}).outputs.empty(), "a hidden softmax forward pass was accepted");
		neutron::network::train_workspace workspace;
		test.expect(hidden.train_step({1.0f}, {0.0f}, 0.01f, workspace) < 0.0f, "a hidden softmax training step was accepted");
		temp_file bad_file("hidden_softmax_file");
		hidden.save_network(bad_file.name());
		test.expect(neutron::network::read_network(bad_file.name()).layers.empty(), "a file with a hidden softmax layer was loaded");

		// A softmax output survives a save and read
		neutron::network saved({1, 2});
		saved.layers[0].weights = {1.0f, -1.0f};
		saved.layers[0].biases = {0.5f, -0.5f};
		saved.layers[0].activation = neutron::helper::activation_type::softmax;
		temp_file file("softmax_roundtrip");
		saved.save_network(file.name());
		neutron::network loaded = neutron::network::read_network(file.name());
		if (test.expect(loaded.layers.size() == 1 && loaded.layers[0].activation == neutron::helper::activation_type::softmax, "softmax did not survive the roundtrip"))
		{
			test.expect_vec_near(loaded.forward_pass({0.25f}).outputs, saved.forward_pass({0.25f}).outputs, 1e-5f, "the reloaded softmax outputs differ");
		}

		return test.passed();
	}

	inline bool softmax_training()
	{
		context test("network: softmax_training");

		neutron::network net({1, 2}, 11u);
		net.layers[0].activation = neutron::helper::activation_type::softmax;
		neutron::network::train_workspace workspace;
		const std::vector<std::vector<float>> inputs = {{0.0f}, {1.0f}};
		const std::vector<std::vector<float>> targets = {{1.0f, 0.0f}, {0.0f, 1.0f}};

		double before = 0.0;
		for (size_t s = 0; s < inputs.size(); s++)
		{
			before += net.sample_loss(net.forward_pass(inputs[s]), targets[s]);
		}
		before /= static_cast<double>(inputs.size());

		double last = before;
		for (int epoch = 0; epoch < 500; epoch++)
		{
			double total = 0.0;
			for (size_t s = 0; s < inputs.size(); s++)
			{
				const float loss = net.train_step(inputs[s], targets[s], 0.5f, workspace);
				if (test.expect(loss >= 0.0f && std::isfinite(loss), "softmax training produced a bad loss"))
				{
					total += loss;
				}
			}
			last = total / static_cast<double>(inputs.size());
		}
		test.expect(last < before * 0.1, "softmax training did not reduce the cross-entropy (from " + std::to_string(before) + " to " + std::to_string(last) + ")");

		const neutron::network::output first = net.forward_pass({0.0f});
		const neutron::network::output second = net.forward_pass({1.0f});
		test.expect(first.outputs.size() == 2 && second.outputs.size() == 2, "the trained softmax network returned the wrong output size");
		if (first.outputs.size() == 2 && second.outputs.size() == 2)
		{
			test.expect(first.outputs[0] > 0.9f && second.outputs[1] > 0.9f, "the trained classifier does not separate the inputs");
			test.expect_near(first.outputs[0] + first.outputs[1], 1.0f, 1e-5f, "the softmax probabilities do not sum to one");
			test.expect_near(second.outputs[0] + second.outputs[1], 1.0f, 1e-5f, "the softmax probabilities do not sum to one");
		}

		return test.passed();
	}

	inline bool network()
	{
		return testman::run_suite("network", {
			{"create_network", create_network},
			{"save_network", save_network},
			{"read_network", read_network},
			{"save_read_roundtrip", save_read_roundtrip},
			{"save_bytes_roundtrip", save_bytes_roundtrip},
			{"single_layer_roundtrip", single_layer_roundtrip},
			{"forward_pass", forward_pass},
			{"backpropagation", backpropagation},
			{"linear_activation", linear_activation},
			{"softmax_activation", softmax_activation},
			{"softmax_training", softmax_training},
			{"activation_roundtrip", activation_roundtrip},
			{"apply_gradients", apply_gradients},
			{"train_step", train_step},
			{"seeded_construction", seeded_construction},
			{"train_xor", train_xor},
			{"save_options", save_options},
			{"model_info_roundtrip", model_info_roundtrip},
			{"train_workspace_reuse", train_workspace_reuse},
			{"speed", speed},
		});
	}
}

#endif
