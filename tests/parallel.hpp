#ifndef PARALLEL_TESTS_HPP
#define PARALLEL_TESTS_HPP

#include <cmath>
#include <cstdio>
#include <vector>
#include "harness.hpp"
#include "../neutron.hpp"
#include "../parallel.hpp"

namespace parallel
{
	using testman::context;

	// 32 -> 64 -> 32: big enough that a 48 sample batch is worth spreading over threads
	inline neutron::network threaded_network()
	{
		return neutron::network({32, 64, 32}, 7u);
	}

	inline std::vector<std::vector<float>> make_inputs(size_t samples)
	{
		std::vector<std::vector<float>> inputs(samples, std::vector<float>(32));
		for (size_t s = 0; s < samples; s++)
		{
			for (size_t i = 0; i < 32; i++)
			{
				inputs[s][i] = static_cast<float>(((s + 1) * (i + 3)) % 17) * 0.0625f - 0.5f;
			}
		}
		return inputs;
	}

	inline std::vector<std::vector<float>> make_targets(size_t samples)
	{
		std::vector<std::vector<float>> targets(samples, std::vector<float>(32));
		for (size_t s = 0; s < samples; s++)
		{
			for (size_t o = 0; o < 32; o++)
			{
				targets[s][o] = static_cast<float>(((s + 2) * (o + 5)) % 11) * 0.1f - 0.5f;
			}
		}
		return targets;
	}

	/*
		The batch step train_batch() is written against: forward and backward for every sample in
		order, the gradients added up, and one update with the average baked into the learning rate.
	*/
	inline float sequential_batch(neutron::network &net, const std::vector<std::vector<float>> &inputs, const std::vector<std::vector<float>> &targets, size_t first, size_t count, float learning_rate)
	{
		neutron::network::train_workspace workspace;
		double total_loss = 0.0;
		for (size_t i = 0; i < count; i++)
		{
			total_loss += net.backpropagate(inputs[first + i], targets[first + i], workspace, i != 0);
		}
		net.apply_gradients(workspace.gradients, learning_rate / static_cast<float>(count));
		return static_cast<float>(total_loss / static_cast<double>(count));
	}

	inline bool backpropagate_matches_train_step()
	{
		context test("parallel: backpropagate_matches_train_step");

		neutron::network reference = threaded_network();
		neutron::network hand = threaded_network();
		neutron::network::train_workspace workspace;

		const std::vector<std::vector<float>> inputs = make_inputs(4);
		const std::vector<std::vector<float>> targets = make_targets(4);

		const float step_loss = reference.train_step(inputs[1], targets[1], 0.05f);
		const float grad_loss = hand.backpropagate(inputs[1], targets[1], workspace);
		test.expect(grad_loss == step_loss, "backpropagate and train_step reported different losses");
		test.expect(hand.layers[0].weights == threaded_network().layers[0].weights, "backpropagate changed the weights");
		test.expect(hand.layers[1].biases == threaded_network().layers[1].biases, "backpropagate changed the biases");

		hand.apply_gradients(workspace.gradients, 0.05f);
		test.expect(hand.layers[0].weights == reference.layers[0].weights, "layer 0 weights differ from train_step");
		test.expect(hand.layers[0].biases == reference.layers[0].biases, "layer 0 biases differ from train_step");
		test.expect(hand.layers[1].weights == reference.layers[1].weights, "layer 1 weights differ from train_step");
		test.expect(hand.layers[1].biases == reference.layers[1].biases, "layer 1 biases differ from train_step");

		return test.passed();
	}

	inline bool backpropagate_accumulates()
	{
		context test("parallel: backpropagate_accumulates");

		neutron::network net = threaded_network();
		const std::vector<std::vector<float>> inputs = make_inputs(4);
		const std::vector<std::vector<float>> targets = make_targets(4);

		neutron::network::train_workspace combined;
		neutron::network::train_workspace first;
		neutron::network::train_workspace second;

		const float combined_loss0 = net.backpropagate(inputs[0], targets[0], combined, false);
		const float combined_loss1 = net.backpropagate(inputs[1], targets[1], combined, true);
		const float single_loss0 = net.backpropagate(inputs[0], targets[0], first, false);
		const float single_loss1 = net.backpropagate(inputs[1], targets[1], second, false);

		test.expect(combined_loss0 == single_loss0 && combined_loss1 == single_loss1, "accumulating changed a sample's loss");

		for (size_t layer = 0; layer < 2; layer++)
		{
			for (size_t j = 0; j < combined.gradients.weights[layer].size(); j++)
			{
				test.expect_near(combined.gradients.weights[layer][j], first.gradients.weights[layer][j] + second.gradients.weights[layer][j], 1e-6f, "accumulated weight gradients are wrong");
			}
			for (size_t j = 0; j < combined.gradients.biases[layer].size(); j++)
			{
				test.expect_near(combined.gradients.biases[layer][j], first.gradients.biases[layer][j] + second.gradients.biases[layer][j], 1e-6f, "accumulated bias gradients are wrong");
			}
		}

		return test.passed();
	}

	inline bool train_batch_matches_sequential()
	{
		context test("parallel: train_batch_matches_sequential");

		const std::vector<std::vector<float>> inputs = make_inputs(48);
		const std::vector<std::vector<float>> targets = make_targets(48);
		const float learning_rate = 0.01f;

		neutron::network reference = threaded_network();
		neutron::network one = threaded_network();
		neutron::network many = threaded_network();

		const float reference_loss = sequential_batch(reference, inputs, targets, 0, 48, learning_rate);

		neutron::parallel::trainer single(one, 1);
		const float one_loss = single.train_batch(inputs, targets, 0, 48, learning_rate);
		test.expect(one_loss == reference_loss, "the one thread trainer reported a different loss");
		test.expect(one.layers[0].weights == reference.layers[0].weights, "the one thread trainer trained to different layer 0 weights");
		test.expect(one.layers[0].biases == reference.layers[0].biases, "the one thread trainer trained to different layer 0 biases");
		test.expect(one.layers[1].weights == reference.layers[1].weights, "the one thread trainer trained to different layer 1 weights");
		test.expect(one.layers[1].biases == reference.layers[1].biases, "the one thread trainer trained to different layer 1 biases");

		// Four threads: the losses are added up in sample order so the batch loss still matches, and
		// the weights match up to the order the partial gradients are added in
		neutron::parallel::trainer four(many, 4);
		const float many_loss = four.train_batch(inputs, targets, 0, 48, learning_rate);
		test.expect(many_loss == one_loss, "the four thread trainer reported a different loss to the one thread trainer");
		test.expect_vec_near(many.layers[0].weights, one.layers[0].weights, 1e-4f, "the four thread trainer drifted on layer 0 weights");
		test.expect_vec_near(many.layers[0].biases, one.layers[0].biases, 1e-4f, "the four thread trainer drifted on layer 0 biases");
		test.expect_vec_near(many.layers[1].weights, one.layers[1].weights, 1e-4f, "the four thread trainer drifted on layer 1 weights");
		test.expect_vec_near(many.layers[1].biases, one.layers[1].biases, 1e-4f, "the four thread trainer drifted on layer 1 biases");
		test.expect(many.layers[0].weights != threaded_network().layers[0].weights, "the batch did not move the weights");

		// Several batches with a short last one (short enough to run on the calling thread)
		neutron::network stepped_reference = threaded_network();
		neutron::network stepped = threaded_network();
		neutron::parallel::trainer stepped_trainer(stepped, 4);
		for (size_t first = 0; first < 48; first += 20)
		{
			const size_t count = std::min<size_t>(20, 48 - first);
			sequential_batch(stepped_reference, inputs, targets, first, count, learning_rate);
			stepped_trainer.train_batch(inputs, targets, first, count, learning_rate);
		}
		test.expect_vec_near(stepped.layers[0].weights, stepped_reference.layers[0].weights, 1e-4f, "split batches with a short last one drifted");

		return test.passed();
	}

	inline bool train_batch_single_sample()
	{
		context test("parallel: train_batch_single_sample");

		// A batch of one is just a train_step, whatever the trainer's thread count says
		const std::vector<std::vector<float>> inputs = make_inputs(4);
		const std::vector<std::vector<float>> targets = make_targets(4);

		neutron::network reference = threaded_network();
		neutron::network one = threaded_network();
		neutron::network many = threaded_network();

		const float step_loss = reference.train_step(inputs[2], targets[2], 0.05f);

		neutron::parallel::trainer single(one, 1);
		test.expect(single.train_batch(inputs, targets, 2, 1, 0.05f) == step_loss, "a one sample batch reported a different loss on one thread");
		test.expect(one.layers[0].weights == reference.layers[0].weights, "a one sample batch trained differently on one thread");

		neutron::parallel::trainer four(many, 4);
		test.expect(four.train_batch(inputs, targets, 2, 1, 0.05f) == step_loss, "a one sample batch reported a different loss on four threads");
		test.expect(many.layers[0].weights == reference.layers[0].weights, "a one sample batch trained differently on four threads");
		test.expect(many.layers[1].biases == reference.layers[1].biases, "a one sample batch trained the biases differently on four threads");

		return test.passed();
	}

	inline bool train_batch_repeatable()
	{
		context test("parallel: train_batch_repeatable");

		// Same thread count, same batches, same weights: runs are repeatable. A different thread
		// count differs only in the last bits, because the partial gradients are grouped differently.
		const std::vector<std::vector<float>> inputs = make_inputs(48);
		const std::vector<std::vector<float>> targets = make_targets(48);

		neutron::network first = threaded_network();
		neutron::network second = threaded_network();
		neutron::network single = threaded_network();

		neutron::parallel::trainer first_trainer(first, 4);
		neutron::parallel::trainer second_trainer(second, 4);
		neutron::parallel::trainer single_trainer(single, 1);

		for (int step = 0; step < 4; step++)
		{
			first_trainer.train_batch(inputs, targets, 0.01f);
			second_trainer.train_batch(inputs, targets, 0.01f);
			single_trainer.train_batch(inputs, targets, 0.01f);
		}

		test.expect(first.layers[0].weights == second.layers[0].weights, "two four thread trainers drifted apart on layer 0 weights");
		test.expect(first.layers[0].biases == second.layers[0].biases, "two four thread trainers drifted apart on layer 0 biases");
		test.expect(first.layers[1].weights == second.layers[1].weights, "two four thread trainers drifted apart on layer 1 weights");
		test.expect(first.layers[1].biases == second.layers[1].biases, "two four thread trainers drifted apart on layer 1 biases");

		test.expect_vec_near(first.layers[0].weights, single.layers[0].weights, 1e-4f, "four threads drifted from one thread on layer 0 weights");
		test.expect_vec_near(first.layers[1].biases, single.layers[1].biases, 1e-4f, "four threads drifted from one thread on layer 1 biases");

		return test.passed();
	}

	inline bool train_batch_validation()
	{
		context test("parallel: train_batch_validation");

		neutron::network net = threaded_network();
		neutron::parallel::trainer trainer(net, 4);
		const std::vector<std::vector<float>> inputs = make_inputs(48);
		const std::vector<std::vector<float>> targets = make_targets(48);

		test.expect(trainer.train_batch(inputs, targets, 0, 0, 0.01f) == -1.0f, "an empty batch was accepted");
		test.expect(trainer.train_batch(inputs, targets, 40, 9, 0.01f) == -1.0f, "a batch past the end of the data was accepted");
		test.expect(trainer.train_batch(inputs, targets, 49, 1, 0.01f) == -1.0f, "a batch starting past the end of the data was accepted");
		test.expect(trainer.train_batch(inputs, make_targets(4), 0, 4, 0.01f) == -1.0f, "mismatched inputs and targets were accepted");

		// A sample the network refuses (wrong number of inputs) fails the whole batch and applies
		// nothing, in the spread path as well as the single threaded one
		std::vector<std::vector<float>> broken = inputs;
		broken[5] = {1.0f, 2.0f};
		test.expect(trainer.train_batch(broken, targets, 0, 48, 0.01f) == -1.0f, "a sample with the wrong input count was accepted");
		test.expect(trainer.train_batch(broken, targets, 0, 8, 0.01f) == -1.0f, "a short batch with a bad sample was accepted");

		const neutron::network fresh = threaded_network();
		test.expect(net.layers[0].weights == fresh.layers[0].weights, "the refused batches moved the weights");
		test.expect(net.layers[1].biases == fresh.layers[1].biases, "the refused batches moved the biases");

		return test.passed();
	}

	inline bool train_batch_large_model()
	{
		context test("parallel: train_batch_large_model");

		// 200 -> 200 -> 20 is over the size where the partial gradients are added up spread out too
		neutron::network reference({200, 200, 20}, 9u);
		neutron::network many({200, 200, 20}, 9u);
		neutron::network again({200, 200, 20}, 9u);

		std::vector<std::vector<float>> inputs(8, std::vector<float>(200));
		std::vector<std::vector<float>> targets(8, std::vector<float>(20));
		for (size_t s = 0; s < 8; s++)
		{
			for (size_t i = 0; i < 200; i++)
			{
				inputs[s][i] = static_cast<float>((s * 7 + i * 3) % 13) * 0.1f - 0.6f;
			}
			for (size_t o = 0; o < 20; o++)
			{
				targets[s][o] = static_cast<float>((s + o * 5) % 9) * 0.1f - 0.4f;
			}
		}

		const float reference_loss = sequential_batch(reference, inputs, targets, 0, 8, 0.01f);

		neutron::parallel::trainer first(many, 4);
		const float many_loss = first.train_batch(inputs, targets, 0, 8, 0.01f);
		test.expect(many_loss == reference_loss, "the large model batch reported a different loss");
		test.expect_vec_near(many.layers[0].weights, reference.layers[0].weights, 1e-4f, "the large model batch drifted on layer 0 weights");
		test.expect_vec_near(many.layers[0].biases, reference.layers[0].biases, 1e-4f, "the large model batch drifted on layer 0 biases");
		test.expect_vec_near(many.layers[1].weights, reference.layers[1].weights, 1e-4f, "the large model batch drifted on layer 1 weights");
		test.expect_vec_near(many.layers[1].biases, reference.layers[1].biases, 1e-4f, "the large model batch drifted on layer 1 biases");

		neutron::parallel::trainer second(again, 4);
		second.train_batch(inputs, targets, 0, 8, 0.01f);
		test.expect(again.layers[0].weights == many.layers[0].weights, "two large model runs with the same threads differ");

		return test.passed();
	}

	inline bool train_batch_xor()
	{
		context test("parallel: train_batch_xor");

		// Full batch gradient descent on XOR: seed 36 converges in about 480 epochs, the budget
		// below leaves a wide margin
		neutron::network machine({2, 4, 1}, 36u);
		const std::vector<std::vector<float>> inputs = {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
		const std::vector<std::vector<float>> targets = {{0.0f}, {1.0f}, {1.0f}, {0.0f}};

		neutron::parallel::trainer trainer(machine, 4);
		float loss = 0.0f;
		bool converged = false;
		for (int epoch = 0; epoch < 2000 && !converged; epoch++)
		{
			loss = trainer.train_batch(inputs, targets, 0.05f);
			converged = loss < 1e-4f;
		}

		if (test.expect(converged, "XOR did not converge with the trainer within 2000 epochs (last loss " + std::to_string(loss) + ")"))
		{
			for (size_t s = 0; s < inputs.size(); s++)
			{
				test.expect_near(machine.forward_pass(inputs[s]).outputs[0], targets[s][0], 0.05f, "sample " + std::to_string(s) + " is not predicted correctly after batch training");
			}
		}

		return test.passed();
	}

	inline bool thread_count()
	{
		context test("parallel: thread_count");

		neutron::network net = threaded_network();
		test.expect(neutron::parallel::trainer(net, 1).threads() == 1, "a trainer asked for one thread does not report one");
		test.expect(neutron::parallel::trainer(net, 3).threads() == 3, "a trainer asked for three threads does not report three");
		test.expect(neutron::parallel::trainer(net, 500).threads() == 64, "the thread count is not capped at 64");

		neutron::parallel::trainer automatic(net);
		test.expect(automatic.threads() >= 1 && automatic.threads() <= 64, "the automatic thread count is out of range");

		return test.passed();
	}

	inline bool speed()
	{
		context test("parallel: speed");

		/*
			Reports batch training throughput on one thread and on four, for a 32-64-32 network with a
			48 sample batch. A measurement rather than a threshold, so it only fails if the numbers
			stop making sense.
		*/
		const std::vector<std::vector<float>> inputs = make_inputs(48);
		const std::vector<std::vector<float>> targets = make_targets(48);

		auto measure = [&](unsigned int threads) {
			neutron::network machine = threaded_network();
			neutron::parallel::trainer trainer(machine, threads);
			trainer.train_batch(inputs, targets, 0.0001f); // warm the workspaces
			double best = 1e30;
			for (int run = 0; run < 3; run++)
			{
				const auto started = std::chrono::steady_clock::now();
				trainer.train_batch(inputs, targets, 0.0001f);
				const double microseconds = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
				if (microseconds < best)
				{
					best = microseconds;
				}
			}
			return best;
		};

		const double one = measure(1);
		const double four = measure(4);
		const double one_rate = 48.0 / (one / 1e6);
		const double four_rate = 48.0 / (four / 1e6);
		std::printf("    48 sample batches: %.0f samples/s on 1 thread, %.0f samples/s on 4 threads (%.2fx)\n", one_rate, four_rate, one / four);
		test.expect(std::isfinite(one_rate) && std::isfinite(four_rate) && one_rate > 0.0, "the timing loop produced a non-finite rate");

		return test.passed();
	}

	inline bool train_batch_order()
	{
		context test("parallel: train_batch_order");

		const std::vector<std::vector<float>> inputs = make_inputs(48);
		const std::vector<std::vector<float>> targets = make_targets(48);
		std::vector<size_t> order(48);
		std::vector<std::vector<float>> ordered_inputs(48);
		std::vector<std::vector<float>> ordered_targets(48);
		for (size_t i = 0; i < 48; i++)
		{
			order[i] = 47 - i;
			ordered_inputs[i] = inputs[order[i]];
			ordered_targets[i] = targets[order[i]];
		}

		// A full batch with an order matches training on the rows already reordered
		neutron::network reference = threaded_network();
		neutron::network ordered = threaded_network();
		const float reference_loss = sequential_batch(reference, ordered_inputs, ordered_targets, 0, 48, 0.01f);
		neutron::parallel::trainer single(ordered, 1);
		const float ordered_loss = single.train_batch(inputs, targets, 0, 48, 0.01f, &order);
		test.expect(ordered_loss == reference_loss, "the ordered batch reported a different loss");
		test.expect(ordered.layers[0].weights == reference.layers[0].weights, "the ordered batch trained different layer 0 weights");
		test.expect(ordered.layers[0].biases == reference.layers[0].biases, "the ordered batch trained different layer 0 biases");
		test.expect(ordered.layers[1].weights == reference.layers[1].weights, "the ordered batch trained different layer 1 weights");
		test.expect(ordered.layers[1].biases == reference.layers[1].biases, "the ordered batch trained different layer 1 biases");

		// A middle batch follows the order for its own range only
		neutron::network reference_part = threaded_network();
		neutron::network ordered_part = threaded_network();
		const float part_reference_loss = sequential_batch(reference_part, ordered_inputs, ordered_targets, 5, 20, 0.01f);
		neutron::parallel::trainer part(ordered_part, 1);
		const float part_loss = part.train_batch(inputs, targets, 5, 20, 0.01f, &order);
		test.expect(part_loss == part_reference_loss, "a partial ordered batch reported a different loss");
		test.expect(ordered_part.layers[0].weights == reference_part.layers[0].weights, "a partial ordered batch trained different weights");

		// Four threads agree with one thread up to the gradient summation order
		neutron::network threaded = threaded_network();
		neutron::parallel::trainer many(threaded, 4);
		const float threaded_loss = many.train_batch(inputs, targets, 0, 48, 0.01f, &order);
		test.expect(threaded_loss == ordered_loss, "the four thread ordered batch reported a different loss");
		test.expect_vec_near(threaded.layers[0].weights, ordered.layers[0].weights, 1e-4f, "the four thread ordered batch drifted on layer 0 weights");
		test.expect_vec_near(threaded.layers[1].biases, ordered.layers[1].biases, 1e-4f, "the four thread ordered batch drifted on layer 1 biases");

		// A malformed order is refused and nothing moves
		neutron::network untouched = threaded_network();
		neutron::parallel::trainer guarded(untouched, 1);
		std::vector<size_t> short_order(10, 0);
		test.expect(guarded.train_batch(inputs, targets, 0, 10, 0.01f, &short_order) == -1.0f, "a short order was accepted");
		std::vector<size_t> out_of_range(48);
		for (size_t i = 0; i < 48; i++)
		{
			out_of_range[i] = i;
		}
		out_of_range[5] = 48;
		test.expect(guarded.train_batch(inputs, targets, 0, 10, 0.01f, &out_of_range) == -1.0f, "an out of range order was accepted");
		test.expect(untouched.layers[0].weights == threaded_network().layers[0].weights, "a refused order moved the weights");

		return test.passed();
	}

	inline bool parallel()
	{
		return testman::run_suite("parallel", {
			{"backpropagate_matches_train_step", backpropagate_matches_train_step},
			{"backpropagate_accumulates", backpropagate_accumulates},
			{"train_batch_matches_sequential", train_batch_matches_sequential},
			{"train_batch_single_sample", train_batch_single_sample},
			{"train_batch_repeatable", train_batch_repeatable},
			{"train_batch_validation", train_batch_validation},
			{"train_batch_order", train_batch_order},
			{"train_batch_large_model", train_batch_large_model},
			{"train_batch_xor", train_batch_xor},
			{"thread_count", thread_count},
			{"speed", speed},
		});
	}
}

#endif




