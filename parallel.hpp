#ifndef PARALLEL_HPP
#define PARALLEL_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include "neutron.hpp"

/*
	Multithreaded mini-batch training.

	`parallel::trainer` keeps a small pool of worker threads and one workspace per thread. A call to
	train_batch() runs the forward and backward pass for every sample of a batch on those threads,
	adds the gradients up in thread order and applies their average to the network once (the
	averaging is folded into the learning rate). That is ordinary mini-batch gradient descent with
	the batch spread over the cores.

	Each thread sums the samples it was given in sample order, and the partial gradients are added
	together in thread order, so a run can be repeated exactly for a given thread count. Different
	thread counts can differ in the last bits, because the sums are grouped differently. A batch of
	one sample, a trainer with one thread, or a batch too small to pay for waking the pool runs on
	the calling thread and needs no synchronising.

	This header is the only part of the library that needs threads, so `neutron.hpp` still builds for
	a microcontroller without them. Link with -pthread on compilers that need it, and keep the
	trainer alive no longer than the network it was built for.
*/
namespace neutron
{
	namespace parallel
	{
		// A hint to the CPU that this thread is spinning rather than doing work
		inline void spin_pause()
		{
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
			__builtin_ia32_pause();
#elif defined(__GNUC__) && defined(__aarch64__)
			__asm__ __volatile__("yield");
#else
			std::this_thread::yield();
#endif
		}

		class trainer
		{
			public:
				// A thread count of 0 means one thread per hardware thread, up to 64
				explicit trainer(network &net, unsigned int thread_count = 0) : net(net)
				{
					unsigned int wanted = thread_count;
					if (wanted == 0)
					{
						wanted = std::thread::hardware_concurrency();
						if (wanted == 0)
						{
							wanted = 1;
						}
					}
					if (wanted > 64)
					{
						wanted = 64;
					}
					participants = wanted;

					// One workspace per participant; its gradients double as that participant's
					// accumulator for a batch
					work_spaces.resize(participants);

					for (const network::layer &current : net.layers)
					{
						model_work += static_cast<size_t>(current.input_size) * current.output_size + current.output_size;
					}

					// The calling thread is participant 0, the pool holds the rest
					pool.reserve(participants - 1);
					for (unsigned int id = 1; id < participants; id++)
					{
						pool.emplace_back([this, id] { worker_loop(id); });
					}
				}

				~trainer()
				{
					{
						std::lock_guard<std::mutex> lock(wake_mutex);
						stopping.store(true, std::memory_order_release);
					}
					wake_cv.notify_all();
					for (std::thread &thread : pool)
					{
						thread.join();
					}
				}

				trainer(const trainer &) = delete;
				trainer &operator=(const trainer &) = delete;

				// How many participants the batches are spread over, the calling thread included
				unsigned int threads() const { return participants; }

				// One mini-batch step over the samples [first, first + count): every sample gets a
				// forward and backward pass, the gradients are averaged over the batch and applied
				// once. Returns the mean loss before the update, or -1.0f when a sample was refused
				// (nothing is applied then). When `order` is given it maps each dataset position to
				// a sample index, so a shuffled epoch can train without copying the dataset.
				float train_batch(const std::vector<std::vector<float>> &inputs, const std::vector<std::vector<float>> &targets, size_t first, size_t count, float learning_rate, const std::vector<size_t> *order = nullptr)
				{
					if (inputs.size() != targets.size())
					{
						std::cerr << "train_batch: inputs and targets hold a different amount of samples\n";
						return -1.0f;
					}
					if (first > inputs.size() || count > inputs.size() - first)
					{
						std::cerr << "train_batch: the batch does not fit inside the dataset\n";
						return -1.0f;
					}
					if (count == 0)
					{
						std::cerr << "train_batch: the batch is empty\n";
						return -1.0f;
					}
					if (order != nullptr)
					{
						if (order->size() != inputs.size())
						{
							std::cerr << "train_batch: the sample order does not match the dataset\n";
							return -1.0f;
						}
						for (size_t i = 0; i < count; i++)
						{
							if ((*order)[first + i] >= inputs.size())
							{
								std::cerr << "train_batch: the sample order points outside the dataset\n";
								return -1.0f;
							}
						}
					}

					losses.assign(count, 0.0f);
					refused.assign(participants, 0);

					job_inputs = &inputs;
					job_targets = &targets;
					job_order = order;
					job_first = first;
					job_count = count;
					job_losses = losses.data();
					job_refused = refused.data();
					// Spreading a batch out costs a few microseconds of waking and adding up, so it is
					// only done when there is enough work to pay for it. Otherwise the batch runs on the
					// calling thread, which gives the same answer a one thread trainer would.
					const bool spread = participants > 1 && count >= 2 &&
						count * model_work >= parallel_threshold * static_cast<size_t>(participants);
					if (!spread)
					{
						job_active = 1;
						run_job(0);
					}
					else
					{
						job_active = participants;
						start_job();
						run_job(0);
						wait_for_job();
					}

					for (unsigned int id = 0; id < job_active; id++)
					{
						if (refused[id] != 0)
						{
							std::cerr << "train_batch: a sample was refused, nothing was applied\n";
							return -1.0f;
						}
					}

					// Add the participants' partial gradients together in participant order. A big model
					// is quicker to add up with everyone taking a slice; a small one is not worth
					// waking the pool for a second time.
					network::backprop_gradients &total = work_spaces[0].gradients;
					if (job_active > 1 && model_work >= combine_threshold)
					{
						job_combine = true;
						start_job();
						combine_slice(0);
						wait_for_job();
						job_combine = false;
					}
					else
					{
						for (unsigned int id = 1; id < job_active; id++)
						{
							const network::backprop_gradients &part = work_spaces[id].gradients;
							for (size_t layer = 0; layer < total.weights.size(); layer++)
							{
								const float *part_weights = part.weights[layer].data();
								float *weights = total.weights[layer].data();
								const size_t weight_count = total.weights[layer].size();
								for (size_t j = 0; j < weight_count; j++)
								{
									weights[j] += part_weights[j];
								}

								const float *part_biases = part.biases[layer].data();
								float *biases = total.biases[layer].data();
								const size_t bias_count = total.biases[layer].size();
								for (size_t j = 0; j < bias_count; j++)
								{
									biases[j] += part_biases[j];
								}
							}
						}
					}

					// Averaging over the batch is folded into the learning rate: (lr / count) * sum is the
					// same as lr * average, and it saves dividing every weight gradient
					net.apply_gradients(total, learning_rate / static_cast<float>(count));

					// Mean loss before the update, added up in sample order so it does not depend on
					// the thread count
					double total_loss = 0.0;
					for (size_t i = 0; i < count; i++)
					{
						total_loss += losses[i];
					}
					return static_cast<float>(total_loss / static_cast<double>(count));
				}

				// The same over the whole dataset
				float train_batch(const std::vector<std::vector<float>> &inputs, const std::vector<std::vector<float>> &targets, float learning_rate, const std::vector<size_t> *order = nullptr)
				{
					return train_batch(inputs, targets, 0, inputs.size(), learning_rate, order);
				}

			private:
				// How long a participant spins on the job counter before it goes to sleep, in pause
				// hints. Batches usually follow each other quickly, and a round trip through the
				// condition variable costs far more than this wait
				static constexpr int spin_limit = 1024;

				// Work per participant, in multiply-accumulates, below which a batch is cheaper to do on
				// the calling thread than to hand out
				static constexpr size_t parallel_threshold = 25000;

				// Model size above which adding the partial gradients up is spread over the participants
				static constexpr size_t combine_threshold = 60000;

				// Pool threads wait for the job counter to move, then work out their share of it
				void worker_loop(unsigned int id)
				{
					// Start from zero: a worker that only gets going after the first job was posted
					// still sees that job, because the counter cannot move again until every worker
					// has answered it
					uint64_t seen = 0;
					while (true)
					{
						bool ready = false;
						for (int spin = 0; spin < spin_limit; spin++)
						{
							if (stopping.load(std::memory_order_acquire))
							{
								return;
							}
							if (generation.load(std::memory_order_acquire) != seen)
							{
								ready = true;
								break;
							}
							spin_pause();
						}

						if (!ready)
						{
							std::unique_lock<std::mutex> lock(wake_mutex);
							wake_cv.wait(lock, [&] {
								return stopping.load(std::memory_order_acquire) || generation.load(std::memory_order_acquire) != seen;
							});
							if (stopping.load(std::memory_order_acquire))
							{
								return;
							}
						}

						seen = generation.load(std::memory_order_acquire);
						if (job_combine)
						{
							combine_slice(id);
						}
						else
						{
							run_job(id);
						}

						{
							std::lock_guard<std::mutex> lock(done_mutex);
							finished.fetch_add(1, std::memory_order_release);
						}
						done_cv.notify_all();
					}
				}

				// Participant `id` takes the samples id, id + active, id + 2*active, ... of the batch
				void run_job(unsigned int id)
				{
					if (id >= job_active)
					{
						return;
					}

					const std::vector<std::vector<float>> &inputs = *job_inputs;
					const std::vector<std::vector<float>> &targets = *job_targets;
					network::train_workspace &workspace = work_spaces[id];

					// The participant's first sample overwrites its gradient buffers and every sample after
					// that is added on top, so nothing has to be cleared first
					const size_t end = job_first + job_count;
					bool first = true;
					for (size_t index = job_first + id; index < end; index += job_active)
					{
						const size_t sample = job_order != nullptr ? (*job_order)[index] : index;
						const float loss = net.backpropagate(inputs[sample], targets[sample], workspace, !first);
						if (!(loss >= 0.0f) || !std::isfinite(loss))
						{
							job_refused[id] = 1;
							return;
						}
						job_losses[index - job_first] = loss;
						first = false;
					}
				}

				// Adds every participant's partial gradient into participant 0's buffers, for the slice
				// of each layer that belongs to `id`. The partials are still added in participant
				// order, so this gives exactly what the plain loop over the partials gives.
				void combine_slice(unsigned int id)
				{
					network::backprop_gradients &total = work_spaces[0].gradients;
					for (size_t layer = 0; layer < total.weights.size(); layer++)
					{
						float *weights = total.weights[layer].data();
						const size_t weight_count = total.weights[layer].size();
						const size_t begin = weight_count * id / job_active;
						const size_t end = weight_count * (id + 1) / job_active;
						for (size_t j = begin; j < end; j++)
						{
							float sum = weights[j];
							for (unsigned int part = 1; part < job_active; part++)
							{
								sum += work_spaces[part].gradients.weights[layer][j];
							}
							weights[j] = sum;
						}

						// Biases are a handful of values, so one participant takes them all
						if (id == 0)
						{
							float *biases = total.biases[layer].data();
							const size_t bias_count = total.biases[layer].size();
							for (size_t j = 0; j < bias_count; j++)
							{
								float sum = biases[j];
								for (unsigned int part = 1; part < job_active; part++)
								{
									sum += work_spaces[part].gradients.biases[layer][j];
								}
								biases[j] = sum;
							}
						}
					}
				}

				// Hands the current job to the pool: the job fields above are already filled in, and the
				// release store on the counter is what makes them visible to the workers
				void start_job()
				{
					finished.store(0, std::memory_order_relaxed);
					generation.fetch_add(1, std::memory_order_release);
					// Take the wake lock so a worker cannot be between seeing the old counter and sleeping
					{
						std::lock_guard<std::mutex> lock(wake_mutex);
					}
					wake_cv.notify_all();
				}

				// Waits until every pool thread has been through the job
				void wait_for_job()
				{
					const unsigned int target = participants - 1;
					for (int spin = 0; spin < spin_limit; spin++)
					{
						if (finished.load(std::memory_order_acquire) == target)
						{
							return;
						}
						spin_pause();
					}
					std::unique_lock<std::mutex> lock(done_mutex);
					done_cv.wait(lock, [&] { return finished.load(std::memory_order_acquire) == target; });
				}

				network &net;
				unsigned int participants = 1;
				size_t model_work = 0; // multiply-accumulates one sample costs, roughly

				std::vector<network::train_workspace> work_spaces;
				std::vector<float> losses;
				std::vector<uint8_t> refused;

				// Job hand off: written by the calling thread before `generation` moves, read by the
				// workers once they see it move, and not touched again until everyone has finished
				const std::vector<std::vector<float>> *job_inputs = nullptr;
				const std::vector<std::vector<float>> *job_targets = nullptr;
				const std::vector<size_t> *job_order = nullptr;
				size_t job_first = 0;
				size_t job_count = 0;
				unsigned int job_active = 1;
				bool job_combine = false;
				float *job_losses = nullptr;
				uint8_t *job_refused = nullptr;

				std::atomic<uint64_t> generation{0};
				std::atomic<unsigned int> finished{0};
				std::atomic<bool> stopping{false};
				std::mutex wake_mutex;
				std::condition_variable wake_cv;
				std::mutex done_mutex;
				std::condition_variable done_cv;

				// Last member: the pool threads start once everything above is ready
				std::vector<std::thread> pool;
		};
	}
}

#endif

