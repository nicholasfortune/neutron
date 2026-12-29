#include <iostream>
#include <cstdint>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <memory>
#include <thread>
#include <filesystem>
#include <numeric>
#include <random>
#include "neutron.hpp"
#include "dataset.hpp"
#include "parallel.hpp"
#include "export.hpp"
#include "report.hpp"
#include "tests/testman.hpp"

// Constants
const char *version = "1.0.0.0";	 // 1.major.minor.bugfix
const char *copyright_date = "2026";	 // Year
const char *release_date = "27/12/2026"; // Day/Month/Year
bool bench = false;
bool shush = false;
bool force = false;
bool json_output = false;
bool calibrated_output = false;

// Helpers
void print(const char *str)
{
	if (!shush)
	{
		std::cout << str;
	}
}
void println(const char *str)
{
	if (!shush)
	{
		std::cout << str << std::endl;
	}
}
void print(const std::string &str)
{
	if (!shush)
	{
		std::cout << str;
	}
}
void println(const std::string &str)
{
	if (!shush)
	{
		std::cout << str << std::endl;
	}
}
bool convert_to_uint32_t(const char *str, uint32_t &out)
{
	try
	{
		unsigned long val = std::stoul(str);
		if (val > UINT32_MAX)
			return false;
		out = static_cast<uint32_t>(val);
		return true;
	}
	catch (...)
	{
		return false;
	}
}
void remove_whitespace(char *str)
{
	char *dst = str;
	while (*str)
	{
		if (!isspace(static_cast<unsigned char>(*str)))
		{
			*dst++ = *str;
		}
		str++;
	}
	*dst = '\0';
}
bool convert_to_float(const char *str, float &out)
{
	try
	{
		size_t used = 0;
		out = std::stof(str, &used);
		return str[used] == '\0' && std::isfinite(out);
	}
	catch (...)
	{
		return false;
	}
}
// Builds the "2-4-1" style description of a network's layers
std::string describe_layers(const std::vector<uint32_t> &layer_sizes)
{
	std::string description = std::to_string(layer_sizes[0]);
	for (size_t i = 1; i < layer_sizes.size(); i++)
	{
		description += "-" + std::to_string(layer_sizes[i]);
	}
	return description;
}
// Mean loss over a whole dataset for the network's current weights
float dataset_loss(neutron::network &neural_network, const neutron::data::dataset &data)
{
	double total = 0.0;
	neutron::network::output result;
	for (size_t s = 0; s < data.inputs.size(); s++)
	{
		neural_network.forward_pass(data.inputs[s], result);
		const float sample = neural_network.sample_loss(result, data.targets[s]);
		if (sample < 0.0f)
		{
			return -1.0f;
		}
		total += static_cast<double>(sample);
	}
	return static_cast<float>(total / static_cast<double>(data.inputs.size()));
}
// Picks an evenly spaced subset of training inputs for auto-calibrating an execution plan.
// Keeping this small keeps training quick even on large datasets while still covering the range.
std::vector<std::vector<float>> calibration_subset(const std::vector<std::vector<float>> &inputs, size_t limit = 128)
{
	if (inputs.size() <= limit)
	{
		return inputs;
	}
	std::vector<std::vector<float>> subset;
	subset.reserve(limit);
	for (size_t i = 0; i < limit; i++)
	{
		const size_t index = (i * inputs.size()) / limit;
		subset.push_back(inputs[index]);
	}
	return subset;
}
// Splits a comma separated list of class labels, trimming surrounding whitespace
bool split_labels(const std::string &text, std::vector<std::string> &out)
{
	out.clear();
	size_t start = 0;
	while (start <= text.size())
	{
		size_t comma = text.find(',', start);
		if (comma == std::string::npos)
		{
			comma = text.size();
		}
		const std::string field = text.substr(start, comma - start);
		const size_t first = field.find_first_not_of(" \t\r\n");
		if (first == std::string::npos)
		{
			return false;
		}
		const size_t last = field.find_last_not_of(" \t\r\n");
		out.push_back(field.substr(first, last - first + 1));
		if (comma == text.size())
		{
			break;
		}
		start = comma + 1;
	}
	return !out.empty();
}
// Everything the train command takes from the command line
struct train_settings
{
	uint32_t epochs = 1000;
	float learning_rate = 0.01f;
	unsigned int seed = 0;
	bool seeded = false;
	uint32_t batch = 0;   // samples per weight update, 0 = not given on the command line
	uint32_t threads = 0; // workers for batched training, 0 = not given on the command line
	neutron::helper::activation_type output_activation = neutron::helper::activation_type::linear;
	bool output_given = false;
	neutron::binary::save_options save;
	bool weights_dtype_given = false;
	bool biases_dtype_given = false;
	bool ecc_given = false;
	std::string name;
	std::string description;
	std::string validation; // -val: CSV to score after every epoch and pick the best checkpoint
	bool save_best = false; // -save-best: write the best validation epoch instead of the last
	bool shuffle = false;   // -shuffle: reshuffle the sample order every epoch, seeded
	bool no_plan = false;   // -no-plan: do not embed an integer execution plan
	std::string load;       // -load: existing .neu to continue training from
	std::string labels_text;
	bool labels_given = false;
	std::string preprocessing;
	std::string out_path; // calibrate -out
};
// Everything the export command takes from the command line
struct export_settings
{
	std::string calibration;  // CSV of samples used to pick the quantised model's scales
	std::string vectors;      // optional CSV of samples to store as golden vectors
	uint32_t weight_bits = 8; // 4, 8 or 16
};
// Turns a dtype name from the command line into its code
bool convert_dtype(const std::string &name, neutron::binary::dtype &out)
{
	if (name == "fp32") { out = neutron::binary::dtype::fp32; return true; }
	if (name == "fp16") { out = neutron::binary::dtype::fp16; return true; }
	if (name == "bf16") { out = neutron::binary::dtype::bf16; return true; }
	if (name == "int8") { out = neutron::binary::dtype::int8; return true; }
	if (name == "uint8") { out = neutron::binary::dtype::uint8; return true; }
	if (name == "int4") { out = neutron::binary::dtype::int4; return true; }
	if (name == "uint4") { out = neutron::binary::dtype::uint4; return true; }
	if (name == "int16") { out = neutron::binary::dtype::int16; return true; }
	return false;
}
// Trains a new network, or continues one loaded with -load, and saves it to a .neu file
bool train(const std::vector<char *> &arguments, const train_settings &settings)
{
	const uint32_t epochs = settings.epochs;
	const float learning_rate = settings.learning_rate;
	const unsigned int seed = settings.seed;
	const neutron::helper::activation_type output_activation = settings.output_activation;

	// arguments: dataset, model, then optional layer sizes (needed only for a new network)
	std::vector<uint32_t> layer_sizes;
	for (size_t i = 2; i < arguments.size(); i++)
	{
		uint32_t size = 0;
		if (!convert_to_uint32_t(arguments[i], size) || size == 0)
		{
			std::cerr << "train: \"" << arguments[i] << "\" is not a valid layer size\n";
			return false;
		}
		layer_sizes.push_back(size);
	}

	neutron::binary::model_info base_info;
	neutron::network neural_network;
	if (!settings.load.empty())
	{
		neural_network = neutron::network::read_network(settings.load.c_str());
		if (neural_network.layers.empty())
		{
			std::cerr << "train: failed to read \"" << settings.load << "\"\n";
			return false;
		}
		neutron::binary::read_model_info(settings.load.c_str(), base_info);

		std::vector<uint32_t> loaded_sizes;
		loaded_sizes.push_back(neural_network.layers.front().input_size);
		for (const neutron::network::layer &layer : neural_network.layers)
		{
			loaded_sizes.push_back(layer.output_size);
		}
		if (!layer_sizes.empty() && layer_sizes != loaded_sizes)
		{
			std::cerr << "train: layer sizes do not match the loaded network (" << describe_layers(loaded_sizes) << ")\n";
			return false;
		}
		layer_sizes = loaded_sizes;
		if (settings.output_given)
		{
			neural_network.layers.back().activation = output_activation;
		}
	}
	else
	{
		if (layer_sizes.size() < 2)
		{
			std::cerr << "train: needs at least an input size and an output size (or -load \"old.neu\")\n";
			return false;
		}
		neural_network = neutron::network(layer_sizes, seed);
		// Hidden layers stay on relu, the output layer defaults to linear so it can predict negative values
		neural_network.layers.back().activation = output_activation;
	}

	const size_t input_size = neural_network.layers.front().input_size;
	const size_t output_size = neural_network.layers.back().output_size;
	neutron::data::dataset data;
	if (!neutron::data::read_csv(arguments[0], input_size, output_size, data))
	{
		return false;
	}

	neutron::data::dataset validation_data;
	const bool has_validation = !settings.validation.empty();
	if (has_validation && !neutron::data::read_csv(settings.validation.c_str(), input_size, output_size, validation_data))
	{
		return false;
	}
	if (settings.save_best && !has_validation)
	{
		std::cerr << "train: -save-best needs -val \"validation.csv\"\n";
		return false;
	}

	std::vector<std::string> labels;
	const size_t expected_labels = output_size == 1 ? 2 : output_size;
	if (settings.labels_given)
	{
		if (!split_labels(settings.labels_text, labels))
		{
			std::cerr << "train: -labels needs a comma separated list of non-empty labels\n";
			return false;
		}
		if (labels.size() != expected_labels)
		{
			std::cerr << "train: -labels has " << labels.size() << " labels, expected " << expected_labels << " for " << output_size << " outputs\n";
			return false;
		}
	}
	else if (base_info.labels.size() == expected_labels)
	{
		labels = base_info.labels;
	}

	uint32_t dataset_crc = 0;
	uint64_t dataset_bytes = 0;
	const bool has_fingerprint = neutron::reporting::file_fingerprint(arguments[0], dataset_crc, dataset_bytes);

	/*
		Batching and threads. With neither flag this is the original one-sample-at-a-time SGD, so
		existing commands keep their exact trajectory. Asking for threads on its own picks a batch
		of 8 samples per thread, and asking for a batch on its own spreads it over the hardware
		threads. Both numbers are printed, because a run can be repeated for a given thread count
		but different thread counts can differ in the last bits.
	*/
	const size_t samples = data.inputs.size();
	unsigned int thread_count = 1;
	if (settings.threads != 0)
	{
		thread_count = settings.threads;
	}
	else if (settings.batch > 1)
	{
		thread_count = std::max(1u, std::thread::hardware_concurrency());
	}

	size_t batch_size = 1;
	if (settings.batch != 0)
	{
		batch_size = settings.batch;
	}
	else if (thread_count > 1)
	{
		batch_size = static_cast<size_t>(thread_count) * 8;
	}
	batch_size = std::max<size_t>(1, std::min(batch_size, samples));
	if (batch_size <= 1)
	{
		thread_count = 1; // one sample at a time cannot be spread out
	}

	// Sample order for -shuffle: one seeded generator, reshuffled at the start of every epoch
	std::vector<size_t> order(samples);
	std::iota(order.begin(), order.end(), 0);
	std::mt19937 shuffle_rng(seed);

	println("training " + describe_layers(layer_sizes) + " on " + std::to_string(samples) + " samples for " + std::to_string(epochs) + " epochs");
	println("learning rate " + std::to_string(learning_rate) + ", output activation " + neutron::helper::activation_name(neural_network.layers.back().activation) + ", seed " + std::to_string(seed));
	println("batch size " + std::to_string(batch_size) + ", " + std::to_string(thread_count) + (thread_count == 1 ? " thread" : " threads") + (settings.shuffle ? ", shuffled" : ""));
	if (has_validation)
	{
		println("validation: " + std::to_string(validation_data.inputs.size()) + " samples from \"" + settings.validation + "\"");
	}
	println("starting mean loss " + std::to_string(dataset_loss(neural_network, data)));
	println("");

	const uint32_t progress_every = std::max<uint32_t>(1, epochs / 10);
	bool diverged = false;
	float last_loss = 0.0f;
	uint32_t epoch = 1;
	neutron::network::train_workspace workspace;
	std::unique_ptr<neutron::parallel::trainer> trainer;
	if (batch_size > 1)
	{
		trainer = std::make_unique<neutron::parallel::trainer>(neural_network, thread_count);
	}
	neutron::network best_network;
	bool has_best = false;
	double best_val_loss = 0.0;
	double best_val_accuracy = 0.0;
	float best_train_loss = 0.0f;
	uint32_t best_epoch = 0;
	const auto training_started = std::chrono::steady_clock::now();

	for (; epoch <= epochs && !diverged; epoch++)
	{
		if (settings.shuffle)
		{
			std::shuffle(order.begin(), order.end(), shuffle_rng);
		}
		double total = 0.0;
		if (batch_size <= 1)
		{
			for (size_t s = 0; s < samples; s++)
			{
				const size_t sample = settings.shuffle ? order[s] : s;
				float sample_loss = neural_network.train_step(data.inputs[sample], data.targets[sample], learning_rate, workspace);
				if (!(sample_loss >= 0.0f) || !std::isfinite(sample_loss))
				{
					diverged = true;
					break;
				}
				total += sample_loss;
			}
		}
		else
		{
			for (size_t first = 0; first < samples && !diverged; first += batch_size)
			{
				const size_t count = std::min(batch_size, samples - first);
				float batch_loss = trainer->train_batch(data.inputs, data.targets, first, count, learning_rate, settings.shuffle ? &order : nullptr);
				if (!(batch_loss >= 0.0f) || !std::isfinite(batch_loss))
				{
					diverged = true;
					break;
				}
				total += static_cast<double>(batch_loss) * static_cast<double>(count);
			}
		}
		if (diverged)
		{
			break;
		}

		last_loss = static_cast<float>(total / static_cast<double>(samples));
		std::string line = "epoch " + std::to_string(epoch) + "/" + std::to_string(epochs) + "  mean loss " + std::to_string(last_loss);
		if (has_validation)
		{
			neutron::reporting::evaluation validation_result;
			std::string validation_error;
			if (!neutron::reporting::evaluate(neural_network, validation_data, nullptr, false, validation_result, validation_error))
			{
				std::cerr << "train: validation failed on epoch " << epoch << ": " << validation_error << "\n";
				return false;
			}
			line += "  val loss " + std::to_string(validation_result.mean_loss) + "  val accuracy " + std::to_string(validation_result.accuracy);
			if (!has_best || validation_result.mean_loss < best_val_loss)
			{
				has_best = true;
				best_val_loss = validation_result.mean_loss;
				best_val_accuracy = validation_result.accuracy;
				best_train_loss = last_loss;
				best_epoch = epoch;
				best_network = neural_network;
			}
		}
		if (epoch % progress_every == 0 || epoch == epochs)
		{
			println(line);
		}
	}

	if (diverged)
	{
		std::cerr << "train: training diverged on epoch " << epoch << ", nothing was saved\n";
		return false;
	}
	const double training_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - training_started).count();

	// Record what this model is and how it was trained, so the file explains itself. Training
	// starts fresh, so any calibration carried in by -load would be stale and is dropped.
	neutron::binary::save_options save = settings.save;
	save.info = base_info;
	if (!settings.name.empty())
	{
		save.info.name = settings.name;
	}
	if (!settings.description.empty())
	{
		save.info.description = settings.description;
	}
	save.info.producer = std::string("neutroncli ") + version;
	save.info.labels = labels;
	if (!settings.preprocessing.empty())
	{
		save.info.preprocessing = settings.preprocessing;
	}
	save.info.has_calibration = false;
	save.info.temperature = 1.0f;
	save.info.bias.clear();
	if (has_fingerprint)
	{
		save.info.has_dataset = true;
		save.info.dataset_crc32 = dataset_crc;
		save.info.dataset_bytes = dataset_bytes;
	}
	else
	{
		save.info.has_dataset = false;
	}
	const bool use_best = settings.save_best && has_best;
	save.info.has_training = true;
	save.info.training.seed = seed;
	save.info.training.epochs = use_best ? best_epoch : epochs;
	save.info.training.learning_rate = learning_rate;
	save.info.training.final_loss = use_best ? best_train_loss : last_loss;
	save.info.training.samples = static_cast<uint32_t>(data.inputs.size());

	neutron::network &to_save = use_best ? best_network : neural_network;
	const bool wants_plan = !settings.no_plan && !neutron::binary::dtype_is_float(save.weights_dtype);
	if (wants_plan)
	{
		std::string plan_error;
		if (!to_save.save_network_with_plan(arguments[1], save, calibration_subset(data.inputs), &plan_error))
		{
			std::cerr << "train: failed to build the integer execution plan: " << plan_error
					  << " (use -no-plan to save without one)\n";
			return false;
		}
	}
	else
	{
		to_save.save_network(arguments[1], save);
	}
	if (!std::filesystem::exists(arguments[1]))
	{
		std::cerr << "train: failed to write \"" << arguments[1] << "\"\n";
		return false;
	}

	println("");
	if (use_best)
	{
		println("saved \"" + std::string(arguments[1]) + "\" at best validation epoch " + std::to_string(best_epoch) + "/" + std::to_string(epochs) + " with train mean loss " + std::to_string(best_train_loss) + " (seed " + std::to_string(seed) + ")");
	}
	else
	{
		println("saved \"" + std::string(arguments[1]) + "\" after " + std::to_string(epochs) + " epochs with mean loss " + std::to_string(last_loss) + " (seed " + std::to_string(seed) + ")");
	}
	if (has_validation)
	{
		println("best validation: epoch " + std::to_string(best_epoch) + "/" + std::to_string(epochs) + ", val loss " + std::to_string(best_val_loss) + ", val accuracy " + std::to_string(best_val_accuracy));
	}
	if (wants_plan)
	{
		println("execution plan: embedded for native integer inference");
	}
	println("training time: " + std::to_string(training_seconds) + " s");
	return true;
}

// Scores a model on a labelled CSV, printing accuracy, loss and a confusion matrix
bool run_eval(const std::vector<char *> &arguments, const neutron::binary::model_info &info, bool calibrated, bool json)
{
	neutron::network neural_network = neutron::network::read_network(arguments[0]);
	if (neural_network.layers.empty())
	{
		std::cerr << "eval: \"" << arguments[0] << "\" is not a readable network\n";
		return false;
	}
	const size_t input_size = neural_network.layers.front().input_size;
	const size_t output_size = neural_network.layers.back().output_size;
	neutron::data::dataset data;
	if (!neutron::data::read_csv(arguments[1], input_size, output_size, data))
	{
		return false;
	}

	const auto started = std::chrono::steady_clock::now();
	neutron::reporting::evaluation result;
	std::string error;
	if (!neutron::reporting::evaluate(neural_network, data, &info, calibrated, result, error))
	{
		std::cerr << "eval: " << error << "\n";
		return false;
	}
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
	if (json)
	{
		print(neutron::reporting::evaluation_json(result, info, calibrated));
	}
	else
	{
		if (calibrated)
		{
			println("calibration: temperature " + std::to_string(info.temperature));
		}
		print(neutron::reporting::format_evaluation(result, info));
		println("eval time: " + std::to_string(seconds) + " s");
	}
	return true;
}

// Fits a temperature and per-class bias on a calibration CSV and writes a copy with the metadata
bool run_calibrate(const std::vector<char *> &arguments, const train_settings &settings)
{
	if (settings.out_path.empty())
	{
		std::cerr << "calibrate: needs -out \"calibrated.neu\"\n";
		return false;
	}
	neutron::network neural_network = neutron::network::read_network(arguments[0]);
	if (neural_network.layers.empty())
	{
		std::cerr << "calibrate: \"" << arguments[0] << "\" is not a readable network\n";
		return false;
	}
	neutron::binary::model_info info;
	if (!neutron::binary::read_model_info(arguments[0], info))
	{
		std::cerr << "calibrate: could not read \"" << arguments[0] << "\"\n";
		return false;
	}
	const size_t input_size = neural_network.layers.front().input_size;
	const size_t output_size = neural_network.layers.back().output_size;
	neutron::data::dataset data;
	if (!neutron::data::read_csv(arguments[1], input_size, output_size, data))
	{
		return false;
	}

	const auto started = std::chrono::steady_clock::now();
	neutron::reporting::calibration_fit fit;
	std::string error;
	if (!neutron::reporting::fit_calibration(neural_network, data, fit, error))
	{
		std::cerr << "calibrate: " << error << "\n";
		return false;
	}
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

	info.has_calibration = true;
	info.temperature = fit.temperature;
	info.bias = fit.bias;

	neutron::binary::save_options save = settings.save;
	neutron::binary::dtype weights_type = neutron::binary::dtype::fp32;
	neutron::binary::dtype biases_type = neutron::binary::dtype::fp32;
	const bool detected = neutron::reporting::detect_storage_dtypes(arguments[0], weights_type, biases_type);
	if (!settings.weights_dtype_given)
	{
		save.weights_dtype = detected ? weights_type : neutron::binary::dtype::fp32;
	}
	if (!settings.biases_dtype_given)
	{
		save.biases_dtype = detected ? biases_type : neutron::binary::dtype::fp32;
	}
	if (!settings.ecc_given)
	{
		// Keep the original file's error correction unless the user asked for a new strength
		neutron::binary::image view;
		if (view.load(arguments[0]))
		{
			save.ecc_strength = view.head.ecc_strength;
		}
	}
	save.info = info;
	neural_network.save_network(settings.out_path.c_str(), save);
	if (!std::filesystem::exists(settings.out_path))
	{
		std::cerr << "calibrate: failed to write \"" << settings.out_path << "\"\n";
		return false;
	}

	std::string bias_text;
	for (size_t i = 0; i < fit.bias.size(); i++)
	{
		bias_text += (i == 0 ? "" : ", ") + std::to_string(fit.bias[i]);
	}
	println("calibrated on " + std::to_string(data.inputs.size()) + " samples");
	println("temperature: " + std::to_string(fit.temperature));
	println("bias: [" + bias_text + "]");
	println("loss: " + neutron::reporting::fixed_number(fit.loss_before) + " -> " + neutron::reporting::fixed_number(fit.loss_after));
	println("accuracy: " + neutron::reporting::fixed_number(fit.accuracy_before) + " -> " + neutron::reporting::fixed_number(fit.accuracy_after));
	println("wrote \"" + settings.out_path + "\" (elapsed " + std::to_string(seconds) + " s)");
	return true;
}

// Calibrates and embeds an integer execution plan into a copy of an existing .neu file. The
// stored tensor bytes are copied verbatim; only tag 13 metadata and the layout change.
bool run_quantise(const std::vector<char *> &arguments, const train_settings &settings)
{
	if (settings.out_path.empty())
	{
		std::cerr << "quantise: needs -out \"planned.neu\"\n";
		return false;
	}
	neutron::binary::image view;
	if (!view.load(arguments[0]) || !view.verify())
	{
		std::cerr << "quantise: \"" << arguments[0] << "\" is not a valid v3 neutron file\n";
		return false;
	}
	neutron::network neural_network = neutron::network::from_bytes(view.data, view.size);
	if (neural_network.layers.empty())
	{
		std::cerr << "quantise: \"" << arguments[0] << "\" is not a readable network\n";
		return false;
	}
	const size_t input_size = neural_network.layers.front().input_size;
	const size_t output_size = neural_network.layers.back().output_size;
	neutron::data::dataset data;
	if (!neutron::data::read_csv(arguments[1], input_size, output_size, data))
	{
		return false;
	}
	const std::vector<std::vector<float>> &calibration = data.inputs;
	neutron::binary::execution_plan plan;
	std::string error;
	if (!neutron::make_execution_plan(view, neural_network, calibration, plan, error))
	{
		std::cerr << "quantise: " << error << "\n";
		return false;
	}
	if (!neutron::binary::write_image_with_plan(settings.out_path.c_str(), view, plan, error))
	{
		std::cerr << "quantise: " << error << "\n";
		return false;
	}

	std::vector<uint32_t> sizes;
	sizes.push_back(static_cast<uint32_t>(input_size));
	for (const neutron::network::layer &current : neural_network.layers)
	{
		sizes.push_back(current.output_size);
	}
	println("planned " + describe_layers(sizes) + " on " + std::to_string(calibration.size()) + " calibration samples");
	println("execution plan: " + std::to_string(plan.layers.size()) + " layers, input scale " + std::to_string(plan.input_scale));
	println("stored tensor bytes unchanged");
	println("wrote \"" + settings.out_path + "\"");
	return true;
}

// Exports a trained .neu network as a C header of flash tables for neutron_mcu.hpp
bool run_export(const std::vector<char *> &arguments, const export_settings &options, const neutron::binary::model_info &info)
{
	neutron::network net = neutron::network::read_network(arguments[0]);
	if (net.layers.empty())
	{
		std::cerr << "export: \"" << arguments[0] << "\" is not a readable network\n";
		return false;
	}
	const size_t input_size = net.layers.front().input_size;
	const size_t output_size = net.layers.back().output_size;
	const bool softmax_output = net.layers.back().activation == neutron::helper::activation_type::softmax;

	neutron::data::dataset calibration;
	if (!neutron::data::read_csv(options.calibration.c_str(), input_size, output_size, calibration))
	{
		return false;
	}
	std::vector<std::vector<float>> vectors;
	if (!options.vectors.empty())
	{
		neutron::data::dataset samples;
		if (!neutron::data::read_csv(options.vectors.c_str(), input_size, output_size, samples))
		{
			return false;
		}
		vectors = samples.inputs;
	}

	neutron::codegen::header_options header;
	header.weight_bits = static_cast<int>(options.weight_bits);
	header.file_name = arguments[1];
	header.name = info.name;
	header.description = info.description;
	header.has_calibration = info.has_calibration;
	header.temperature = info.temperature;
	header.bias = info.bias;
	std::string text;
	std::string error;
	neutron::codegen::header_stats stats;
	if (!neutron::codegen::make_header(net, calibration.inputs, vectors, header, text, error, &stats))
	{
		std::cerr << "export: " << error << "\n";
		return false;
	}

	std::ofstream out(arguments[1], std::ios::binary | std::ios::trunc);
	out << text;
	out.close();
	if (!out)
	{
		std::cerr << "export: failed to write \"" << arguments[1] << "\"\n";
		return false;
	}

	std::vector<uint32_t> sizes;
	sizes.push_back(static_cast<uint32_t>(input_size));
	for (const neutron::network::layer &current : net.layers)
	{
		sizes.push_back(current.output_size);
	}
	println("exported " + describe_layers(sizes) + " as int" + std::to_string(options.weight_bits) + ", calibrated on " + std::to_string(calibration.inputs.size()) + " samples, with " +
			std::to_string(vectors.size()) + " golden vectors");
	if (softmax_output)
	{
		println("output layer: softmax logits (device argmax picks the class; apply softmax for probabilities)");
	}
	println("tables: " + std::to_string(stats.table_bytes) + " bytes of flash" +
			(stats.vector_bytes > 0 ? " plus " + std::to_string(stats.vector_bytes) + " bytes of golden vectors" : std::string()) +
			"; scratch: " + std::to_string(stats.scratch_bytes) + " bytes of RAM");
	if (!vectors.empty())
	{
		println("worst output error against the float network on the golden vectors: " + std::to_string(stats.worst_output_error));
	}
	println("wrote \"" + std::string(arguments[1]) + "\"");
	return true;
}

// Functions
void help()
{
	println("\033[1mGeneral Purpose Flags\033[0m");
	println("    --bench -b");
	println("        Displays the time taken to complete a command/task");
	println("");
	println("    --force -f");
	println("        Forces the command to continue even if there is an error/warning");
	println("");
	println("    --shush");
	println("        Suppresses normal output");
	println("");
	println("    --json");
	println("        Machine readable output for eval and read");
	println("");
	println("    --help -h");
	println("        Displays this list of commands and exits");
	println("");
	println("");
	println("\033[1mHelper Commands\033[0m");
	println("    help");
	println("        Displays this list of commands");
	println("");
	println("    version");
	println("        Prints the version");
	println("");
	println("    test");
	println("        Runs all available tests");
	println("");
	println("");
	println("\033[1mMain Commands\033[0m");
	println("    create \"file-name\" <number of neurons per layer>");
	println("        Creates/overwrites an empty neural network file with the given name in the current directory");
	println("       \033[1m ex:\033[0m neutroncli create \"rock-paper-scissors-master.neu\" 3 4 1");
	println("");
	println("    train \"dataset.csv\" \"file-name\" <number of neurons per layer>");
	println("        Trains a network on a CSV of input/output pairs and saves it to the given file");
	println("        The first layer size is the number of input columns, the last is the number of output columns");
	println("        Hidden layers are relu, the output layer is linear unless \"-output softmax\" (classification) or \"-output relu\" is given");
	println("        With -load the layer sizes are optional and must match the loaded model");
	println("        Dataset: comma separated numbers, one sample per line, optional header line");
	println("        \033[1mex:\033[0m neutroncli train \"xor.csv\" \"xor.neu\" 2 4 1 -epochs 1000 -lr 0.05 -seed 36");
	println("        \033[1mex:\033[0m neutroncli train \"digits.csv\" \"digits.neu\" 64 32 10 -output softmax -labels \"0,1,2,3,4,5,6,7,8,9\" -val \"digits_val.csv\" -save-best");
	println("");
	println("    train flags");
	println("        -epochs <count>             passes over the dataset (default 1000)");
	println("        -lr <rate>                  learning rate (default 0.01)");
	println("        -seed <number>              seed for the starting weights and shuffle; the seed used is always printed");
	println("        -output <relu|linear|softmax> activation of the last layer (default linear; softmax trains with cross-entropy)");
	println("        -val <file>                 CSV scored after every epoch: prints val loss and accuracy, tracks the best epoch");
	println("        -save-best                  with -val, writes the best validation epoch instead of the last");
	println("        -shuffle                    reshuffles the sample order every epoch (seeded)");
	println("        -no-plan                    do not embed an integer execution plan (tag 13) in the model");
	println("        -load <file>                continue training or fine-tune an existing .neu model");
	println("        -labels <a,b,c>             class labels stored in the model (one per output, or two for a single output)");
	println("        -preprocess <text>          free text stored in the model describing how inputs are prepared");
	println("        -dtype <type>               weight storage: fp32, fp16, bf16, int8, uint8, int4, uint4 or int16 (default fp32)");
	println("        -bias-dtype <type>          bias storage (default fp32; quantised biases wreck calibrated outputs)");
	println("        -ecc <strength>             reed-solomon parity bytes per codeword, even, 2 to 254 (default 0 = off)");
	println("        -name <text>                store a name in the model file");
	println("        -desc <text>                store a description in the model file");
	println("        -batch <count>              samples per weight update (default 1, one update per sample)");
	println("        -threads <count>            threads for batched training (default: one per hardware thread with -batch)");
	println("                                    -threads on its own uses a batch of 8 samples per thread");
	println("");
	println("    eval \"model.neu\" \"data.csv\"");
	println("        Scores a model on a labelled CSV: loss, accuracy, confusion matrix and per-class scores");
	println("        -calibrated                 apply the temperature and bias stored by calibrate");
	println("        -json                       print the evaluation as one JSON object");
	println("");
	println("    calibrate \"model.neu\" \"calibration.csv\" -out \"calibrated.neu\"");
	println("        Fits p = softmax(logits / temperature + bias) by cross-entropy and stores it in the model metadata");
	println("        Works on models with two or more outputs; the stored parameters are used by \"eval -calibrated\" and export");
	println("");
	println("    quantise model.neu samples.csv -out planned.neu");
	println("        Adds an execution plan (metadata tag 13) to an integer model for native fixed-point inference");
	println("        The tensor bytes are copied unchanged; samples pick per-layer activation scales");
	println("");

	println("    export \"model.neu\" \"model.h\" -calibrate \"data.csv\"");
	println("        Writes an integer copy of a model as a C header of flash tables for neutron_mcu.hpp");
	println("        Include neutron_mcu.hpp first, then the header, and call neutron_model_layers()");
	println("        A softmax model is exported as logits: argmax picks the class, and the golden vectors hold logit codes");
	println("        -calibrate <file>      CSV of samples used to pick the activation scales (required)");
	println("        -bits <4|8|16>         integer width of the exported model (default 8)");
	println("        -vectors <file>        CSV of samples stored as golden vectors for a device parity check,");
	println("                               also used to report the quantised model's worst output error");
	println("        -name <text>           header comment (default: the model file's own name)");
	println("        -desc <text>           header comment (default: the model file's own description)");
	println("        \033[1mex:\033[0m neutroncli export \"xor.neu\" \"xor_model.h\" -calibrate \"xor.csv\" -bits 8 -vectors \"xor.csv\"");
	println("");
	println("    verify \"file-name\"");
	println("        Checks the header, the directory, every tensor against their checksums and any ECC parity");
	println("");
	println("    repair \"file-name\" \"output-file\"");
	println("        Uses the error correction parity of a file to write a repaired copy");
	println("");
	println("    forward \"file-name\" \"<inputs>\"");
	println("        Computes and returns the forward propagation outputs of a given neural network file using the given inputs");
	println("        \033[1mex:\033[0m neutroncli forward \"rock-paper-scissors-master.neu\" 3.4 0.98 3");
	println("");
	println("    read \"file-name\"");
	println("        Returns important data about a given neural network file");
	println("        -json                  prints the architecture, metadata and tensor map as one JSON object");
	println("");
}

int main(int argc, char **argv)
{
	if (argc < 2)
	{
		std::cout << "\033[1mNeutron (CLI Edition) " << version << "  -  " << release_date << "\033[0m" << std::endl;
		std::cout << "Copyright " << copyright_date << " Nicholas Fortune. Licensed under GNU GPL v3." << std::endl;
		std::cout << "You are free to use, modify, and share this software under the GPL license." << std::endl;
		std::cout << "Use \"neutroncli help\" for help." << std::endl
			  << std::endl;
		return 0;
	}
	for (int i = 1; i < argc; i++)
	{
		const std::string argument = argv[i];
		if (argument == "--help" || argument == "-h")
		{
			help();
			return 0;
		}
	}
	std::vector<char *> arguments;
	bench = false;
	shush = false;
	force = false;
	json_output = false;
	calibrated_output = false;
	bool bad_flags = false;
	train_settings settings;
	export_settings export_options;
	for (size_t i = 1; i < static_cast<size_t>(argc); i++)
	{
		if (argv[i][0] != '-')
		{
			arguments.push_back(argv[i]);
		}
		else
		{
			// A negative number is a value, not a flag
			float negative_value = 0.0f;
			if (convert_to_float(argv[i], negative_value))
			{
				arguments.push_back(argv[i]);
				continue;
			}

			const std::string flag = std::string(argv[i]);
			if (flag == "-bench" || flag == "--bench" || flag == "-b")
			{
				bench = true;
			}
			else if (flag == "-shush" || flag == "--shush")
			{
				shush = true;
			}
			else if (flag == "-force" || flag == "--force" || flag == "-f")
			{
				force = true;
			}
			else if (flag == "-shuffle")
			{
				settings.shuffle = true;
			}
			else if (flag == "-no-plan")
			{
				settings.no_plan = true;
			}
			else if (flag == "-save-best")
			{
				settings.save_best = true;
			}
			else if (flag == "-json" || flag == "--json")
			{
				json_output = true;
			}
			else if (flag == "-calibrated")
			{
				calibrated_output = true;
			}
			else if (flag == "-epochs" || flag == "-lr" || flag == "-seed" || flag == "-output" ||
					 flag == "-dtype" || flag == "-bias-dtype" || flag == "-ecc" || flag == "-name" || flag == "-desc" ||
					 flag == "-batch" || flag == "-threads" || flag == "-calibrate" || flag == "-vectors" || flag == "-bits" ||
					 flag == "-val" || flag == "-load" || flag == "-labels" || flag == "-preprocess" || flag == "-out")
			{
				if (i + 1 >= static_cast<size_t>(argc))
				{
					std::cerr << "Flag \"" << flag << "\" needs a value.\n";
					bad_flags = true;
					continue;
				}
				const char *value = argv[++i];
				if (flag == "-epochs")
				{
					if (!convert_to_uint32_t(value, settings.epochs) || settings.epochs == 0)
					{
						std::cerr << "\"" << value << "\" is not a valid amount of epochs.\n";
						bad_flags = true;
					}
				}
				else if (flag == "-seed")
				{
					if (!convert_to_uint32_t(value, settings.seed))
					{
						std::cerr << "\"" << value << "\" is not a valid seed.\n";
						bad_flags = true;
					}
					else
					{
						settings.seeded = true;
					}
				}
				else if (flag == "-lr")
				{
					if (!convert_to_float(value, settings.learning_rate) || settings.learning_rate <= 0.0f)
					{
						std::cerr << "\"" << value << "\" is not a valid learning rate.\n";
						bad_flags = true;
					}
				}
				else if (flag == "-dtype")
				{
					// Weight dtype only: biases stay fp32 unless -bias-dtype says otherwise, because
					// quantising the biases wrecks calibrated outputs for barely any size saving.
					neutron::binary::dtype chosen = neutron::binary::dtype::fp32;
					if (!convert_dtype(value, chosen))
					{
						std::cerr << "\"" << value << "\" is not a valid dtype, use fp32, fp16, bf16, int8, uint8, int4, uint4 or int16.\n";
						bad_flags = true;
					}
					else
					{
						settings.save.weights_dtype = chosen;
						settings.weights_dtype_given = true;
					}
				}
				else if (flag == "-bias-dtype")
				{
					neutron::binary::dtype chosen = neutron::binary::dtype::fp32;
					if (!convert_dtype(value, chosen))
					{
						std::cerr << "\"" << value << "\" is not a valid dtype, use fp32, fp16, bf16, int8, uint8, int4, uint4 or int16.\n";
						bad_flags = true;
					}
					else
					{
						settings.save.biases_dtype = chosen;
						settings.biases_dtype_given = true;
					}
				}
				else if (flag == "-ecc")
				{
					uint32_t strength = 0;
					if (!convert_to_uint32_t(value, strength) || strength > 254 || (strength != 0 && (strength < 2 || (strength & 1) != 0)))
					{
						std::cerr << "\"" << value << "\" is not a valid ecc strength, use an even number between 2 and 254 or 0.\n";
						bad_flags = true;
					}
					else
					{
						settings.save.ecc_strength = static_cast<uint8_t>(strength);
						settings.ecc_given = true;
					}
				}
				else if (flag == "-batch")
				{
					if (!convert_to_uint32_t(value, settings.batch) || settings.batch == 0)
					{
						std::cerr << "\"" << value << "\" is not a valid batch size.\n";
						bad_flags = true;
					}
				}
				else if (flag == "-threads")
				{
					if (!convert_to_uint32_t(value, settings.threads) || settings.threads == 0 || settings.threads > 1024)
					{
						std::cerr << "\"" << value << "\" is not a valid thread count.\n";
						bad_flags = true;
					}
				}
				else if (flag == "-calibrate")
				{
					export_options.calibration = value;
				}
				else if (flag == "-vectors")
				{
					export_options.vectors = value;
				}
				else if (flag == "-bits")
				{
					uint32_t bits = 0;
					if (!convert_to_uint32_t(value, bits) || (bits != 4 && bits != 8 && bits != 16))
					{
						std::cerr << "\"" << value << "\" is not a valid export width, use 4, 8 or 16.\n";
						bad_flags = true;
					}
					else
					{
						export_options.weight_bits = bits;
					}
				}
				else if (flag == "-name")
				{
					settings.name = value;
				}
				else if (flag == "-desc")
				{
					settings.description = value;
				}
				else if (flag == "-output")
				{
					settings.output_given = true;
					if (!neutron::helper::activation_from_name(value, settings.output_activation))
					{
						std::cerr << "\"" << value << "\" is not a valid activation, use relu, linear or softmax.\n";
						bad_flags = true;
					}
				}
				else if (flag == "-val")
				{
					settings.validation = value;
				}
				else if (flag == "-load")
				{
					settings.load = value;
				}
				else if (flag == "-labels")
				{
					settings.labels_text = value;
					settings.labels_given = true;
				}
				else if (flag == "-preprocess")
				{
					settings.preprocessing = value;
				}
				else if (flag == "-out")
				{
					settings.out_path = value;
				}
			}
			else
			{
				std::cerr << "Flag \"" << argv[i] << "\" is not a valid flag. Run \"neutroncli help\" for help.\n";
				bad_flags = true;
			}
		}
	}
	if (bad_flags)
	{
		return 1;
	}
	if (arguments.empty())
	{
		std::cerr << "No command given, run \"neutroncli help\" for help.\n";
		return 1;
	}
	std::string cmd = std::string(arguments[0]);
	arguments.erase(arguments.begin());

	auto start = std::chrono::high_resolution_clock::now();
	int exit_code = 0;

	if (cmd == "help")
	{
		help();
	}
	else if (cmd == "version")
	{
		print("neutron version ");
		println(version);
	}
	else if (cmd == "create")
	{
		if (arguments.size() <= 2)
		{
			std::cerr << "create: needs \"file-name\" and at least two layer sizes\n";
			exit_code = 1;
		}
		else
		{
			std::vector<uint32_t> layer_sizes;
			bool valid = true;
			for (size_t i = 1; i < arguments.size(); i++)
			{
				uint32_t size = 0;
				if (!convert_to_uint32_t(arguments[i], size) || size == 0)
				{
					std::cerr << "create: \"" << arguments[i] << "\" is not a valid layer size\n";
					valid = false;
					break;
				}
				layer_sizes.push_back(size);
			}
			if (valid)
			{
				neutron::network new_network = neutron::network(layer_sizes);
				new_network.save_network(arguments[0], settings.save);
				if (!std::filesystem::exists(arguments[0]))
				{
					std::cerr << "create: failed to write \"" << arguments[0] << "\"\n";
					exit_code = 1;
				}
			}
			else
			{
				exit_code = 1;
			}
		}
	}
	else if (cmd == "train")
	{
		const size_t minimum = settings.load.empty() ? 4 : 2;
		if (arguments.size() < minimum)
		{
			if (settings.load.empty())
			{
				std::cerr << "train: needs \"dataset.csv\" \"file-name\" and at least two layer sizes (or -load \"old.neu\")\n";
			}
			else
			{
				std::cerr << "train: needs \"dataset.csv\" and \"file-name\" with -load\n";
			}
			exit_code = 1;
		}
		else
		{
			train_settings resolved = settings;
			resolved.seed = settings.seeded ? settings.seed : static_cast<unsigned int>(std::random_device{}());
			exit_code = train(arguments, resolved) ? 0 : 1;
		}
	}
	else if (cmd == "eval")
	{
		if (arguments.size() < 2)
		{
			std::cerr << "eval: needs \"model.neu\" and \"data.csv\"\n";
			exit_code = 1;
		}
		else
		{
			neutron::binary::model_info info;
			neutron::binary::read_model_info(arguments[0], info);
			if (calibrated_output && !info.has_calibration)
			{
				std::cerr << "eval: -calibrated needs calibration metadata in \"" << arguments[0] << "\" (run neutroncli calibrate)\n";
				exit_code = 1;
			}
			else
			{
				exit_code = run_eval(arguments, info, calibrated_output, json_output) ? 0 : 1;
			}
		}
	}
	else if (cmd == "calibrate")
	{
		if (arguments.size() < 2)
		{
			std::cerr << "calibrate: needs \"model.neu\" and \"calibration.csv\"\n";
			exit_code = 1;
		}
		else if (settings.out_path.empty())
		{
			std::cerr << "calibrate: needs -out \"calibrated.neu\"\n";
			exit_code = 1;
		}
		else
		{
			exit_code = run_calibrate(arguments, settings) ? 0 : 1;
		}
	}
	else if (cmd == "quantise")
	{
		if (arguments.size() < 2)
		{
			std::cerr << "quantise: needs \"model.neu\" and \"samples.csv\"\n";
			exit_code = 1;
		}
		else if (settings.out_path.empty())
		{
			std::cerr << "quantise: needs -out \"planned.neu\"\n";
			exit_code = 1;
		}
		else
		{
			exit_code = run_quantise(arguments, settings) ? 0 : 1;
		}
	}
	else if (cmd == "export")
	{
		if (arguments.size() < 2)
		{
			std::cerr << "export: needs \"model.neu\" and \"output.h\"\n";
			exit_code = 1;
		}
		else if (export_options.calibration.empty())
		{
			std::cerr << "export: needs -calibrate \"samples.csv\" to pick the quantised model's scales\n";
			exit_code = 1;
		}
		else
		{
			neutron::binary::model_info info;
			neutron::binary::read_model_info(arguments[0], info);
			if (!settings.name.empty())
			{
				info.name = settings.name;
			}
			if (!settings.description.empty())
			{
				info.description = settings.description;
			}
			exit_code = run_export(arguments, export_options, info) ? 0 : 1;
		}
	}
	else if (cmd == "test")
	{
		exit_code = testman::all_tests() ? 0 : 1;
	}
	else if (cmd == "forward")
	{
		if (arguments.size() < 2)
		{
			std::cerr << "forward: needs \"file-name\" and at least one input\n";
			exit_code = 1;
		}
		else
		{
			std::vector<float> inputs;
			inputs.resize(arguments.size() - 1);

			bool valid = true;
			for (size_t i = 0; i < inputs.size() && valid; i++)
			{
				if (!convert_to_float(arguments[i + 1], inputs[i]))
				{
					std::cerr << "forward: \"" << arguments[i + 1] << "\" is not a valid input\n";
					valid = false;
				}
			}

			if (valid)
			{
				neutron::network neural_network = neutron::network::read_network(arguments[0]);
				neutron::network::output output = neural_network.forward_pass(inputs);
				if (output.outputs.empty())
				{
					std::cerr << "forward: the forward pass failed\n";
					exit_code = 1;
				}
				else
				{
					std::cout << "outputs: " << output.outputs[0];
					for (size_t i = 1; i < output.outputs.size(); i++)
						std::cout << ", " << output.outputs[i];
					std::cout << "\n";
				}
			}
			else
			{
				exit_code = 1;
			}
		}
	}
	else if (cmd == "read")
	{
		if (arguments.empty())
		{
			std::cerr << "read: needs a file-name\n";
			exit_code = 1;
		}
		else if (json_output)
		{
			std::string text;
			std::string error;
			if (!neutron::reporting::model_json(arguments[0], text, error))
			{
				std::cerr << "read: " << error << "\n";
				exit_code = 1;
			}
			else
			{
				print(text);
			}
		}
		else
		{
			neutron::binary::model_info info;
			if (neutron::binary::read_model_info(arguments[0], info))
			{
				bool printed = false;
				if (!info.name.empty()) { println("name: " + info.name); printed = true; }
				if (!info.description.empty()) { println("description: " + info.description); printed = true; }
				if (!info.license.empty()) { println("license: " + info.license); printed = true; }
				if (!info.producer.empty()) { println("producer: " + info.producer); printed = true; }
				if (info.created != 0) { println("created: " + std::to_string(info.created)); printed = true; }
				if (info.has_training)
				{
					println("training: " + std::to_string(info.training.samples) + " samples, " + std::to_string(info.training.epochs) + " epochs, lr " +
							std::to_string(info.training.learning_rate) + ", final loss " + std::to_string(info.training.final_loss) + ", seed " + std::to_string(info.training.seed));
					printed = true;
				}
				if (!info.labels.empty())
				{
					std::string labels;
					for (size_t i = 0; i < info.labels.size(); i++)
					{
						labels += (i == 0 ? "" : ", ") + info.labels[i];
					}
					println("labels: " + labels);
					printed = true;
				}
				if (!info.preprocessing.empty()) { println("preprocessing: " + info.preprocessing); printed = true; }
				if (info.has_dataset)
				{
					println("dataset: crc32 " + std::to_string(info.dataset_crc32) + ", bytes " + std::to_string(info.dataset_bytes));
					printed = true;
				}
				if (info.has_calibration)
				{
					std::string bias;
					for (size_t i = 0; i < info.bias.size(); i++)
					{
						bias += (i == 0 ? "" : ", ") + std::to_string(info.bias[i]);
					}
					println("calibration: temperature " + std::to_string(info.temperature) + ", bias [" + bias + "]");
					printed = true;
				}
				if (printed)
				{
					println("");
				}
			}

			neutron::binary::image plan_view;
			neutron::binary::execution_plan plan;
			if (plan_view.load(arguments[0]) && neutron::binary::read_execution_plan(plan_view, plan))
			{
				println("execution plan: " + std::to_string(plan.layers.size()) + " layers, input scale " + std::to_string(plan.input_scale) + ", native integer inference ready");
				println("");
			}

			neutron::network neural_network = neutron::network::read_network(arguments[0]);
			if (neural_network.layers.empty())
			{
				exit_code = 1;
			}
			else
			{
				neural_network.output_network();
			}
		}
	}
	else if (cmd == "verify")
	{
		if (arguments.empty())
		{
			std::cerr << "verify: needs a file-name\n";
			exit_code = 1;
		}
		else
		{
			neutron::binary::image view;
			if (!view.load(arguments[0]))
			{
				std::cerr << "verify: \"" << arguments[0] << "\" is not a readable v3 neutron file\n";
				exit_code = 1;
			}
			else
			{
				const bool directory_ok = view.verify_directory();
				const bool parity_ok = view.verify_ecc();
				int failed_tensors = 0;
				for (uint32_t i = 0; i < view.head.map_count; i++)
				{
					neutron::binary::tensor_entry entry;
					if (view.entry_at(i, entry) && !view.verify_tensor(entry))
					{
						failed_tensors++;
					}
				}

				std::cout << "header: ok\n";
				std::cout << "directory: " << (directory_ok ? "ok" : "FAILED") << "\n";
				std::cout << "tensors: " << (failed_tensors == 0 ? "ok" : std::to_string(failed_tensors) + " failed") << " of " << view.head.map_count << "\n";
				std::cout << "ecc: " << (view.head.ecc_scheme == neutron::binary::ecc_reed_solomon ? "reed-solomon, strength " + std::to_string(view.head.ecc_strength) : "none") << "\n";
				if (view.head.ecc_scheme == neutron::binary::ecc_reed_solomon)
				{
					std::cout << "parity: " << (parity_ok ? "ok" : "FAILED") << "\n";
				}
				exit_code = (directory_ok && failed_tensors == 0 && parity_ok) ? 0 : 1;
			}
		}
	}
	else if (cmd == "repair")
	{
		if (arguments.size() < 2)
		{
			std::cerr << "repair: needs an input file and an output file\n";
			exit_code = 1;
		}
		else
		{
			std::ifstream file(arguments[0], std::ios::binary | std::ios::ate);
			if (!file.is_open())
			{
				std::cerr << "repair: failed to open \"" << arguments[0] << "\"\n";
				exit_code = 1;
			}
			else
			{
				const std::streamoff length = file.tellg();
				std::vector<uint8_t> bytes(static_cast<size_t>(length));
				file.seekg(0, std::ios::beg);
				file.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));

				uint32_t corrected = 0;
				if (!neutron::binary::repair_bytes(bytes, corrected))
				{
					std::cerr << "repair: \"" << arguments[0] << "\" could not be repaired\n";
					exit_code = 1;
				}
				else
				{
					// The error correction can settle on the wrong codeword, so the checksums decide
					neutron::binary::image check;
					if (!check.parse(bytes.data(), bytes.size()) || !check.verify())
					{
						std::cerr << "repair: the repaired image does not verify, nothing was written\n";
						exit_code = 1;
					}
					else
					{
						std::ofstream out(arguments[1], std::ios::binary | std::ios::trunc);
						out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
						println("repaired " + std::to_string(corrected) + " bytes, wrote \"" + std::string(arguments[1]) + "\"");
					}
				}
			}
		}
	}

	auto end = std::chrono::high_resolution_clock::now();
	if (bench)
	{
		std::chrono::duration<double, std::milli> elapsed = end - start;
		std::cout << "-bench: " << elapsed.count() << "ms" << std::endl;
	}
	return exit_code;
}