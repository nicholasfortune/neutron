#include <iostream>
#include <cstdint>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <memory>
#include <thread>
#include <filesystem>
#include "neutron.hpp"
#include "dataset.hpp"
#include "parallel.hpp"
#include "export.hpp"
#include "tests/testman.hpp"

// Constants
const char *version = "1.0.0.0";	 // 1.major.minor.bugfix
const char *copyright_date = "2026";	 // Year
const char *release_date = "04/10/2026"; // Day/Month/Year
bool bench = false;
bool shush = false;
bool force = false;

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
		double sample = 0.0;
		for (size_t j = 0; j < data.targets[s].size(); j++)
		{
			sample += neutron::helper::loss_function(result.outputs[j], data.targets[s][j]);
		}
		total += sample / static_cast<double>(data.targets[s].size());
	}
	return static_cast<float>(total / static_cast<double>(data.inputs.size()));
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
	neutron::binary::save_options save;
	std::string name;
	std::string description;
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
// Trains a new network on a CSV of input/output pairs and saves it
bool train(const std::vector<char *> &arguments, const train_settings &settings)
{
	const uint32_t epochs = settings.epochs;
	const float learning_rate = settings.learning_rate;
	const unsigned int seed = settings.seed;
	const neutron::helper::activation_type output_activation = settings.output_activation;

	// arguments: dataset, model, then the layer sizes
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
	if (layer_sizes.size() < 2)
	{
		std::cerr << "train: needs at least an input size and an output size\n";
		return false;
	}

	neutron::data::dataset data;
	if (!neutron::data::read_csv(arguments[0], layer_sizes.front(), layer_sizes.back(), data))
	{
		return false;
	}

	neutron::network neural_network(layer_sizes, seed);

	// Hidden layers stay on relu, the output layer defaults to linear so it can predict negative values
	neural_network.layers.back().activation = output_activation;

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

	println("training " + describe_layers(layer_sizes) + " on " + std::to_string(samples) + " samples for " + std::to_string(epochs) + " epochs");
	println("learning rate " + std::to_string(learning_rate) + ", output activation " + neutron::helper::activation_name(output_activation) + ", seed " + std::to_string(seed));
	println("batch size " + std::to_string(batch_size) + ", " + std::to_string(thread_count) + (thread_count == 1 ? " thread" : " threads"));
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

	for (; epoch <= epochs && !diverged; epoch++)
	{
		double total = 0.0;
		if (batch_size <= 1)
		{
			for (size_t s = 0; s < samples; s++)
			{
				float sample_loss = neural_network.train_step(data.inputs[s], data.targets[s], learning_rate, workspace);
				if (sample_loss < 0.0f || !std::isfinite(sample_loss))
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
				float batch_loss = trainer->train_batch(data.inputs, data.targets, first, count, learning_rate);
				if (batch_loss < 0.0f || !std::isfinite(batch_loss))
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
		if (epoch % progress_every == 0 || epoch == epochs)
		{
			println("epoch " + std::to_string(epoch) + "/" + std::to_string(epochs) + "  mean loss " + std::to_string(last_loss));
		}
	}

	if (diverged)
	{
		std::cerr << "train: training diverged on epoch " << epoch << ", nothing was saved\n";
		return false;
	}

	// Record what this model is and how it was trained, so the file explains itself
	neutron::binary::save_options save = settings.save;
	save.info.name = settings.name;
	save.info.description = settings.description;
	save.info.producer = std::string("neutroncli ") + version;
	save.info.has_training = true;
	save.info.training.seed = seed;
	save.info.training.epochs = epochs;
	save.info.training.learning_rate = learning_rate;
	save.info.training.final_loss = last_loss;
	save.info.training.samples = static_cast<uint32_t>(data.inputs.size());

	neural_network.save_network(arguments[1], save);
	if (!std::filesystem::exists(arguments[1]))
	{
		std::cerr << "train: failed to write \"" << arguments[1] << "\"\n";
		return false;
	}

	println("");
	println("saved \"" + std::string(arguments[1]) + "\" after " + std::to_string(epochs) + " epochs with mean loss " + std::to_string(last_loss) + " (seed " + std::to_string(seed) + ")");
	return true;
}

// Exports a trained .neu network as a C header of flash tables for neutron_mcu.hpp
bool run_export(const std::vector<char *> &arguments, const export_settings &options, const std::string &name, const std::string &description)
{
	neutron::network net = neutron::network::read_network(arguments[0]);
	if (net.layers.empty())
	{
		std::cerr << "export: \"" << arguments[0] << "\" is not a readable network\n";
		return false;
	}
	const size_t input_size = net.layers.front().input_size;
	const size_t output_size = net.layers.back().output_size;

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
	header.name = name;
	header.description = description;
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
	println("");
	println("\033[1mHelper Commands\033[0m");
	println("    help");
	println("        Displays this list of commands");
	println("");
	println("    test");
	println("        Runs all available tests");
	println("");
	println("");
	println("\033[1mMain Commands\033[0m");
	println("    create \"file-name\" <number of neurons per layer>");
	println("        Creates/overwrites an empty neural network file with the given name in the current directory");
	println("       \033[1m ex:\033[0m neutroncli create \"rock-paper-scissors-master.bin\" 3 4 1");
	println("");
	println("    train \"dataset.csv\" \"file-name\" <number of neurons per layer>");
	println("        Trains a new network on a CSV of input/output pairs and saves it to the given file");
	println("        The first layer size is the number of input columns, the last is the number of output columns");
	println("        Hidden layers are relu, the output layer is linear unless \"-output relu\" is given");
	println("        Dataset: comma separated numbers, one sample per line, optional header line");
	println("        \033[1mex:\033[0m neutroncli train \"xor.csv\" \"xor.bin\" 2 4 1 -epochs 1000 -lr 0.05 -seed 36");
	println("");
	println("    train flags");
	println("        -epochs <count>        passes over the dataset (default 1000)");
	println("        -lr <rate>             learning rate (default 0.01)");
	println("        -seed <number>         seed for the starting weights, the seed used is always printed");
	println("        -output <relu|linear>  activation of the last layer (default linear)");
	println("        -dtype <type>          weight storage: fp32, fp16, bf16, int8, uint8, int4, uint4 or int16 (default fp32)");
	println("        -bias-dtype <type>     bias storage (default fp32; quantised biases wreck calibrated outputs)");
	println("        -ecc <strength>        reed-solomon parity bytes per codeword, even, 2 to 254 (default 0 = off)");
	println("        -name <text>           store a name in the model file");
	println("        -desc <text>           store a description in the model file");
	println("        -batch <count>         samples per weight update (default 1, one update per sample)");
	println("        -threads <count>       threads for batched training (default: one per hardware thread with -batch)");
	println("                               -threads on its own uses a batch of 8 samples per thread");
	println("");
	println("    export \"model.neu\" \"model.h\" -calibrate \"data.csv\"");
	println("        Writes an integer copy of a model as a C header of flash tables for neutron_mcu.hpp");
	println("        Include neutron_mcu.hpp first, then the header, and call neutron_model_layers()");
	println("        -calibrate <file>      CSV of samples used to pick the activation scales (required)");
	println("        -bits <4|8|16>         integer width of the exported model (default 8)");
	println("        -vectors <file>        CSV of samples stored as golden vectors for a device parity check,");
	println("                               also used to report the quantised model's worst output error");
	println("        -name <text>           header comment (default: the model file's own name)");
	println("        -desc <text>           header comment (default: the model file's own description)");
	println("        \033[1mex:\033[0m neutroncli export \"xor.neu\" \"xor_model.h\" -calibrate \"xor.csv\" -bits 8 -vectors \"xor.csv\"");
	println("");
	println("    verify \"file-name\"");
	println("        Checks the header, the directory and every tensor against their checksums");
	println("");
	println("    repair \"file-name\" \"output-file\"");
	println("        Uses the error correction parity of a file to write a repaired copy");
	println("");
	println("    forward \"file-name\" \"<inputs>\"");
	println("        Computes and returns the forward propagation outputs of a given neural network file using the given inputs");
	println("        \033[1mex:\033[0m neutroncli forward \"rock-paper-scissors-master.bin\" 3.4 0.98 3");
	println("");
	println("    read \"file-name\"");
	println("        Returns important data about a given neural network file.");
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
	std::vector<char *> arguments;
	bench = false;
	shush = false;
	force = false;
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
			if (flag == "-bench")
			{
				bench = true;
			}
			else if (flag == "-shush")
			{
				shush = true;
			}
			else if (flag == "-force")
			{
				force = true;
			}
			else if (flag == "-epochs" || flag == "-lr" || flag == "-seed" || flag == "-output" ||
					 flag == "-dtype" || flag == "-bias-dtype" || flag == "-ecc" || flag == "-name" || flag == "-desc" ||
					 flag == "-batch" || flag == "-threads" || flag == "-calibrate" || flag == "-vectors" || flag == "-bits")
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
				else
				{
					if (!neutron::helper::activation_from_name(value, settings.output_activation))
					{
						std::cerr << "\"" << value << "\" is not a valid activation, use relu or linear.\n";
						bad_flags = true;
					}
				}
			}
			else
			{
				print("Flag \"");
				print((char *)argv[i]);
				println("\" is not a valid flag. Run \"neutron help\" for help.");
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
		if (arguments.size() <= 2 && !force)
		{
			println("error: too few arguments");
		}
		else
		{
			std::vector<uint32_t> layer_sizes;
			layer_sizes.resize(arguments.size() - 1);

			for (size_t i = 0; i < layer_sizes.size(); i++)
			{
				unsigned long ul = std::stoul(arguments[i + 1]);
				layer_sizes[i] = static_cast<uint32_t>(std::min<unsigned long>(ul, std::numeric_limits<uint32_t>::max()));
			}
			neutron::network new_network = neutron::network(layer_sizes);
			new_network.save_network(arguments[0], settings.save);
		}
	}
	else if (cmd == "train")
	{
		if (arguments.size() < 4)
		{
			std::cerr << "train: needs \"dataset.csv\" \"file-name\" and at least two layer sizes\n";
			exit_code = 1;
		}
		else
		{
			train_settings resolved = settings;
			resolved.seed = settings.seeded ? settings.seed : static_cast<unsigned int>(std::random_device{}());
			exit_code = train(arguments, resolved) ? 0 : 1;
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
			const std::string name = settings.name.empty() ? info.name : settings.name;
			const std::string description = settings.description.empty() ? info.description : settings.description;
			exit_code = run_export(arguments, export_options, name, description) ? 0 : 1;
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
		else
		{
			neutron::binary::model_info info;
			if (neutron::binary::read_model_info(arguments[0], info))
			{
				if (!info.name.empty()) println("name: " + info.name);
				if (!info.description.empty()) println("description: " + info.description);
				if (!info.license.empty()) println("license: " + info.license);
				if (!info.producer.empty()) println("producer: " + info.producer);
				if (info.created != 0) println("created: " + std::to_string(info.created));
				if (info.has_training)
				{
					println("training: " + std::to_string(info.training.samples) + " samples, " + std::to_string(info.training.epochs) + " epochs, lr " +
							std::to_string(info.training.learning_rate) + ", final loss " + std::to_string(info.training.final_loss) + ", seed " + std::to_string(info.training.seed));
				}
				if (!info.name.empty() || !info.description.empty() || !info.license.empty() || !info.producer.empty() || info.has_training)
				{
					println("");
				}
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
				exit_code = (directory_ok && failed_tensors == 0) ? 0 : 1;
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