#ifndef EXPORT_HPP
#define EXPORT_HPP

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>
#include "neutron.hpp"

/*
	Writes a trained network out as a C header of flash tables for neutron_mcu.hpp.

	The network is quantised exactly as neutron::quantised_model<WeightBits> does it (calibration
	inputs set the activation scales, every output neuron's row of weights gets its own scale),
	then written out: the sizes and scales, each layer's packed weight codes, biases, multipliers
	and shifts, and - when samples are given - golden vectors: the quantised inputs and the output
	codes the desktop model produces for them, so a device can check its own parity without a host.

	Pair the generated header with neutron_mcu.hpp: include that first, then the generated one,
	and call neutron_model_layers() to fill the layer table that
	kernel<NEUTRON_MODEL_WEIGHT_BITS>::forward() takes. One generated header per sketch (the
	NEUTRON_MODEL_* names are fixed).

	A model whose output layer is softmax is quantised and exported as logits: the tables and the
	golden vector output codes are the last layer's logits (the kernel's last activation is linear),
	so argmax on the device picks the class and probabilities are a host-side softmax. The worst
	output error is then measured after softmax, in probability space. If the header options carry
	calibration metadata, the header also emits NEUTRON_MODEL_TEMPERATURE and
	NEUTRON_MODEL_OUTPUT_BIAS[] for computing calibrated probabilities from the logit codes.
*/
namespace neutron
{
	namespace codegen
	{
		struct header_options
		{
			int weight_bits = 8;     // 4, 8 or 16: which integer model to export
			std::string file_name;   // the header's file name, used for its include guard
			std::string name;        // optional, goes into the header's comment
			std::string description; // optional, goes into the header's comment
			bool has_calibration = false; // optional temperature and bias, emitted as macros and a table
			float temperature = 1.0f;
			std::vector<float> bias;
		};

		// What the exported model costs and how far quantisation moved its outputs; filled in by
		// make_header() when passed in, so a caller can report it without building the model again
		struct header_stats
		{
			uint32_t table_bytes = 0;        // flash for the model's tables (weights, biases, requantisation)
			uint32_t vector_bytes = 0;       // flash for the golden vector tables, 0 when none were written
			uint32_t scratch_bytes = 0;      // RAM for the kernel's scratch buffer
			float worst_output_error = 0.0f; // largest |quantised - float| output over the golden vectors (probabilities for a softmax model)
		};

		namespace detail
		{
			// A float as a C literal: nine significant digits round trip a binary32 exactly
			inline std::string c_float(float value)
			{
				std::ostringstream text;
				text.imbue(std::locale::classic()); // a decimal point, whatever the host's locale is
				text << std::setprecision(9) << value;
				std::string literal = text.str();
				if (literal.find('.') == std::string::npos && literal.find('e') == std::string::npos && literal.find('E') == std::string::npos)
				{
					literal += ".0";
				}
				return literal + "f";
			}

			// One line of comment text: control characters become spaces
			inline std::string comment(const std::string &text)
			{
				std::string clean;
				for (const char c : text)
				{
					clean += (c < 0x20 || c == 0x7F) ? ' ' : c;
				}
				return clean;
			}

			// False when any value is a NaN or an infinity: a scale measured from one would be NaN
			// too, and the header would be full of literals that do not compile
			inline bool all_finite(const std::vector<float> &values)
			{
				for (const float value : values)
				{
					if (!std::isfinite(value))
					{
						return false;
					}
				}
				return true;
			}

			// The include guard for an output file name: its base name, upper-cased, with anything
			// that is not a letter or digit turned into an underscore
			inline std::string include_guard(const std::string &file_name)
			{
				const size_t slash = file_name.find_last_of("/\\");
				std::string base = slash == std::string::npos ? file_name : file_name.substr(slash + 1);
				const size_t dot = base.find_last_of('.');
				if (dot != std::string::npos && dot > 0)
				{
					base = base.substr(0, dot);
				}
				std::string guard;
				for (const char c : base)
				{
					if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
					{
						guard += static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
					}
					else
					{
						guard += (c >= '0' && c <= '9') ? c : '_';
					}
				}
				if (guard.empty() || (guard[0] >= '0' && guard[0] <= '9'))
				{
					guard = "NEUTRON_" + guard;
				}
				return guard + "_H";
			}

			inline std::string literal(int8_t value) { return std::to_string(static_cast<int>(value)); }
			inline std::string literal(uint8_t value) { return std::to_string(static_cast<unsigned>(value)); }
			inline std::string literal(int16_t value) { return std::to_string(static_cast<int>(value)); }
			inline std::string literal(uint16_t value) { return std::to_string(static_cast<unsigned>(value)); }
			inline std::string literal(int32_t value) { return std::to_string(static_cast<long>(value)); }
			inline std::string literal(int64_t value) { return std::to_string(static_cast<long long>(value)); }

			// One table, sixteen values to a line
			template <typename T>
			inline void write_table(std::ostringstream &out, const std::string &name, const char *type_name, const std::vector<T> &values)
			{
				out << "static const " << type_name << " " << name << "[] NEUTRON_MODEL_PROGMEM = {";
				for (size_t i = 0; i < values.size(); i++)
				{
					out << (i % 16 == 0 ? "\n\t" : " ") << literal(values[i]);
					if (i + 1 < values.size())
					{
						out << ",";
					}
				}
				out << "\n};\n\n";
			}

			template <int WeightBits>
			inline const char *code_type_name()
			{
				return WeightBits == 16 ? "int16_t" : "int8_t";
			}
			template <int WeightBits>
			inline const char *weight_type_name()
			{
				return WeightBits == 16 ? "int16_t" : (WeightBits == 8 ? "int8_t" : "uint8_t");
			}
			template <int WeightBits>
			inline const char *accumulator_type_name()
			{
				return WeightBits == 16 ? "int64_t" : "int32_t";
			}
			template <int WeightBits>
			inline const char *multiplier_type_name()
			{
				return WeightBits == 16 ? "int64_t" : "uint16_t";
			}
		}

		namespace detail
		{
			// Quantises the network, checks that the kernel can hold it, and writes the header text
			template <int WeightBits>
			inline bool make_header_as(const neutron::network &net, const std::vector<std::vector<float>> &calibration, const std::vector<std::vector<float>> &vectors, const header_options &options, std::string &out, std::string &error, header_stats *stats)
			{
				typedef neutron::quantised_model<WeightBits> model_type;
				typedef typename model_type::code_type code_type;

				// Nothing downstream survives a NaN or an infinity: the scales would be NaN too and
				// the header would be full of literals that do not compile
				for (size_t l = 0; l < net.layers.size(); l++)
				{
					if (!all_finite(net.layers[l].weights) || !all_finite(net.layers[l].biases))
					{
						error = "layer " + std::to_string(l) + " has a weight or bias that is not finite";
						return false;
					}
				}
				for (size_t s = 0; s < calibration.size(); s++)
				{
					if (!all_finite(calibration[s]))
					{
						error = "calibration sample " + std::to_string(s) + " has a value that is not finite";
						return false;
					}
				}
				for (size_t v = 0; v < vectors.size(); v++)
				{
					if (!all_finite(vectors[v]))
					{
						error = "golden vector " + std::to_string(v) + " has a value that is not finite";
						return false;
					}
				}
				if (options.has_calibration)
				{
					if (!std::isfinite(options.temperature) || options.temperature <= 0.0f)
					{
						error = "the calibration temperature must be finite and positive";
						return false;
					}
					if (!all_finite(options.bias))
					{
						error = "the calibration bias has a value that is not finite";
						return false;
					}
				}

				model_type model;
				if (!model.build(net, calibration))
				{
					error = "the network could not be quantised (the quantised model printed the reason above)";
					return false;
				}
				const bool softmax_output = model.has_softmax_output();

				uint16_t widest = 0;
				for (size_t i = 0; i < model.layer_count(); i++)
				{
					const typename model_type::layer &current = model.layer_at(i);
					if (current.input_size == 0 || current.output_size == 0)
					{
						error = "layer " + std::to_string(i) + " has no inputs or outputs";
						return false;
					}
					if (current.input_size > 32767 || current.output_size > 32767)
					{
						error = "layer " + std::to_string(i) + " is wider than the MCU kernel's 16 bit sizes allow";
						return false;
					}
					if (current.output_size > widest)
					{
						widest = static_cast<uint16_t>(current.output_size);
					}
				}
				for (size_t v = 0; v < vectors.size(); v++)
				{
					if (vectors[v].size() != model.input_size())
					{
						error = "golden vector " + std::to_string(v) + " does not match the network's input size";
						return false;
					}
				}

				// Golden vectors: the quantised inputs, and the codes the desktop model produces for them
				std::vector<code_type> vector_inputs(vectors.size() * model.input_size());
				std::vector<code_type> vector_outputs(vectors.size() * model.output_size());
				if (stats != nullptr)
				{
					stats->table_bytes = static_cast<uint32_t>(model.weight_bytes());
					stats->vector_bytes = static_cast<uint32_t>((vector_inputs.size() + vector_outputs.size()) * sizeof(code_type));
					stats->scratch_bytes = static_cast<uint32_t>(model.scratch_size() * sizeof(code_type));
				}
				if (!vectors.empty())
				{
					std::vector<code_type> scratch(model.scratch_size());
					for (size_t v = 0; v < vectors.size(); v++)
					{
						model.quantise_input(vectors[v].data(), &vector_inputs[v * model.input_size()]);
						if (!model.forward(&vector_inputs[v * model.input_size()], &vector_outputs[v * model.output_size()], scratch.data()))
						{
							error = "the quantised model refused a golden vector";
							return false;
						}
						if (stats != nullptr)
						{
							// How far the quantised outputs moved from the float network's, for the report.
							// A softmax model exports logits, so the error is measured after softmax, in
							// probability space, where it is bounded and comparable to the float outputs.
							neutron::network::output reference;
							if (!net.forward_pass(vectors[v], reference))
							{
								error = "the float network refused golden vector " + std::to_string(v);
								return false;
							}
							std::vector<float> quantised(model.output_size());
							for (size_t i = 0; i < model.output_size(); i++)
							{
								quantised[i] = model.dequantise_output(vector_outputs[v * model.output_size() + i]);
							}
							if (softmax_output)
							{
								neutron::helper::softmax(quantised.data(), quantised.size(), quantised.data());
							}
							for (size_t i = 0; i < model.output_size() && i < reference.outputs.size(); i++)
							{
								const float difference = quantised[i] - reference.outputs[i];
								const float magnitude = difference < 0.0f ? -difference : difference;
								if (magnitude > stats->worst_output_error)
								{
									stats->worst_output_error = magnitude;
								}
							}
						}
					}
				}

				std::string architecture = std::to_string(model.input_size());
				for (size_t i = 0; i < model.layer_count(); i++)
				{
					architecture += "-" + std::to_string(model.layer_at(i).output_size);
				}

				std::ostringstream text;
				text << "// Generated by neutroncli export: " << architecture << " model, " << WeightBits << " bit integer weights and activations.\n";
				if (softmax_output)
				{
					text << "// Output layer: softmax logits. argmax picks the class; apply softmax for probabilities.\n";
				}
				text << "// Include after neutron_mcu.hpp, call neutron_model_layers() to fill the layer table, then\n";
				text << "// kernel<NEUTRON_MODEL_WEIGHT_BITS>::forward(). One generated header per sketch.\n";
				if (!options.name.empty())
				{
					text << "// Name: " << comment(options.name) << "\n";
				}
				if (!options.description.empty())
				{
					text << "// Description: " << comment(options.description) << "\n";
				}
				const std::string guard = include_guard(options.file_name);
				text << "#ifndef " << guard << "\n";
				text << "#define " << guard << "\n\n";
				text << "#include <stddef.h>\n#include <stdint.h>\n\n";
				text << "#if defined(__AVR__)\n#include <avr/pgmspace.h>\n#define NEUTRON_MODEL_PROGMEM PROGMEM\n#else\n#define NEUTRON_MODEL_PROGMEM\n#endif\n\n";
				text << "#define NEUTRON_MODEL_WEIGHT_BITS " << WeightBits << "\n";
				text << "#define NEUTRON_MODEL_LAYER_COUNT " << model.layer_count() << "\n";
				text << "#define NEUTRON_MODEL_INPUT_SIZE " << model.input_size() << "\n";
				text << "#define NEUTRON_MODEL_OUTPUT_SIZE " << model.output_size() << "\n";
				text << "#define NEUTRON_MODEL_WIDEST " << widest << "\n";
				text << "#define NEUTRON_MODEL_SCRATCH_SIZE " << (2u * widest) << "\n";
				text << "#define NEUTRON_MODEL_INPUT_SCALE " << c_float(model.input_scale()) << "\n";
				text << "#define NEUTRON_MODEL_OUTPUT_SCALE " << c_float(model.output_scale()) << "\n";
				text << "#define NEUTRON_MODEL_VECTOR_COUNT " << vectors.size() << "\n\n";
				if (options.has_calibration)
				{
					text << "// Calibration: p = softmax(logits / NEUTRON_MODEL_TEMPERATURE + NEUTRON_MODEL_OUTPUT_BIAS[i])\n";
					text << "#define NEUTRON_MODEL_TEMPERATURE " << c_float(options.temperature) << "\n";
					text << "#define NEUTRON_MODEL_OUTPUT_BIAS_COUNT " << options.bias.size() << "\n";
					if (!options.bias.empty())
					{
						text << "static const float NEUTRON_MODEL_OUTPUT_BIAS[] NEUTRON_MODEL_PROGMEM = {";
						for (size_t i = 0; i < options.bias.size(); i++)
						{
							text << (i % 16 == 0 ? "\n\t" : " ") << c_float(options.bias[i]);
							if (i + 1 < options.bias.size())
							{
								text << ",";
							}
						}
						text << "\n};\n";
					}
					text << "\n";
				}

				for (size_t i = 0; i < model.layer_count(); i++)
				{
					const typename model_type::layer &current = model.layer_at(i);
					const std::string prefix = "NEUTRON_MODEL_L" + std::to_string(i) + "_";
					text << "// Layer " << i << ": " << current.input_size << " -> " << current.output_size;
					if (softmax_output && i + 1 == model.layer_count())
					{
						text << " linear (softmax logits)\n";
					}
					else
					{
						text << (current.activation == neutron::helper::activation_type::linear ? " linear" : " relu") << "\n";
					}
					write_table(text, prefix + "WEIGHTS", weight_type_name<WeightBits>(), current.weights);
					write_table(text, prefix + "BIASES", accumulator_type_name<WeightBits>(), current.biases);
					write_table(text, prefix + "MULTIPLIERS", multiplier_type_name<WeightBits>(), current.multipliers);
					write_table(text, prefix + "PRE_SHIFTS", "uint8_t", current.pre_shifts);
					write_table(text, prefix + "POST_SHIFTS", "uint8_t", current.post_shifts);
				}

				if (!vectors.empty())
				{
					text << "// Golden vectors: quantised inputs and the output codes to match, one row per vector\n";
					text << "// (NEUTRON_MODEL_VECTOR_INPUTS[v * NEUTRON_MODEL_INPUT_SIZE + i], and so on)\n";
					write_table(text, "NEUTRON_MODEL_VECTOR_INPUTS", code_type_name<WeightBits>(), vector_inputs);
					write_table(text, "NEUTRON_MODEL_VECTOR_OUTPUTS", code_type_name<WeightBits>(), vector_outputs);
				}

				text << "// Fills the layer table kernel<NEUTRON_MODEL_WEIGHT_BITS>::forward() takes, in order.\n";
				text << "// The table has to hold at least NEUTRON_MODEL_LAYER_COUNT entries; a smaller one does not compile\n";
				text << "template <size_t TableSize>\n";
				text << "static inline void neutron_model_layers(neutron::mcu::layer (&layers)[TableSize])\n{\n";
				text << "\tstatic_assert(TableSize >= NEUTRON_MODEL_LAYER_COUNT, \"the layer table is smaller than NEUTRON_MODEL_LAYER_COUNT\");\n";
				for (size_t i = 0; i < model.layer_count(); i++)
				{
					const typename model_type::layer &current = model.layer_at(i);
					const std::string prefix = "NEUTRON_MODEL_L" + std::to_string(i) + "_";
					const std::string entry = "layers[" + std::to_string(i) + "]";
					text << "\t" << entry << ".weights = " << prefix << "WEIGHTS;\n";
					text << "\t" << entry << ".biases = " << prefix << "BIASES;\n";
					text << "\t" << entry << ".multipliers = " << prefix << "MULTIPLIERS;\n";
					text << "\t" << entry << ".pre_shifts = " << prefix << "PRE_SHIFTS;\n";
					text << "\t" << entry << ".post_shifts = " << prefix << "POST_SHIFTS;\n";
					text << "\t" << entry << ".input_size = " << current.input_size << ";\n";
					text << "\t" << entry << ".output_size = " << current.output_size << ";\n";
					text << "\t" << entry << ".activation = " << (current.activation == neutron::helper::activation_type::linear ? 1 : 0) << ";\n";
				}
				text << "}\n\n#endif\n";
				out = text.str();
				return true;
			}
		}

		// Emits the header text for `net` into `out`: `calibration` sets the scales (at least one
		// sample), `vectors` (which may be empty) become the golden vectors. Returns false with the
		// reason in `error` when the network or the options are unusable, leaving `out` empty. When
		// `stats` is not null it is filled with the tables' and scratch's byte counts and the worst
		// output error against the float network on the golden vectors.
		inline bool make_header(const neutron::network &net,
								const std::vector<std::vector<float>> &calibration,
								const std::vector<std::vector<float>> &vectors,
								const header_options &options,
								std::string &out,
								std::string &error,
								header_stats *stats = nullptr)
		{
			out.clear();
			error.clear();
			if (stats != nullptr)
			{
				*stats = header_stats{};
			}
			switch (options.weight_bits)
			{
			case 4:
				return detail::make_header_as<4>(net, calibration, vectors, options, out, error, stats);
			case 8:
				return detail::make_header_as<8>(net, calibration, vectors, options, out, error, stats);
			case 16:
				return detail::make_header_as<16>(net, calibration, vectors, options, out, error, stats);
			default:
				error = "weight bits must be 4, 8 or 16";
				return false;
			}
		}
	}
}

#endif
