#ifndef REPORT_HPP
#define REPORT_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>
#include "neutron.hpp"
#include "dataset.hpp"

/*
	Evaluation, calibration and machine readable reporting for Neutron models.

	`evaluation` scores a network over a labelled CSV: mean loss (cross-entropy for a softmax
	output, mean squared error otherwise), accuracy, confusion matrix and per-class precision,
	recall, f1 and support. `fit_calibration` fits a temperature and per-class bias by minimising
	cross-entropy on held-out logits, and `model_json` dumps a .neu file's metadata, architecture
	and tensor map as JSON. Nothing here changes the core library.
*/
namespace neutron
{
	namespace reporting
	{
		// CRC-32 and byte length of a file's raw bytes, used to fingerprint the training dataset
		inline bool file_fingerprint(const char *location, uint32_t &crc, uint64_t &bytes)
		{
			std::ifstream file(location, std::ios::binary | std::ios::ate);
			if (!file.is_open())
			{
				return false;
			}
			const std::streamoff length = file.tellg();
			if (length < 0)
			{
				return false;
			}
			std::vector<uint8_t> data(static_cast<size_t>(length));
			file.seekg(0, std::ios::beg);
			if (length > 0)
			{
				file.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size()));
			}
			if (!file)
			{
				return false;
			}
			crc = neutron::binary::crc32(data.data(), data.size());
			bytes = static_cast<uint64_t>(data.size());
			return true;
		}

		inline size_t argmax(const std::vector<float> &values)
		{
			size_t best = 0;
			for (size_t i = 1; i < values.size(); i++)
			{
				if (values[i] > values[best])
				{
					best = i;
				}
			}
			return best;
		}

		struct evaluation
		{
			size_t samples = 0;
			size_t correct = 0;
			double mean_loss = 0.0;
			double accuracy = 0.0;
			size_t classes = 0;
			std::vector<uint32_t> confusion; // row = expected class, column = predicted class
			std::vector<uint32_t> support;   // expected count per class
			std::vector<double> precision;
			std::vector<double> recall;
			std::vector<double> f1;
		};

		/*
			Scores `net` over `data`. A single output is treated as a two class classifier on a
			0.5 threshold, so its confusion matrix is 2x2. With use_calibration the last layer's
			logits (pre-activations for a softmax output, outputs otherwise) go through
			softmax(logits / temperature + bias) from `calibration_info` before loss and prediction.
		*/
		inline bool evaluate(const neutron::network &net, const neutron::data::dataset &data,
							 const neutron::binary::model_info *calibration_info, bool use_calibration,
							 evaluation &out, std::string &error)
		{
			out = evaluation{};
			error.clear();
			if (net.layers.empty())
			{
				error = "the network has no layers";
				return false;
			}
			const size_t input_size = net.layers.front().input_size;
			const size_t output_size = net.layers.back().output_size;
			if (data.inputs.empty() || data.inputs.size() != data.targets.size())
			{
				error = "the dataset is empty or malformed";
				return false;
			}

			float temperature = 1.0f;
			std::vector<float> bias(output_size, 0.0f);
			if (use_calibration)
			{
				if (calibration_info == nullptr || !calibration_info->has_calibration)
				{
					error = "the model has no calibration metadata";
					return false;
				}
				if (output_size < 2)
				{
					error = "calibration needs at least two outputs";
					return false;
				}
				if (!std::isfinite(calibration_info->temperature) || calibration_info->temperature <= 0.0f)
				{
					error = "the calibration temperature is not valid";
					return false;
				}
				temperature = calibration_info->temperature;
				if (!calibration_info->bias.empty())
				{
					if (calibration_info->bias.size() != output_size)
					{
						error = "the calibration bias does not match the output size";
						return false;
					}
					bias = calibration_info->bias;
				}
			}

			const size_t classes = output_size == 1 ? 2 : output_size;
			out.classes = classes;
			out.confusion.assign(classes * classes, 0);
			out.support.assign(classes, 0);
			out.precision.assign(classes, 0.0);
			out.recall.assign(classes, 0.0);
			out.f1.assign(classes, 0.0);

			neutron::network::output result;
			double total_loss = 0.0;
			size_t correct = 0;
			std::vector<float> logits;
			std::vector<float> calibrated;
			std::vector<float> probabilities;
			for (size_t s = 0; s < data.inputs.size(); s++)
			{
				const std::vector<float> &target = data.targets[s];
				if (data.inputs[s].size() != input_size || target.size() != output_size)
				{
					error = "sample " + std::to_string(s) + " does not match the network";
					return false;
				}
				if (!net.forward_pass(data.inputs[s], result))
				{
					error = "the network refused sample " + std::to_string(s);
					return false;
				}

				float sample_loss = 0.0f;
				size_t predicted = 0;
				size_t expected = 0;
				if (use_calibration)
				{
					logits.assign(output_size, 0.0f);
					if (net.layers.back().activation == neutron::helper::activation_type::softmax)
					{
						if (result.pre_activations.size() < output_size)
						{
							error = "the forward pass did not keep the output logits";
							return false;
						}
						const float *pre = result.pre_activations.data() + result.pre_activations.size() - output_size;
						for (size_t j = 0; j < output_size; j++)
						{
							logits[j] = pre[j];
						}
					}
					else
					{
						logits = result.outputs;
					}
					calibrated.resize(output_size);
					for (size_t j = 0; j < output_size; j++)
					{
						calibrated[j] = logits[j] / temperature + bias[j];
					}
					probabilities.assign(calibrated.begin(), calibrated.end());
					neutron::helper::softmax(probabilities.data(), probabilities.size(), probabilities.data());
					sample_loss = neutron::helper::cross_entropy(calibrated.data(), target.data(), output_size);
					if (sample_loss < 0.0f)
					{
						error = "the calibrated loss could not be computed for sample " + std::to_string(s);
						return false;
					}
					predicted = argmax(probabilities);
					expected = argmax(target);
				}
				else
				{
					sample_loss = net.sample_loss(result, target);
					if (sample_loss < 0.0f)
					{
						error = "the loss could not be computed for sample " + std::to_string(s);
						return false;
					}
					if (output_size == 1)
					{
						predicted = result.outputs[0] >= 0.5f ? 1 : 0;
						expected = target[0] >= 0.5f ? 1 : 0;
					}
					else
					{
						predicted = argmax(result.outputs);
						expected = argmax(target);
					}
				}

				total_loss += static_cast<double>(sample_loss);
				out.support[expected]++;
				out.confusion[expected * classes + predicted]++;
				if (predicted == expected)
				{
					correct++;
				}
			}

			out.samples = data.inputs.size();
			out.correct = correct;
			out.mean_loss = total_loss / static_cast<double>(out.samples);
			out.accuracy = static_cast<double>(correct) / static_cast<double>(out.samples);
			for (size_t c = 0; c < classes; c++)
			{
				const uint32_t true_positive = out.confusion[c * classes + c];
				uint32_t predicted_count = 0;
				for (size_t r = 0; r < classes; r++)
				{
					predicted_count += out.confusion[r * classes + c];
				}
				out.precision[c] = predicted_count > 0 ? static_cast<double>(true_positive) / static_cast<double>(predicted_count) : 0.0;
				out.recall[c] = out.support[c] > 0 ? static_cast<double>(true_positive) / static_cast<double>(out.support[c]) : 0.0;
				out.f1[c] = (out.precision[c] + out.recall[c] > 0.0)
								? 2.0 * out.precision[c] * out.recall[c] / (out.precision[c] + out.recall[c])
								: 0.0;
			}
			return true;
		}

		struct calibration_fit
		{
			float temperature = 1.0f;
			std::vector<float> bias; // one per output; bias[0] is fixed at 0 (softmax gauge)
			double loss_before = 0.0;
			double loss_after = 0.0;
			double accuracy_before = 0.0;
			double accuracy_after = 0.0;
		};

		// Gaussian elimination with partial pivoting, for the small Newton systems below
		inline bool solve_linear(std::vector<double> matrix, std::vector<double> rhs, size_t n, std::vector<double> &out)
		{
			out.assign(n, 0.0);
			for (size_t column = 0; column < n; column++)
			{
				size_t pivot = column;
				double best = std::fabs(matrix[column * n + column]);
				for (size_t row = column + 1; row < n; row++)
				{
					const double value = std::fabs(matrix[row * n + column]);
					if (value > best)
					{
						best = value;
						pivot = row;
					}
				}
				if (best < 1e-15)
				{
					return false;
				}
				if (pivot != column)
				{
					for (size_t c = 0; c < n; c++)
					{
						std::swap(matrix[column * n + c], matrix[pivot * n + c]);
					}
					std::swap(rhs[column], rhs[pivot]);
				}
				const double diagonal = matrix[column * n + column];
				for (size_t row = column + 1; row < n; row++)
				{
					const double factor = matrix[row * n + column] / diagonal;
					if (factor == 0.0)
					{
						continue;
					}
					for (size_t c = column; c < n; c++)
					{
						matrix[row * n + c] -= factor * matrix[column * n + c];
					}
					rhs[row] -= factor * rhs[column];
				}
			}
			for (size_t row = n; row-- > 0;)
			{
				double sum = rhs[row];
				for (size_t c = row + 1; c < n; c++)
				{
					sum -= matrix[row * n + c] * out[c];
				}
				out[row] = sum / matrix[row * n + row];
			}
			return true;
		}

		/*
			Fits p = softmax(z / temperature + bias) on the logits of `net` over `data` by
			minimising cross-entropy. The problem is convex in (1 / temperature, bias) (a small L2
			pull towards temperature 1 and zero bias keeps separable data from running away), so a
			damped Newton method with a line search converges quickly; bias[0] is pinned to zero
			because softmax ignores a constant added to every class. Needs at least two outputs. The
			network's last layer may be linear (logits are its outputs) or softmax (logits are its
			pre-activations).
		*/
		inline bool fit_calibration(const neutron::network &net, const neutron::data::dataset &data, calibration_fit &out, std::string &error)
		{
			out = calibration_fit{};
			error.clear();
			if (net.layers.empty())
			{
				error = "the network has no layers";
				return false;
			}
			const size_t input_size = net.layers.front().input_size;
			const size_t output_size = net.layers.back().output_size;
			if (output_size < 2)
			{
				error = "calibration needs at least two outputs (a single output is already a calibrated probability)";
				return false;
			}
			if (data.inputs.empty() || data.inputs.size() != data.targets.size())
			{
				error = "the dataset is empty or malformed";
				return false;
			}

			std::vector<std::vector<float>> logits;
			std::vector<std::vector<float>> targets;
			logits.reserve(data.inputs.size());
			targets.reserve(data.inputs.size());
			neutron::network::output result;
			for (size_t s = 0; s < data.inputs.size(); s++)
			{
				if (data.inputs[s].size() != input_size || data.targets[s].size() != output_size)
				{
					error = "sample " + std::to_string(s) + " does not match the network";
					return false;
				}
				if (!net.forward_pass(data.inputs[s], result))
				{
					error = "the network refused sample " + std::to_string(s);
					return false;
				}
				std::vector<float> row(output_size);
				if (net.layers.back().activation == neutron::helper::activation_type::softmax)
				{
					if (result.pre_activations.size() < output_size)
					{
						error = "the forward pass did not keep the output logits";
						return false;
					}
					const float *pre = result.pre_activations.data() + result.pre_activations.size() - output_size;
					for (size_t j = 0; j < output_size; j++)
					{
						row[j] = pre[j];
					}
				}
				else
				{
					row = result.outputs;
				}
				logits.push_back(std::move(row));
				targets.push_back(data.targets[s]);
			}

			// theta[0] is a = 1 / temperature, theta[j] (j >= 1) is bias[j]; bias[0] stays zero
			const size_t d = output_size;
			std::vector<double> scores(output_size);
			std::vector<double> probabilities(output_size);

			// A small pull towards temperature 1 and zero bias keeps a perfectly separable
			// calibration set from driving the temperature and biases to their extremes
			const double regularization = 1e-3;
			auto compute = [&](const std::vector<double> &theta, std::vector<double> &gradient, std::vector<double> &hessian, bool derivatives) -> double
			{
				if (derivatives)
				{
					gradient.assign(d, 0.0);
					hessian.assign(d * d, 0.0);
				}
				double total = 0.0;
				for (size_t s = 0; s < logits.size(); s++)
				{
					const std::vector<float> &z = logits[s];
					const std::vector<float> &y = targets[s];
					double maximum = -1e300;
					for (size_t j = 0; j < output_size; j++)
					{
						const double bias = j == 0 ? 0.0 : theta[j];
						scores[j] = theta[0] * static_cast<double>(z[j]) + bias;
						if (scores[j] > maximum)
						{
							maximum = scores[j];
						}
					}
					double sum = 0.0;
					for (size_t j = 0; j < output_size; j++)
					{
						probabilities[j] = std::exp(scores[j] - maximum);
						sum += probabilities[j];
					}
					const double inverse = 1.0 / sum;
					const double log_sum = maximum + std::log(sum);
					double target_score = 0.0;
					for (size_t j = 0; j < output_size; j++)
					{
						probabilities[j] *= inverse;
						target_score += static_cast<double>(y[j]) * scores[j];
					}
					total += log_sum - target_score;

					if (!derivatives)
					{
						continue;
					}
					double mean_z = 0.0;
					double mean_z2 = 0.0;
					double target_z = 0.0;
					for (size_t j = 0; j < output_size; j++)
					{
						const double zj = static_cast<double>(z[j]);
						mean_z += probabilities[j] * zj;
						mean_z2 += probabilities[j] * zj * zj;
						target_z += static_cast<double>(y[j]) * zj;
					}
					gradient[0] += mean_z - target_z;
					hessian[0] += mean_z2 - mean_z * mean_z; // (0, 0): variance of z under p
					for (size_t j = 1; j < output_size; j++)
					{
						gradient[j] += probabilities[j] - static_cast<double>(y[j]);
						const double covariance = probabilities[j] * (static_cast<double>(z[j]) - mean_z);
						hessian[j] += covariance;     // (0, j)
						hessian[j * d] += covariance; // (j, 0)
					}
					for (size_t p = 1; p < output_size; p++)
					{
						for (size_t q = p; q < output_size; q++)
						{
							const double value = p == q ? probabilities[p] * (1.0 - probabilities[p]) : -probabilities[p] * probabilities[q];
							hessian[p * d + q] += value;
							if (p != q)
							{
								hessian[q * d + p] += value;
							}
						}
					}
				}
				// Same convention as network::sample_loss: the full cross-entropy divided by the
				// output count, so the reported before/after losses match eval's loss
				const double inverse_count = 1.0 / (static_cast<double>(logits.size()) * static_cast<double>(output_size));
				double penalty = regularization * (theta[0] - 1.0) * (theta[0] - 1.0);
				for (size_t j = 1; j < d; j++)
				{
					penalty += regularization * theta[j] * theta[j];
				}
				if (derivatives)
				{
					for (double &value : gradient)
					{
						value *= inverse_count;
					}
					for (double &value : hessian)
					{
						value *= inverse_count;
					}
					gradient[0] += 2.0 * regularization * (theta[0] - 1.0);
					hessian[0] += 2.0 * regularization;
					for (size_t j = 1; j < d; j++)
					{
						gradient[j] += 2.0 * regularization * theta[j];
						hessian[j * d + j] += 2.0 * regularization;
					}
				}
				return total * inverse_count + penalty;
			};

			const double a_min = 0.05; // temperature 20
			const double a_max = 20.0; // temperature 0.05
			std::vector<double> theta(d, 0.0);
			theta[0] = 1.0;
			std::vector<double> gradient;
			std::vector<double> hessian;
			const double loss_before = compute(theta, gradient, hessian, false);
			double best_loss = loss_before;
			std::vector<double> best_theta = theta;

			for (int iteration = 0; iteration < 60; iteration++)
			{
				const double current = compute(theta, gradient, hessian, true);
				if (current < best_loss)
				{
					best_loss = current;
					best_theta = theta;
				}
				double trace = 0.0;
				for (size_t i = 0; i < d; i++)
				{
					trace += hessian[i * d + i];
				}
				double ridge = 1e-9 * (1.0 + trace);
				std::vector<double> delta(d, 0.0);
				std::vector<double> neg_gradient(d, 0.0);
				for (size_t i = 0; i < d; i++)
				{
					neg_gradient[i] = -gradient[i];
				}
				bool solved = false;
				for (int attempt = 0; attempt < 10 && !solved; attempt++)
				{
					std::vector<double> damped = hessian;
					for (size_t i = 0; i < d; i++)
					{
						damped[i * d + i] += ridge;
					}
					solved = solve_linear(damped, neg_gradient, d, delta);
					if (!solved)
					{
						ridge *= 10.0;
					}
				}
				if (!solved)
				{
					break;
				}
				double largest_step = 0.0;
				for (const double value : delta)
				{
					largest_step = std::max(largest_step, std::fabs(value));
				}
				if (largest_step < 1e-10)
				{
					break;
				}

				double step = 1.0;
				bool accepted = false;
				std::vector<double> trial(d);
				for (int line = 0; line < 40; line++)
				{
					for (size_t i = 0; i < d; i++)
					{
						trial[i] = theta[i] + step * delta[i];
					}
					trial[0] = std::min(a_max, std::max(a_min, trial[0]));
					const double candidate = compute(trial, gradient, hessian, false);
					if (candidate < current - 1e-12)
					{
						theta = trial;
						accepted = true;
						break;
					}
					step *= 0.5;
				}
				if (!accepted)
				{
					break;
				}
			}
			const double final_loss = compute(theta, gradient, hessian, false);
			if (final_loss < best_loss)
			{
				best_loss = final_loss;
				best_theta = theta;
			}

			const double a = best_theta[0] > 0.0 ? best_theta[0] : 1.0;
			out.temperature = static_cast<float>(1.0 / a);
			out.bias.assign(output_size, 0.0f);
			for (size_t j = 1; j < output_size; j++)
			{
				out.bias[j] = static_cast<float>(best_theta[j]);
			}
			double best_penalty = regularization * (best_theta[0] - 1.0) * (best_theta[0] - 1.0);
			for (size_t j = 1; j < d; j++)
			{
				best_penalty += regularization * best_theta[j] * best_theta[j];
			}
			out.loss_before = loss_before;
			out.loss_after = best_loss - best_penalty;

			size_t correct_before = 0;
			size_t correct_after = 0;
			for (size_t s = 0; s < logits.size(); s++)
			{
				const size_t expected = argmax(targets[s]);
				if (argmax(logits[s]) == expected)
				{
					correct_before++;
				}
				double best_value = -1e300;
				size_t predicted = 0;
				for (size_t j = 0; j < output_size; j++)
				{
					const double value = a * static_cast<double>(logits[s][j]) + (j == 0 ? 0.0 : best_theta[j]);
					if (value > best_value)
					{
						best_value = value;
						predicted = j;
					}
				}
				if (predicted == expected)
				{
					correct_after++;
				}
			}
			out.accuracy_before = static_cast<double>(correct_before) / static_cast<double>(logits.size());
			out.accuracy_after = static_cast<double>(correct_after) / static_cast<double>(logits.size());
			return true;
		}

		// Escapes a byte string for a JSON string literal; bytes above 0x7F pass through as UTF-8
		inline std::string json_escape(const std::string &text)
		{
			static const char hex[] = "0123456789abcdef";
			std::string out;
			out.reserve(text.size() + 8);
			for (const unsigned char c : text)
			{
				switch (c)
				{
				case '"':
					out += "\\\"";
					break;
				case '\\':
					out += "\\\\";
					break;
				case '\b':
					out += "\\b";
					break;
				case '\f':
					out += "\\f";
					break;
				case '\n':
					out += "\\n";
					break;
				case '\r':
					out += "\\r";
					break;
				case '\t':
					out += "\\t";
					break;
				default:
					if (c < 0x20)
					{
						out += "\\u00";
						out += hex[c >> 4];
						out += hex[c & 0x0F];
					}
					else
					{
						out += static_cast<char>(c);
					}
					break;
				}
			}
			return out;
		}

		inline std::string json_string(const std::string &text)
		{
			return "\"" + json_escape(text) + "\"";
		}

		// A finite number in the classic locale; non-finite values become JSON null
		inline std::string json_number(double value, int precision = 9)
		{
			if (!std::isfinite(value))
			{
				return "null";
			}
			std::ostringstream text;
			text.imbue(std::locale::classic());
			text << std::setprecision(precision) << value;
			return text.str();
		}

		// A metric for human readable tables: six decimal places, classic locale
		inline std::string fixed_number(double value, int precision = 6)
		{
			if (!std::isfinite(value))
			{
				return "n/a";
			}
			std::ostringstream text;
			text.imbue(std::locale::classic());
			text << std::fixed << std::setprecision(precision) << value;
			return text.str();
		}

		/*
			Builds a JSON description of a .neu file: format, ECC, architecture, every metadata
			field and the tensor map. The weights themselves stay in the file; their type, size,
			scale and checksum are listed. Returns false with `error` set when the file is not a
			valid v3 image.
		*/
		inline bool model_json(const char *location, std::string &out, std::string &error)
		{
			out.clear();
			error.clear();
			neutron::binary::image view;
			if (!view.load(location))
			{
				error = "not a readable v3 neutron file";
				return false;
			}
			if (!view.verify())
			{
				error = "the file failed checksums or error correction";
				return false;
			}
			neutron::binary::model_info info;
			if (!neutron::binary::read_model_info(location, info))
			{
				error = "the metadata could not be read";
				return false;
			}
			uint32_t input_size = 0;
			std::vector<neutron::binary::layer_info> layers;
			if (!neutron::binary::read_architecture(view.metadata(), view.head.meta_size, input_size, layers))
			{
				error = "the architecture metadata could not be read";
				return false;
			}
			const uint32_t output_size = layers.empty() ? 0 : layers.back().output_size;

			std::ostringstream text;
			text.imbue(std::locale::classic());
			text << "{\n";
			text << "  \"format\": \"neutron-v3\",\n";
			text << "  \"format_version\": " << view.head.version << ",\n";
			text << "  \"file_bytes\": " << static_cast<unsigned long long>(view.head.file_size) << ",\n";
			text << "  \"ecc\": {\"scheme\": \"" << (view.head.ecc_scheme == neutron::binary::ecc_reed_solomon ? "reed-solomon" : "none")
				 << "\", \"strength\": " << static_cast<unsigned>(view.head.ecc_strength) << "},\n";
			text << "  \"architecture\": {\n";
			text << "    \"input_size\": " << input_size << ",\n";
			text << "    \"output_size\": " << output_size << ",\n";
			text << "    \"layers\": [";
			for (size_t i = 0; i < layers.size(); i++)
			{
				const neutron::binary::layer_info &layer = layers[i];
				text << (i == 0 ? "\n" : ",\n");
				text << "      {\"index\": " << i << ", \"input_size\": " << layer.input_size << ", \"output_size\": " << layer.output_size
					 << ", \"activation\": " << json_string(neutron::helper::activation_name(static_cast<neutron::helper::activation_type>(layer.activation))) << "}";
			}
			text << (layers.empty() ? "]\n" : "\n    ]\n");
			text << "  },\n";
			text << "  \"metadata\": {\n";
			text << "    \"name\": " << json_string(info.name) << ",\n";
			text << "    \"description\": " << json_string(info.description) << ",\n";
			text << "    \"license\": " << json_string(info.license) << ",\n";
			text << "    \"producer\": " << json_string(info.producer) << ",\n";
			text << "    \"created\": " << static_cast<unsigned long long>(info.created) << ",\n";
			if (info.has_training)
			{
				text << "    \"training\": {\"seed\": " << info.training.seed << ", \"epochs\": " << info.training.epochs
					 << ", \"learning_rate\": " << json_number(info.training.learning_rate)
					 << ", \"final_loss\": " << json_number(info.training.final_loss)
					 << ", \"samples\": " << info.training.samples << "},\n";
			}
			else
			{
				text << "    \"training\": null,\n";
			}
			text << "    \"labels\": [";
			for (size_t i = 0; i < info.labels.size(); i++)
			{
				text << (i == 0 ? "" : ", ") << json_string(info.labels[i]);
			}
			text << "],\n";
			text << "    \"preprocessing\": " << json_string(info.preprocessing) << ",\n";
			if (info.has_dataset)
			{
				text << "    \"dataset\": {\"crc32\": " << info.dataset_crc32 << ", \"bytes\": " << static_cast<unsigned long long>(info.dataset_bytes) << "},\n";
			}
			else
			{
				text << "    \"dataset\": null,\n";
			}
			if (info.has_calibration)
			{
				text << "    \"calibration\": {\"temperature\": " << json_number(info.temperature) << ", \"bias\": [";
				for (size_t i = 0; i < info.bias.size(); i++)
				{
					text << (i == 0 ? "" : ", ") << json_number(info.bias[i]);
				}
				text << "]}\n";
			}
			else
			{
				text << "    \"calibration\": null\n";
			}
			text << "  },\n";
			text << "  \"tensors\": [";
			for (uint32_t i = 0; i < view.head.map_count; i++)
			{
				neutron::binary::tensor_entry entry;
				if (!view.entry_at(i, entry))
				{
					error = "a tensor map entry could not be read";
					return false;
				}
				text << (i == 0 ? "\n" : ",\n");
				text << "    {\"index\": " << i << ", \"layer\": " << entry.layer
					 << ", \"role\": " << json_string(neutron::binary::role_name(entry.role))
					 << ", \"dtype\": " << json_string(neutron::binary::dtype_name(entry.type))
					 << ", \"elements\": " << entry.elements << ", \"bytes\": " << entry.size
					 << ", \"offset\": " << entry.offset << ", \"crc32\": " << entry.crc32
					 << ", \"scale\": " << json_number(entry.scale) << ", \"zero_point\": " << entry.zero_point << "}";
			}
			text << (view.head.map_count == 0 ? "]\n" : "\n  ]\n");
			text << "}\n";
			out = text.str();
			return true;
		}

		// The name to show for class `index`: the model's labels when they fit, else the number
		inline std::string class_label(const neutron::binary::model_info &info, size_t classes, size_t index)
		{
			if (info.labels.size() == classes)
			{
				return info.labels[index];
			}
			return std::to_string(index);
		}

		// Human readable evaluation report: loss, accuracy, confusion matrix and per-class scores
		inline std::string format_evaluation(const evaluation &result, const neutron::binary::model_info &info)
		{
			const size_t classes = result.classes;
			size_t width = 6;
			for (const double count : result.confusion)
			{
				const std::string digits = std::to_string(count);
				width = std::max(width, digits.size() + 1);
			}

			std::ostringstream text;
			text.imbue(std::locale::classic());
			text << "samples: " << result.samples << "\n";
			text << "loss: " << fixed_number(result.mean_loss) << "\n";
			text << "accuracy: " << fixed_number(result.accuracy) << " (" << result.correct << "/" << result.samples << ")\n";
			text << "confusion matrix (rows = expected, columns = predicted):\n";
			text << std::setw(14) << std::left << " " << std::right;
			for (size_t c = 0; c < classes; c++)
			{
				text << std::setw(width) << c;
			}
			text << "\n";
			for (size_t r = 0; r < classes; r++)
			{
				const std::string row_name = "expected " + std::to_string(r);
				text << std::setw(14) << std::left << row_name << std::right;
				for (size_t c = 0; c < classes; c++)
				{
					text << std::setw(width) << result.confusion[r * classes + c];
				}
				text << "\n";
			}
			text << "per class:\n";
			for (size_t c = 0; c < classes; c++)
			{
				text << "  " << c << " " << class_label(info, classes, c)
					 << "  precision " << fixed_number(result.precision[c], 4)
					 << "  recall " << fixed_number(result.recall[c], 4)
					 << "  f1 " << fixed_number(result.f1[c], 4)
					 << "  support " << result.support[c] << "\n";
			}
			return text.str();
		}

		// The same evaluation as one JSON object, for scripts and dashboards
		inline std::string evaluation_json(const evaluation &result, const neutron::binary::model_info &info, bool calibrated)
		{
			std::ostringstream text;
			text.imbue(std::locale::classic());
			text << "{\n";
			text << "  \"calibrated\": " << (calibrated ? "true" : "false") << ",\n";
			text << "  \"samples\": " << result.samples << ",\n";
			text << "  \"correct\": " << result.correct << ",\n";
			text << "  \"loss\": " << json_number(result.mean_loss) << ",\n";
			text << "  \"accuracy\": " << json_number(result.accuracy) << ",\n";
			text << "  \"confusion\": [";
			for (size_t r = 0; r < result.classes; r++)
			{
				text << (r == 0 ? "[" : ", [");
				for (size_t c = 0; c < result.classes; c++)
				{
					text << (c == 0 ? "" : ", ") << result.confusion[r * result.classes + c];
				}
				text << "]";
			}
			text << "],\n";
			text << "  \"classes\": [";
			for (size_t c = 0; c < result.classes; c++)
			{
				text << (c == 0 ? "\n" : ",\n");
				text << "    {\"index\": " << c << ", \"label\": " << json_string(class_label(info, result.classes, c))
					 << ", \"precision\": " << json_number(result.precision[c])
					 << ", \"recall\": " << json_number(result.recall[c])
					 << ", \"f1\": " << json_number(result.f1[c])
					 << ", \"support\": " << result.support[c] << "}";
			}
			text << (result.classes == 0 ? "]\n" : "\n  ]\n");
			text << "}\n";
			return text.str();
		}

		// Reads the weight and bias dtypes of a file when every tensor of each role agrees
		inline bool detect_storage_dtypes(const char *location, neutron::binary::dtype &weights, neutron::binary::dtype &biases)
		{
			neutron::binary::image view;
			if (!view.load(location))
			{
				return false;
			}
			bool have_weights = false;
			bool have_biases = false;
			bool uniform = true;
			neutron::binary::dtype first_weights = neutron::binary::dtype::fp32;
			neutron::binary::dtype first_biases = neutron::binary::dtype::fp32;
			for (uint32_t i = 0; i < view.head.map_count; i++)
			{
				neutron::binary::tensor_entry entry;
				if (!view.entry_at(i, entry))
				{
					return false;
				}
				const neutron::binary::dtype type = static_cast<neutron::binary::dtype>(entry.type);
				if (entry.role == static_cast<uint8_t>(neutron::binary::role::weights))
				{
					if (!have_weights)
					{
						first_weights = type;
						have_weights = true;
					}
					else if (type != first_weights)
					{
						uniform = false;
					}
				}
				else if (entry.role == static_cast<uint8_t>(neutron::binary::role::biases))
				{
					if (!have_biases)
					{
						first_biases = type;
						have_biases = true;
					}
					else if (type != first_biases)
					{
						uniform = false;
					}
				}
			}
			if (!have_weights || !have_biases || !uniform)
			{
				return false;
			}
			weights = first_weights;
			biases = first_biases;
			return true;
		}
	}
}

#endif
