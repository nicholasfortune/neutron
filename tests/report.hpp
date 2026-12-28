#ifndef REPORT_TESTS_HPP
#define REPORT_TESTS_HPP

#include <cmath>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include "harness.hpp"
#include "../report.hpp"

namespace reporting_tests
{
	using testman::context;
	using testman::temp_file;

	inline neutron::network softmax_classifier()
	{
		neutron::network net({2, 2});
		net.layers[0].weights = {1.0f, 0.0f, 0.0f, 1.0f};
		net.layers[0].biases = {0.0f, 0.0f};
		net.layers[0].activation = neutron::helper::activation_type::softmax;
		return net;
	}

	inline bool evaluation_metrics()
	{
		context test("report: evaluation_metrics");

		neutron::data::dataset data;
		data.inputs = {{3.0f, 0.0f}, {0.0f, 3.0f}, {0.1f, 0.0f}, {1.0f, 0.0f}};
		data.targets = {{1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}};
		neutron::binary::model_info info;
		info.labels = {"A", "B"};

		neutron::reporting::evaluation result;
		std::string error;
		if (!test.expect(neutron::reporting::evaluate(softmax_classifier(), data, nullptr, false, result, error), "the softmax evaluation failed: " + error))
		{
			return test.passed();
		}

		test.expect(result.samples == 4 && result.correct == 3, "the sample or correct count is wrong");
		test.expect_near(static_cast<float>(result.accuracy), 0.75f, 1e-6f, "the accuracy is wrong");
		test.expect(result.classes == 2, "the class count is wrong");
		test.expect(result.confusion.size() == 4 && result.confusion[0] == 2 && result.confusion[1] == 0 &&
						result.confusion[2] == 1 && result.confusion[3] == 1, "the confusion matrix is wrong");
		test.expect(result.support.size() == 2 && result.support[0] == 2 && result.support[1] == 2, "the support is wrong");
		test.expect_near(static_cast<float>(result.precision[0]), 2.0f / 3.0f, 1e-5f, "class 0 precision is wrong");
		test.expect_near(static_cast<float>(result.recall[0]), 1.0f, 1e-5f, "class 0 recall is wrong");
		test.expect_near(static_cast<float>(result.f1[0]), 0.8f, 1e-5f, "class 0 f1 is wrong");
		test.expect_near(static_cast<float>(result.precision[1]), 1.0f, 1e-5f, "class 1 precision is wrong");
		test.expect_near(static_cast<float>(result.recall[1]), 0.5f, 1e-5f, "class 1 recall is wrong");
		test.expect_near(static_cast<float>(result.f1[1]), 2.0f / 3.0f, 1e-5f, "class 1 f1 is wrong");

		// The loss is the mean of the per-sample cross-entropies, measured from the logits
		neutron::network net = softmax_classifier();
		double expected_loss = 0.0;
		for (size_t s = 0; s < data.inputs.size(); s++)
		{
			const neutron::network::output prediction = net.forward_pass(data.inputs[s]);
			expected_loss += neutron::helper::cross_entropy(prediction.pre_activations.data(), data.targets[s].data(), 2);
		}
		expected_loss /= static_cast<double>(data.inputs.size());
		test.expect_near(static_cast<float>(result.mean_loss), static_cast<float>(expected_loss), 1e-5f, "the cross-entropy loss is wrong");

		const std::string text = neutron::reporting::format_evaluation(result, info);
		test.expect(text.find("A") != std::string::npos && text.find("B") != std::string::npos, "the labels are missing from the report");
		test.expect(text.find("confusion matrix") != std::string::npos && text.find("accuracy") != std::string::npos, "the report is missing its headings");

		// A single output is a two class classifier on a 0.5 threshold, with MSE loss
		neutron::network binary({1, 1});
		binary.layers[0].weights = {1.0f};
		binary.layers[0].biases = {0.0f};
		binary.layers[0].activation = neutron::helper::activation_type::linear;
		neutron::data::dataset binary_data;
		binary_data.inputs = {{0.2f}, {0.8f}, {0.4f}};
		binary_data.targets = {{0.0f}, {1.0f}, {1.0f}};
		neutron::reporting::evaluation binary_result;
		if (test.expect(neutron::reporting::evaluate(binary, binary_data, nullptr, false, binary_result, error), "the binary evaluation failed: " + error))
		{
			test.expect(binary_result.classes == 2 && binary_result.correct == 2, "the binary accuracy is wrong");
			test.expect_near(static_cast<float>(binary_result.accuracy), 2.0f / 3.0f, 1e-6f, "the binary accuracy is wrong");
			test.expect(binary_result.confusion.size() == 4 && binary_result.confusion[0] == 1 && binary_result.confusion[1] == 0 &&
							binary_result.confusion[2] == 1 && binary_result.confusion[3] == 1, "the binary confusion matrix is wrong");
			const double expected_mse = (0.5 * 0.2 * 0.2 + 0.5 * 0.2 * 0.2 + 0.5 * 0.6 * 0.6) / 3.0;
			test.expect_near(static_cast<float>(binary_result.mean_loss), static_cast<float>(expected_mse), 1e-5f, "the binary MSE loss is wrong");
		}

		return test.passed();
	}

	inline bool calibration_fit()
	{
		context test("report: calibration_fit");

		// Logits (x, -x) with overlapping labels: raw softmax is overconfident, so T should grow
		neutron::network noisy({1, 2});
		noisy.layers[0].weights = {1.0f, -1.0f};
		noisy.layers[0].biases = {0.0f, 0.0f};
		noisy.layers[0].activation = neutron::helper::activation_type::linear;
		neutron::data::dataset noisy_data;
		noisy_data.inputs = {{0.5f}, {0.5f}, {1.5f}, {1.5f}, {1.5f}};
		noisy_data.targets = {{1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}};

		neutron::reporting::calibration_fit fit;
		std::string error;
		if (!test.expect(neutron::reporting::fit_calibration(noisy, noisy_data, fit, error), "calibration failed: " + error))
		{
			return test.passed();
		}
		test.expect(fit.loss_after < fit.loss_before - 1e-4, "calibration did not reduce the loss");
		test.expect(fit.temperature > 1.0f, "an overconfident model did not get a temperature above one");
		test.expect(fit.bias.size() == 2 && fit.bias[0] == 0.0f, "the bias vector is wrong");
		test.expect(fit.accuracy_after >= fit.accuracy_before, "calibration reduced accuracy");

		neutron::binary::model_info info;
		info.has_calibration = true;
		info.temperature = fit.temperature;
		info.bias = fit.bias;
		neutron::reporting::evaluation checked;
		if (test.expect(neutron::reporting::evaluate(noisy, noisy_data, &info, true, checked, error), "the calibrated evaluation failed: " + error))
		{
			test.expect_near(static_cast<float>(checked.mean_loss), static_cast<float>(fit.loss_after), 1e-4f, "the evaluated calibrated loss does not match the fit");
			test.expect_near(static_cast<float>(checked.accuracy), static_cast<float>(fit.accuracy_after), 1e-6f, "the evaluated calibrated accuracy does not match the fit");
		}

		// A class prior: equal logits (0.5, 0.5) on a 75/25 label mix can only be fixed by a
		// bias (temperature cannot separate equal logits): bias[1] should be about log(1/3)
		neutron::network shifted({1, 2});
		shifted.layers[0].weights = {1.0f, 1.0f};
		shifted.layers[0].biases = {0.0f, 0.0f};
		shifted.layers[0].activation = neutron::helper::activation_type::linear;
		neutron::data::dataset shifted_data;
		for (int i = 0; i < 20; i++)
		{
			shifted_data.inputs.push_back({0.5f});
			shifted_data.targets.push_back(i < 15 ? std::vector<float>{1.0f, 0.0f} : std::vector<float>{0.0f, 1.0f});
		}
		neutron::reporting::calibration_fit bias_fit;
		if (test.expect(neutron::reporting::fit_calibration(shifted, shifted_data, bias_fit, error), "the bias calibration failed: " + error))
		{
			test.expect(bias_fit.loss_after < 0.33, "the bias fit did not remove the class prior shift");
			test.expect(bias_fit.bias.size() == 2 && bias_fit.bias[1] < -0.5f, "the fitted class bias is not negative enough");
		}

		// One output has nothing to calibrate, and missing calibration metadata is refused
		neutron::network single({1, 1});
		neutron::data::dataset one_output_data;
		one_output_data.inputs = {{0.5f}};
		one_output_data.targets = {{1.0f}};
		neutron::reporting::calibration_fit refused;
		test.expect(!neutron::reporting::fit_calibration(single, one_output_data, refused, error) && !error.empty(), "a single output model was calibrated");

		neutron::reporting::evaluation uncalibrated;
		test.expect(!neutron::reporting::evaluate(softmax_classifier(), noisy_data, nullptr, true, uncalibrated, error) && !error.empty(), "evaluate accepted -calibrated without metadata");

		return test.passed();
	}

	inline bool json_output()
	{
		context test("report: json_output");
		test.expect(neutron::reporting::json_escape("a\"b\\c\nd\te\x01") == "a\\\"b\\\\c\\nd\\te\\u0001", "json escaping is wrong");
		test.expect(neutron::reporting::json_escape("\xC3\xA9") == "\xC3\xA9", "UTF-8 bytes were not passed through");
		test.expect(neutron::reporting::json_number(std::numeric_limits<double>::quiet_NaN()) == "null", "a NaN was not written as null");
		test.expect(neutron::reporting::json_number(1.5) == "1.5", "a plain number was not formatted as expected");

		temp_file file("report_json");
		neutron::network net = softmax_classifier();
		neutron::binary::save_options options;
		options.weights_dtype = neutron::binary::dtype::int8;
		options.ecc_strength = 4;
		options.info.name = "q\"u\\o\n";
		options.info.description = "desc";
		options.info.producer = "test";
		options.info.labels = {"cat", "dog"};
		options.info.preprocessing = "x/255";
		options.info.has_dataset = true;
		options.info.dataset_crc32 = 0x12345678u;
		options.info.dataset_bytes = 1234;
		options.info.has_calibration = true;
		options.info.temperature = 1.5f;
		options.info.bias = {0.0f, -0.5f};
		options.info.has_training = true;
		options.info.training.seed = 7;
		options.info.training.epochs = 20;
		options.info.training.learning_rate = 0.05f;
		options.info.training.final_loss = 0.25f;
		options.info.training.samples = 10;
		net.save_network(file.name(), options);

		std::string text;
		std::string error;
		if (!test.expect(neutron::reporting::model_json(file.name(), text, error), "model_json failed: " + error))
		{
			return test.passed();
		}
		test.expect(text.find("\"format\": \"neutron-v3\"") != std::string::npos, "the format is missing");
		test.expect(text.find("\"activation\": \"softmax\"") != std::string::npos, "the softmax activation is missing");
		test.expect(text.find("\"name\": \"q\\\"u\\\\o\\n\"") != std::string::npos, "the escaped name is wrong");
		test.expect(text.find("\"labels\": [\"cat\", \"dog\"]") != std::string::npos, "the labels are wrong");
		test.expect(text.find("\"preprocessing\": \"x/255\"") != std::string::npos, "the preprocessing is missing");
		test.expect(text.find("\"dataset\": {\"crc32\": 305419896, \"bytes\": 1234}") != std::string::npos, "the dataset fingerprint is wrong");
		test.expect(text.find("\"calibration\": {\"temperature\": 1.5, \"bias\": [0, -0.5]}") != std::string::npos, "the calibration is wrong");
		test.expect(text.find("\"scheme\": \"reed-solomon\", \"strength\": 4") != std::string::npos, "the ecc info is wrong");
		test.expect(text.find("\"dtype\": \"int8\"") != std::string::npos, "the tensor dtype is wrong");

		neutron::binary::dtype weights_type = neutron::binary::dtype::fp32;
		neutron::binary::dtype biases_type = neutron::binary::dtype::fp32;
		test.expect(neutron::reporting::detect_storage_dtypes(file.name(), weights_type, biases_type), "the storage dtypes were not detected");
		test.expect(weights_type == neutron::binary::dtype::int8 && biases_type == neutron::binary::dtype::fp32, "the detected storage dtypes are wrong");

		std::string missing_text;
		test.expect(!neutron::reporting::model_json("/tmp/neutron_no_such_model.neu", missing_text, error) && !error.empty(), "a missing file was dumped as JSON");
		return test.passed();
	}

	inline bool file_fingerprint()
	{
		context test("report: file_fingerprint");
		temp_file file("report_fingerprint");
		const std::string contents = "a,b,c\n1,2,3\n";
		{
			std::ofstream out(file.name(), std::ios::binary | std::ios::trunc);
			out << contents;
		}
		uint32_t crc = 0;
		uint64_t bytes = 0;
		if (test.expect(neutron::reporting::file_fingerprint(file.name(), crc, bytes), "fingerprinting a file failed"))
		{
			test.expect(bytes == contents.size(), "the fingerprinted byte count is wrong");
			test.expect(crc == neutron::binary::crc32(reinterpret_cast<const uint8_t *>(contents.data()), contents.size()), "the fingerprinted crc is wrong");
		}
		test.expect(!neutron::reporting::file_fingerprint("/tmp/neutron_no_such_dataset.csv", crc, bytes), "a missing file was fingerprinted");
		return test.passed();
	}

	inline bool reporting()
	{
		return testman::run_suite("report", {
			{"evaluation_metrics", evaluation_metrics},
			{"calibration_fit", calibration_fit},
			{"json_output", json_output},
			{"file_fingerprint", file_fingerprint},
		});
	}
}

#endif
