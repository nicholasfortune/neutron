#ifndef CLI_HPP
#define CLI_HPP

#include <fstream>
#include <string>
#include <vector>
#include "harness.hpp"
#include "../dataset.hpp"

namespace cli
{
	using testman::context;
	using testman::temp_file;

	// Dumps text into a scratch file so the CSV reader has something to read
	inline void write_text(const char *location, const std::string &contents)
	{
		std::ofstream file(location, std::ios::binary | std::ios::trunc);
		file << contents;
	}

	inline bool read_csv_ok()
	{
		context test("cli: read_csv_ok");
		temp_file file("read_csv_ok");
		write_text(file.name(), "0,0,0\n0,1,1\n1,0,1\n1,1,0\n");

		neutron::data::dataset data;
		if (!test.expect(neutron::data::read_csv(file.name(), 2, 1, data), "a plain csv did not load"))
		{
			return test.passed();
		}

		test.expect(data.inputs.size() == 4 && data.targets.size() == 4, "the csv did not load 4 samples");
		if (data.inputs.size() != 4)
		{
			return test.passed();
		}

		test.expect_vec_near(data.inputs[1], {0.0f, 1.0f}, 0.0f, "sample 1's inputs are wrong");
		test.expect_vec_near(data.targets[1], {1.0f}, 0.0f, "sample 1's target is wrong");
		test.expect_vec_near(data.inputs[3], {1.0f, 1.0f}, 0.0f, "sample 3's inputs are wrong");
		test.expect_vec_near(data.targets[3], {0.0f}, 0.0f, "sample 3's target is wrong");

		return test.passed();
	}

	inline bool read_csv_format()
	{
		context test("cli: read_csv_format");
		temp_file file("read_csv_format");

		// Header line, CRLF endings, a blank line and whitespace around the fields
		write_text(file.name(), "x1, x2, y\r\n1, 2, 3\r\n\r\n 4 , 5.5 , -6 \r\n");

		neutron::data::dataset data;
		if (!test.expect(neutron::data::read_csv(file.name(), 2, 1, data), "a csv with a header and CRLF endings did not load"))
		{
			return test.passed();
		}

		test.expect(data.inputs.size() == 2, "the header or the blank line was read as a sample");
		if (data.inputs.size() != 2)
		{
			return test.passed();
		}

		test.expect_vec_near(data.inputs[0], {1.0f, 2.0f}, 0.0f, "the first sample's inputs are wrong");
		test.expect_vec_near(data.targets[0], {3.0f}, 0.0f, "the first sample's target is wrong");
		test.expect_vec_near(data.inputs[1], {4.0f, 5.5f}, 0.0f, "the second sample's inputs are wrong");
		test.expect_vec_near(data.targets[1], {-6.0f}, 0.0f, "the second sample's target is wrong");

		return test.passed();
	}

	inline bool read_csv_multi_output()
	{
		context test("cli: read_csv_multi_output");
		temp_file file("read_csv_multi_output");
		write_text(file.name(), "1,2,3,4\n5,6,7,8\n");

		neutron::data::dataset data;
		if (!test.expect(neutron::data::read_csv(file.name(), 2, 2, data), "a csv with two outputs did not load"))
		{
			return test.passed();
		}

		test.expect(data.inputs.size() == 2, "the csv did not load 2 samples");
		if (data.inputs.size() != 2)
		{
			return test.passed();
		}

		test.expect_vec_near(data.inputs[1], {5.0f, 6.0f}, 0.0f, "the second sample's inputs are wrong");
		test.expect_vec_near(data.targets[1], {7.0f, 8.0f}, 0.0f, "the second sample's targets are wrong");

		return test.passed();
	}

	inline bool read_csv_errors()
	{
		context test("cli: read_csv_errors");
		neutron::data::dataset data;

		// Missing file
		test.expect(!neutron::data::read_csv("/tmp/neutron_no_such_dataset.csv", 2, 1, data), "a missing file was treated as a dataset");

		// A row with the wrong amount of columns
		{
			temp_file file("read_csv_ragged");
			write_text(file.name(), "1,2,3\n4,5\n");
			test.expect(!neutron::data::read_csv(file.name(), 2, 1, data), "a row with too few columns was accepted");
		}

		// A value that is not a number (not on the first line, so it cannot be a header)
		{
			temp_file file("read_csv_bad_value");
			write_text(file.name(), "1,2,3\n4,abc,6\n");
			test.expect(!neutron::data::read_csv(file.name(), 2, 1, data), "a non-numeric value was accepted");
		}

		// A number with trailing garbage
		{
			temp_file file("read_csv_trailing");
			write_text(file.name(), "1,2,3\n4,5x,6\n");
			test.expect(!neutron::data::read_csv(file.name(), 2, 1, data), "a value with trailing characters was accepted");
		}

		// NaN is not a usable number
		{
			temp_file file("read_csv_nan");
			write_text(file.name(), "1,2,3\n4,nan,6\n");
			test.expect(!neutron::data::read_csv(file.name(), 2, 1, data), "a NaN value was accepted");
		}

		// No samples at all: an empty file, and a header on its own
		{
			temp_file file("read_csv_empty");
			write_text(file.name(), "");
			test.expect(!neutron::data::read_csv(file.name(), 2, 1, data), "an empty file was accepted");
		}
		{
			temp_file file("read_csv_header_only");
			write_text(file.name(), "x1,x2,y\n");
			test.expect(!neutron::data::read_csv(file.name(), 2, 1, data), "a header with no samples was accepted");
		}

		return test.passed();
	}

	inline bool cli()
	{
		return testman::run_suite("cli", {
			{"read_csv_ok", read_csv_ok},
			{"read_csv_format", read_csv_format},
			{"read_csv_multi_output", read_csv_multi_output},
			{"read_csv_errors", read_csv_errors},
		});
	}
}

#endif