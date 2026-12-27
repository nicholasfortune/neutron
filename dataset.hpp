#ifndef DATASET_HPP
#define DATASET_HPP

#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

/*
	Reading training data out of a CSV file.

	One sample per line, comma separated numbers, with the first `input_count` columns being
	the network's inputs and the rest its expected outputs. A first line that is not numeric
	is treated as a header and skipped, as are blank lines, and \r is trimmed so CRLF files
	work. Anything else that does not parse is an error with the line number.
*/
namespace neutron
{
	namespace data
	{
		struct dataset
		{
			std::vector<std::vector<float>> inputs;
			std::vector<std::vector<float>> targets;
		};

		// Parses one CSV field as a finite float; false when there is anything else in it. It reads
		// the slice of the line directly, so no field is ever copied out into a string.
		//
		// Plain decimal numbers (the usual case) are converted here: the digits become an integer,
		// then one multiply or divide by an exact power of ten does the rest. Both steps are exact
		// until the final rounding, so the result is the correctly rounded float strtof would give.
		// Anything else (long mantissas, big or tiny exponents, hex, inf and nan) goes to strtof.
		inline bool parse_float_slow(const char *begin, const char *end, float &out)
		{
			// Anything unusual stays on std::stof, so it keeps the same accept and reject rules the
			// reader had before (including for values that are out of float's range)
			try
			{
				size_t used = 0;
				const float value = std::stof(std::string(begin, end), &used);
				if (used != static_cast<size_t>(end - begin) || !std::isfinite(value))
				{
					return false;
				}
				out = value;
				return true;
			}
			catch (const std::exception &)
			{
				return false;
			}
		}

		inline bool parse_float(const char *begin, const char *end, float &out)
		{
			while (begin < end && std::isspace(static_cast<unsigned char>(*begin)))
			{
				begin++;
			}
			while (end > begin && std::isspace(static_cast<unsigned char>(end[-1])))
			{
				end--;
			}
			if (begin == end)
			{
				return false;
			}

			static const double powers[] = {
				1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
				1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

			const char *p = begin;
			bool negative = false;
			if (*p == '+' || *p == '-')
			{
				negative = *p == '-';
				p++;
			}

			// A mantissa of at most 53 bits converts to a double exactly
			const uint64_t limit = (UINT64_C(1) << 53) / 10;
			uint64_t mantissa = 0;
			int fractional = 0;
			bool seen_dot = false;
			bool seen_digit = false;
			while (p < end && *p != 'e' && *p != 'E')
			{
				const char c = *p;
				if (c >= '0' && c <= '9')
				{
					if (mantissa > limit)
					{
						return parse_float_slow(begin, end, out);
					}
					mantissa = mantissa * 10 + static_cast<uint64_t>(c - '0');
					seen_digit = true;
					if (seen_dot)
					{
						fractional++;
					}
					p++;
				}
				else if (c == '.' && !seen_dot)
				{
					seen_dot = true;
					p++;
				}
				else
				{
					return parse_float_slow(begin, end, out);
				}
			}
			if (!seen_digit || mantissa > (UINT64_C(1) << 53))
			{
				return parse_float_slow(begin, end, out);
			}

			int exponent = 0;
			if (p < end)
			{
				p++;
				bool negative_exponent = false;
				if (p < end && (*p == '+' || *p == '-'))
				{
					negative_exponent = *p == '-';
					p++;
				}
				bool any = false;
				while (p < end && *p >= '0' && *p <= '9')
				{
					if (exponent < 1000)
					{
						exponent = exponent * 10 + (*p - '0');
					}
					any = true;
					p++;
				}
				if (!any || p != end)
				{
					return parse_float_slow(begin, end, out);
				}
				if (negative_exponent)
				{
					exponent = -exponent;
				}
			}

			exponent -= fractional;
			if (exponent < -22 || exponent > 22)
			{
				return parse_float_slow(begin, end, out); // subnormal, huge, or with a long tail: strtof knows
			}

			double value = static_cast<double>(mantissa);
			if (exponent > 0)
			{
				value *= powers[exponent];
			}
			else if (exponent < 0)
			{
				value /= powers[-exponent];
			}
			if (negative)
			{
				value = -value;
			}

			const float result = static_cast<float>(value);
			if (!std::isfinite(result))
			{
				return false;
			}
			out = result;
			return true;
		}

		// Loads a CSV of input/output pairs, splitting every row into its inputs and targets
		inline bool read_csv(const char *location, size_t input_count, size_t target_count, dataset &out)
		{
			out.inputs.clear();
			out.targets.clear();

			if (input_count + target_count == 0)
			{
				std::cerr << "read_csv: nothing to read, the network has no inputs or outputs\n";
				return false;
			}

			std::ifstream file(location);
			if (!file.is_open())
			{
				std::cerr << "read_csv: failed to open \"" << location << "\"\n";
				return false;
			}

			const size_t columns = input_count + target_count;
			std::string line;
			size_t line_number = 0;
			bool first_row = true;

			while (std::getline(file, line))
			{
				line_number++;

				// Blank lines are skipped
				const char *begin = line.data();
				const char *end = begin + line.size();
				while (begin < end && std::isspace(static_cast<unsigned char>(*begin)))
				{
					begin++;
				}
				while (end > begin && std::isspace(static_cast<unsigned char>(end[-1])))
				{
					end--;
				}
				if (begin == end)
				{
					continue;
				}

				// One pass down the line, one value per comma separated field; nothing is copied
				// until the row turns out to be a sample
				std::vector<float> row_inputs;
				std::vector<float> row_targets;
				row_inputs.reserve(input_count);
				row_targets.reserve(target_count);
				size_t field_count = 0;
				bool numeric = true;
				const char *field = begin;
				while (true)
				{
					const char *comma = field;
					while (comma < end && *comma != ',')
					{
						comma++;
					}

					float value = 0.0f;
					if (!parse_float(field, comma, value))
					{
						numeric = false;
						break;
					}
					if (field_count < input_count)
					{
						row_inputs.push_back(value);
					}
					else if (field_count < columns)
					{
						row_targets.push_back(value);
					}
					field_count++;

					if (comma == end)
					{
						break;
					}
					field = comma + 1;
				}

				// A first line that is not numeric is a header, and the only line that may be skipped
				if (first_row)
				{
					first_row = false;
					if (!numeric)
					{
						continue;
					}
				}
				else if (!numeric)
				{
					std::cerr << "read_csv: \"" << location << "\" line " << line_number << " has a value that is not a number\n";
					return false;
				}

				if (field_count != columns)
				{
					std::cerr << "read_csv: \"" << location << "\" line " << line_number << " has " << field_count << " columns, expected " << columns << "\n";
					return false;
				}

				out.inputs.push_back(std::move(row_inputs));
				out.targets.push_back(std::move(row_targets));
			}

			if (out.inputs.empty())
			{
				std::cerr << "read_csv: \"" << location << "\" has no samples\n";
				return false;
			}

			return true;
		}
	}
}

#endif