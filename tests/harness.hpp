#ifndef HARNESS_HPP
#define HARNESS_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

/*
	Shared scaffolding for the neutron test suites.

	Every test function creates its own `testman::context`, records failures through
	`expect*()` and returns `context::passed()`. `run_suite()` catches anything that
	escapes a test, so one broken test cannot take the rest of the run down with it.
*/
namespace testman
{
	inline const char *red = "\033[31m";
	inline const char *green = "\033[32m";
	inline const char *yellow = "\033[33m";
	inline const char *bold = "\033[1m";
	inline const char *reset = "\033[0m";

	class context
	{
		public:
			explicit context(const char *test_name) : name(test_name) {}

			// Records a failure when `condition` is false.
			bool expect(bool condition, const std::string &message)
			{
				if (condition)
				{
					return true;
				}

				std::cerr << red << "[ ERROR ]" << reset << " " << name << ": " << message << "\n";
				fails++;
				return false;
			}

			// Records a failure when `actual` is not within `tolerance` of `expected`.
			bool expect_near(float actual, float expected, float tolerance, const std::string &message)
			{
				return expect(std::abs(actual - expected) <= tolerance,
							  message + " (got " + std::to_string(actual) + ", expected " + std::to_string(expected) + ")");
			}

			// Records a failure when the vectors differ in size or any element is outside `tolerance`.
			bool expect_vec_near(const std::vector<float> &actual, const std::vector<float> &expected, float tolerance, const std::string &message)
			{
				if (!expect(actual.size() == expected.size(),
							message + " (size " + std::to_string(actual.size()) + ", expected " + std::to_string(expected.size()) + ")"))
				{
					return false;
				}

				for (size_t i = 0; i < actual.size(); i++)
				{
					if (std::abs(actual[i] - expected[i]) > tolerance)
					{
						expect(false, message + " (index " + std::to_string(i) + " got " + std::to_string(actual[i]) + ", expected " + std::to_string(expected[i]) + ")");
						return false;
					}
				}
				return true;
			}

			bool passed() const { return fails == 0; }

		private:
			std::string name;
			uint32_t fails = 0;
	};

	struct test_case
	{
		const char *name;
		bool (*run)();
	};

	// Runs every test in a suite, reporting one PASSED/FAILED line per test with the time it took.
	inline bool run_suite(const char *suite, const std::vector<test_case> &tests)
	{
		bool success = true;

		for (const test_case &test : tests)
		{
			bool result = false;
			const auto started = std::chrono::steady_clock::now();
			try
			{
				result = test.run();
			}
			catch (const std::exception &e)
			{
				std::cerr << red << "[ ERROR ]" << reset << " " << suite << ": " << test.name << " threw \"" << e.what() << "\"\n";
			}
			const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

			char timing[32];
			std::snprintf(timing, sizeof(timing), "%.2f ms", milliseconds);

			if (result)
			{
				std::cout << green << "[ PASSED ]" << reset << " " << suite << ": " << test.name << "()  " << timing << "\n";
			}
			else
			{
				std::cout << red << "[ FAILED ]" << reset << " " << suite << ": " << test.name << "()  " << timing << "\n";
				success = false;
			}
		}

		if (!success)
		{
			std::cout << yellow << "[ NOTICE ]" << reset << " " << suite << ": " << bold << "some tests failed." << reset << "\n";
		}

		return success;
	}

	/*
		A uniquely named file in the system temp directory that deletes itself when it goes
		out of scope, so tests never touch the repository and never leave debris behind.
	*/
	class temp_file
	{
		public:
			explicit temp_file(const char *tag)
			{
				static std::random_device random;
				path = std::filesystem::temp_directory_path() / ("neutron_test_" + std::string(tag) + "_" + std::to_string(random()) + ".neu");
			}

			~temp_file()
			{
				std::error_code ec;
				std::filesystem::remove(path, ec);
			}

			temp_file(const temp_file &) = delete;
			temp_file &operator=(const temp_file &) = delete;

			// neutron::binary and neutron::network take a mutable char *, so hand out a stable buffer
			char *name()
			{
				buffer = path.string();
				return buffer.data();
			}

			std::string path_string() const { return path.string(); }

		private:
			std::filesystem::path path;
			std::string buffer;
	};
}

#endif