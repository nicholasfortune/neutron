#ifndef TESTMAN_HPP
#define TESTMAN_HPP

#include "harness.hpp"
#include "helper.hpp"
#include "binary.hpp"
#include "network.hpp"
#include "precision.hpp"
#include "native.hpp"
#include "parallel.hpp"
#include "cli.hpp"
#include "export.hpp"
#include "mcu.hpp"
#include "report.hpp"

namespace testman
{
	struct suite
	{
		const char *name;
		bool (*run)();
	};

	inline bool all_tests()
	{
		const std::vector<suite> suites = {
			{"helper", helper::helper},
			{"binary", binary::binary},
			{"network", network::network},
			{"precision", precision::precision},
			{"native", native_tests::native_tests},
			{"parallel", parallel::parallel},
			{"cli", cli::cli},
			{"export", exporting::exporting},
			{"mcu", mcu::mcu},
			{"report", reporting_tests::reporting},
		};

		uint32_t suites_passed = 0;
		for (size_t i = 0; i < suites.size(); i++)
		{
			std::cout << bold << "testman: (" << (i + 1) << "/" << suites.size() << ") running " << suites[i].name << " tests" << reset << std::endl;
			if (suites[i].run())
			{
				suites_passed++;
			}
		}

		if (suites_passed == suites.size())
		{
			std::cout << std::endl
					  << bold << "testman:" << reset << " all tests passed!" << std::endl
					  << std::endl;
			return true;
		}

		std::cout << std::endl
				  << bold << "testman:" << reset << " " << (suites.size() - suites_passed) << " of " << suites.size()
				  << " test suites finished with errors." << std::endl
				  << std::endl;
		return false;
	}
}

#endif
