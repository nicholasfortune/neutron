#ifndef HELPER_HPP
#define HELPER_HPP

#include <cstdint>
#include <vector>
#include "harness.hpp"
#include "../neutron.hpp"

namespace helper
{
	using matrix_t = neutron::helper::matrix;
	using testman::context;

	// Float comparisons are considered correct within one-thousandth
	const float tolerance = 1e-3f;

	/*
		Shared fixture data. Every test builds its own local copies, so no test depends
		on another test having run first.

		A = [1.618, 2        B = [6, 5
		     3,     4             4, 3
		     5,     6]            2, 1.414]
	*/
	inline std::vector<float> a_data() { return {1.618f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}; }
	inline std::vector<float> b_data() { return {6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.414f}; }

	inline bool matrix()
	{
		context test("helper: matrix");

		/*
			Tests:
			1. matrix(3, 2) -> rows/columns are kept and data is 6 zeroed elements
			2. matrix(3, 2, vector) -> data holds the exact values used as the input
			3. matrix(3, 2, wrong-sized vector) -> rejected, leaving the matrix zeroed
		*/

		matrix_t zeroed(3, 2);
		test.expect(zeroed.rows == 3 && zeroed.columns == 2, "matrix(3, 2) did not keep its dimensions");
		test.expect(zeroed.data.size() == 6, "matrix(3, 2) did not allocate 6 elements");
		test.expect(zeroed.data == std::vector<float>(6, 0.0f), "matrix(3, 2) did not zero its elements");

		matrix_t filled(3, 2, a_data());
		test.expect(filled.data == a_data(), "matrix(3, 2, vector) did not keep the provided values");

		matrix_t mismatched(3, 2, std::vector<float>{1.0f, 2.0f});
		test.expect(mismatched.data.size() == 6, "matrix(3, 2, wrong-sized vector) changed the size of the matrix");
		test.expect(mismatched.data == std::vector<float>(6, 0.0f), "matrix(3, 2, wrong-sized vector) did not stay zeroed");

		return test.passed();
	}

	inline bool get()
	{
		context test("helper: get");

		/*
			Reads:
			a: (0, 0) = 1.618f, (1, 0) = 3.0f
			b: (2, 1) = 1.414f
		*/

		matrix_t a(3, 2, a_data());
		matrix_t b(3, 2, b_data());

		test.expect_near(a.get(0, 0), 1.618f, tolerance, "matrix coordinate (0, 0) is not the expected value");
		test.expect_near(a.get(1, 0), 3.0f, tolerance, "matrix coordinate (1, 0) is not the expected value (data is not stored row-major)");
		test.expect_near(b.get(2, 1), 1.414f, tolerance, "matrix coordinate (2, 1) is not the expected value");

		return test.passed();
	}

	inline bool set()
	{
		context test("helper: set");

		/*
			Sets:
			a: (0, 0) = 1.0f
			b: (2, 1) = 1.0f

			The coordinates around them must be left alone.
		*/

		matrix_t a(3, 2, a_data());
		matrix_t b(3, 2, b_data());

		a.set(0, 0, 1.0f);
		b.set(2, 1, 1.0f);

		test.expect_near(a.get(0, 0), 1.0f, tolerance, "matrix coordinate (0, 0) was not set");
		test.expect_near(a.get(0, 1), 2.0f, tolerance, "setting matrix coordinate (0, 0) changed (0, 1)");
		test.expect_near(b.get(2, 1), 1.0f, tolerance, "matrix coordinate (2, 1) was not set");
		test.expect_near(b.get(1, 1), 3.0f, tolerance, "setting matrix coordinate (2, 1) changed (1, 1)");

		return test.passed();
	}

	inline bool transpose()
	{
		context test("helper: transpose");

		/*
			A^T =
			[1.618, 3, 5,
			 2,     4, 6]
		*/

		matrix_t a(3, 2, a_data());
		matrix_t result = a.transpose();

		test.expect(result.rows == 2 && result.columns == 3, "transposed dimensions are not 2x3");
		test.expect_vec_near(result.data, {1.618f, 3.0f, 5.0f, 2.0f, 4.0f, 6.0f}, tolerance, "transposed values are wrong");

		return test.passed();
	}

	inline bool dot()
	{
		context test("helper: dot");

		/*
			Transpose matrix A, then dot product the result and matrix B.

			A^T * B = [1.618, 3, 5]   [6, 5   ]   [1.618*6 + 3*4 + 5*2,  1.618*5 + 3*3 + 5*1.414]
			          [2,     4, 6] * [4, 3   ] = [2*6     + 4*4 + 6*2,  2*5     + 4*3 + 6*1.414    ]
			                          [2, 1.414]   [31.708,               24.16                    ]
			                                       [40,                   30.484                   ]
		*/

		matrix_t a(3, 2, a_data());
		matrix_t b(3, 2, b_data());
		matrix_t result = a.transpose().dot(b);

		test.expect(result.rows == 2 && result.columns == 2, "dot product dimensions are not 2x2");
		test.expect_vec_near(result.data, {31.708f, 24.16f, 40.0f, 30.484f}, tolerance, "dot product values are wrong");

		return test.passed();
	}

	inline bool element()
	{
		context test("helper: element");

		/*
			Element-wise multiplication of matrix A and B.

			A .* B = [1.618*6, 2*5, 3*4,
			          4*3,     5*2, 6*1.414]
			       = [9.708, 10, 12,
			          12,    10, 8.484]
		*/

		matrix_t a(3, 2, a_data());
		matrix_t b(3, 2, b_data());
		matrix_t result = a.element(b);

		test.expect(result.rows == 3 && result.columns == 2, "element-wise product dimensions are not 3x2");
		test.expect_vec_near(result.data, {9.708f, 10.0f, 12.0f, 12.0f, 10.0f, 8.484f}, tolerance, "element-wise product values are wrong");

		return test.passed();
	}

	inline bool outer()
	{
		context test("helper: outer");

		neutron::helper::matrix result = neutron::helper::matrix::outer({1.0f, 2.0f}, {3.0f, 4.0f, 5.0f});
		test.expect(result.rows == 2 && result.columns == 3, "outer product dimensions are not 2x3");
		test.expect_vec_near(result.data, {3.0f, 4.0f, 5.0f, 6.0f, 8.0f, 10.0f}, tolerance, "outer product values are wrong");

		// With nothing on the right there is nothing to multiply against
		neutron::helper::matrix empty = neutron::helper::matrix::outer({2.0f}, {});
		test.expect(empty.rows == 1 && empty.columns == 0 && empty.data.empty(), "an outer product with an empty right side is not empty");

		return test.passed();
	}

	inline bool slice()
	{
		context test("helper: slice");
		const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};

		test.expect(neutron::helper::slice(values, 1, 3) == std::vector<float>{2.0f, 3.0f, 4.0f}, "a slice from the middle is wrong");
		test.expect(neutron::helper::slice(values, 0, 5) == values, "a slice of the whole array is wrong");
		test.expect(neutron::helper::slice(values, 3, 2) == std::vector<float>{4.0f, 5.0f}, "a slice ending at the last element is wrong");
		test.expect(neutron::helper::slice(values, 2, 0).empty(), "a zero length slice is not empty");
		test.expect(neutron::helper::slice(values, 5, 1).empty(), "a slice starting past the end did not return an empty array");
		test.expect(neutron::helper::slice(values, 4, 2).empty(), "a slice running past the end did not return an empty array");
		test.expect(neutron::helper::slice(values, 0, 6).empty(), "a slice longer than the array did not return an empty array");

		return test.passed();
	}

	inline bool map()
	{
		context test("helper: map");

		// ReLU applied element-wise
		matrix_t values(2, 2, {-1.0f, 0.0f, 2.5f, -0.5f});
		matrix_t result = values.map(neutron::helper::activation_function);

		test.expect(result.rows == 2 && result.columns == 2, "mapped dimensions are not 2x2");
		test.expect_vec_near(result.data, {0.0f, 0.0f, 2.5f, 0.0f}, tolerance, "activation function was not applied to every element");
		test.expect_vec_near(values.data, {-1.0f, 0.0f, 2.5f, -0.5f}, tolerance, "map() modified the matrix it was called on");

		return test.passed();
	}

	inline bool activation()
	{
		context test("helper: activation");

		// ReLU
		test.expect_near(neutron::helper::activation_function(2.5f), 2.5f, tolerance, "relu did not keep a positive value");
		test.expect_near(neutron::helper::activation_function(-1.5f), 0.0f, tolerance, "relu did not clip a negative value");
		test.expect_near(neutron::helper::activation_function_derivative(2.5f), 1.0f, tolerance, "the relu derivative of a positive value is not 1");
		test.expect_near(neutron::helper::activation_function_derivative(-1.5f), 0.0f, tolerance, "the relu derivative of a negative value is not 0");

		// Linear
		test.expect_near(neutron::helper::linear_activation(-1.5f), -1.5f, tolerance, "linear did not pass a negative value through");
		test.expect_near(neutron::helper::linear_activation_derivative(-1.5f), 1.0f, tolerance, "the linear derivative is not 1");

		// The selectors hand back the functions for a stored code
		test.expect_near(neutron::helper::activation_for(neutron::helper::activation_type::relu)(-1.5f), 0.0f, tolerance, "activation_for(relu) did not return relu");
		test.expect_near(neutron::helper::activation_for(neutron::helper::activation_type::linear)(-1.5f), -1.5f, tolerance, "activation_for(linear) did not return linear");
		test.expect_near(neutron::helper::activation_derivative_for(neutron::helper::activation_type::relu)(-1.5f), 0.0f, tolerance, "activation_derivative_for(relu) did not return the relu derivative");
		test.expect_near(neutron::helper::activation_derivative_for(neutron::helper::activation_type::linear)(-1.5f), 1.0f, tolerance, "activation_derivative_for(linear) did not return the linear derivative");

		// Names are for the edges: flags and messages, matched without caring about case
		neutron::helper::activation_type named = neutron::helper::activation_type::linear;
		test.expect(neutron::helper::activation_from_name("relu", named) && named == neutron::helper::activation_type::relu, "activation_from_name(\"relu\") did not give relu");
		test.expect(neutron::helper::activation_from_name("ReLU", named) && named == neutron::helper::activation_type::relu, "activation_from_name(\"ReLU\") did not give relu");
		test.expect(neutron::helper::activation_from_name("Linear", named) && named == neutron::helper::activation_type::linear, "activation_from_name(\"Linear\") did not give linear");
		test.expect(!neutron::helper::activation_from_name("sigmoid", named) && named == neutron::helper::activation_type::linear, "an unknown activation name was accepted or changed the output");
		test.expect(std::string(neutron::helper::activation_name(neutron::helper::activation_type::relu)) == "relu", "activation_name(relu) is not \"relu\"");
		test.expect(std::string(neutron::helper::activation_name(neutron::helper::activation_type::linear)) == "linear", "activation_name(linear) is not \"linear\"");

		// These codes are written to .neu files, so they must never be renumbered
		test.expect(static_cast<uint32_t>(neutron::helper::activation_type::relu) == 0, "the relu activation code is not 0");
		test.expect(static_cast<uint32_t>(neutron::helper::activation_type::linear) == 1, "the linear activation code is not 1");

		return test.passed();
	}

	inline bool subtract()
	{
		context test("helper: subtract");

		matrix_t a(3, 2, a_data());
		matrix_t b(3, 2, b_data());
		matrix_t result = a - b;

		test.expect(result.rows == 3 && result.columns == 2, "subtraction dimensions are not 3x2");
		test.expect_vec_near(result.data, {1.618f - 6.0f, 2.0f - 5.0f, 3.0f - 4.0f, 4.0f - 3.0f, 5.0f - 2.0f, 6.0f - 1.414f},
							 tolerance, "subtraction values are wrong");

		return test.passed();
	}

	inline bool errors()
	{
		context test("helper: errors");

		matrix_t tall_and_thin(3, 2, a_data());  // 3x2
		matrix_t short_and_wide(2, 3, a_data()); // 2x3

		// Subtraction needs identical dimensions
		matrix_t bad_subtraction = tall_and_thin - short_and_wide;
		test.expect(bad_subtraction.data.empty(), "subtracting mismatched dimensions did not return an empty matrix");
		test.expect(bad_subtraction.rows == 0 && bad_subtraction.columns == 0, "subtracting mismatched dimensions returned non-zero dimensions");

		// Dot needs this.columns == b.rows (3x2 dotted with 3x2 does not line up)
		matrix_t bad_dot = tall_and_thin.dot(tall_and_thin);
		test.expect(bad_dot.data.empty(), "dotting mismatched inner dimensions did not return an empty matrix");
		test.expect(bad_dot.rows == 0 && bad_dot.columns == 0, "dotting mismatched inner dimensions returned non-zero dimensions");

		// Element-wise product needs identical dimensions
		matrix_t bad_element = tall_and_thin.element(short_and_wide);
		test.expect(bad_element.data.empty(), "element-wise product of mismatched dimensions did not return an empty matrix");
		test.expect(bad_element.rows == 0 && bad_element.columns == 0, "element-wise product of mismatched dimensions returned non-zero dimensions");

		return test.passed();
	}

	inline bool row_dot()
	{
		context test("helper: row_dot");

		// The forward pass sums a weight row against the layer's inputs with helper::dot. Compare it
		// with a plain loop for every length up to 33, which covers the SIMD body and every tail.
		for (size_t count = 0; count <= 33; count++)
		{
			std::vector<float> left(count);
			std::vector<float> right(count);
			float expected = 0.0f;
			for (size_t i = 0; i < count; i++)
			{
				left[i] = static_cast<float>(i % 7) * 0.375f - 0.5f;
				right[i] = static_cast<float>(i % 5) * 0.25f - 0.75f;
				expected += left[i] * right[i];
			}

			const float actual = neutron::helper::dot(left.data(), right.data(), count);
			test.expect_near(actual, expected, 1e-4f, "a row dot product is wrong");
		}

		// Longer than the SIMD bodies, with an exact answer
		const std::vector<float> left(64, 0.5f);
		const std::vector<float> right(64, 2.0f);
		test.expect_near(neutron::helper::dot(left.data(), right.data(), 64), 64.0f, 1e-3f, "a 64 long row dot product is wrong");

		return test.passed();
	}

	inline bool helper()
	{
		return testman::run_suite("helper", {
			{"matrix", matrix},
			{"get", get},
			{"set", set},
			{"transpose", transpose},
			{"dot", dot},
			{"row_dot", row_dot},
			{"element", element},
			{"outer", outer},
			{"slice", slice},
			{"map", map},
			{"activation", activation},
			{"subtract", subtract},
			{"errors", errors},
		});
	}
}

#endif
