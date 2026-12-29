#ifndef NEUTRON_HPP
#define NEUTRON_HPP

#include <cstdint>
#include <vector>
#include <cstdio>
#include <random>
#include <string_view>
#include <cmath>
#include <cctype>
#include <string>
#include <cstring>
#include <algorithm>
#include <type_traits>

/*
	NEUTRON_NO_IO builds the library for a target without file or console I/O (a bare
	microcontroller, say): no <iostream> or <fstream>, the error messages compile out, the unseeded
	constructor goes away because it would need std::random_device, and the path based
	save_network()/read_network() are replaced by the byte buffer versions save_bytes()/from_bytes().
	Everything else is the same, including the int8 inference model.
*/
#ifndef NEUTRON_NO_IO
#include <fstream>
#include <iostream>
#endif

#ifdef NEUTRON_NO_IO
#define NEUTRON_CERR neutron::detail::null_stream()
#define NEUTRON_COUT neutron::detail::null_stream()
#else
#define NEUTRON_CERR std::cerr
#define NEUTRON_COUT std::cout
#endif

// SIMD for the dot product in the forward pass, when the target has it. Everything SIMD is behind
// these guards and the scalar fallback in helper::dot, so other targets still get plain C++.
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace neutron
{
#ifdef NEUTRON_NO_IO
	namespace detail
	{
		// Swallows everything streamed into it, so the error paths compile without <iostream>
		struct null_stream
		{
			template <typename T>
			null_stream &operator<<(const T &) { return *this; }
		};
	}
#endif

	namespace helper
	{
		float initialize_weight(uint32_t fan_in, std::mt19937 &gen)
		{
			return std::normal_distribution<float>(0.0f, std::sqrt(2.0f / fan_in))(gen);
		}
		// Dot product of two equal length rows: the inner loop of the forward pass. On a build with
		// AVX2, SSE2 or NEON this runs on the SIMD unit, otherwise it is the plain scalar loop.
		// SIMD adds the lanes in a different order to the scalar loop, so the two can differ in the
		// last bits: stay on one build when comparing outputs bit for bit.
#if defined(__AVX2__)
		inline float dot(const float *left, const float *right, size_t count)
		{
			__m256 total8 = _mm256_setzero_ps();
			size_t i = 0;
			for (; i + 8 <= count; i += 8)
			{
#if defined(__FMA__)
				total8 = _mm256_fmadd_ps(_mm256_loadu_ps(left + i), _mm256_loadu_ps(right + i), total8);
#else
				total8 = _mm256_add_ps(total8, _mm256_mul_ps(_mm256_loadu_ps(left + i), _mm256_loadu_ps(right + i)));
#endif
			}

			__m128 total4 = _mm_add_ps(_mm256_castps256_ps128(total8), _mm256_extractf128_ps(total8, 1));
			total4 = _mm_add_ps(total4, _mm_movehl_ps(total4, total4));
			total4 = _mm_add_ss(total4, _mm_shuffle_ps(total4, total4, 1));

			float total = _mm_cvtss_f32(total4);
			for (; i < count; i++)
			{
				total += left[i] * right[i];
			}
			return total;
		}
#elif defined(__SSE2__)
		inline float dot(const float *left, const float *right, size_t count)
		{
			__m128 total4 = _mm_setzero_ps();
			size_t i = 0;
			for (; i + 4 <= count; i += 4)
			{
				total4 = _mm_add_ps(total4, _mm_mul_ps(_mm_loadu_ps(left + i), _mm_loadu_ps(right + i)));
			}

			total4 = _mm_add_ps(total4, _mm_movehl_ps(total4, total4));
			total4 = _mm_add_ss(total4, _mm_shuffle_ps(total4, total4, 1));

			float total = _mm_cvtss_f32(total4);
			for (; i < count; i++)
			{
				total += left[i] * right[i];
			}
			return total;
		}
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
		inline float dot(const float *left, const float *right, size_t count)
		{
			float32x4_t total4 = vdupq_n_f32(0.0f);
			size_t i = 0;
			for (; i + 4 <= count; i += 4)
			{
				total4 = vmlaq_f32(total4, vld1q_f32(left + i), vld1q_f32(right + i));
			}

			const float32x2_t pair = vadd_f32(vget_low_f32(total4), vget_high_f32(total4));
			float total = vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
			for (; i < count; i++)
			{
				total += left[i] * right[i];
			}
			return total;
		}
#else
		inline float dot(const float *left, const float *right, size_t count)
		{
			float total = 0.0f;
			for (size_t i = 0; i < count; i++)
			{
				total += left[i] * right[i];
			}
			return total;
		}
#endif
		float activation_function(float input)
		{
			return std::max(0.0f, input);
		}
		float activation_function_derivative(float input)
		{
			if (input > 0)
			{
				return 1.0f;
			}
			else
			{
				return 0.0f;
			}
		}
		// Passes the value through untouched, so outputs are not clamped to zero
		float linear_activation(float input)
		{
			return input;
		}
		float linear_activation_derivative(float)
		{
			return 1.0f;
		}
		// Stored in .neu files as these codes, so they must never be renumbered.
		// softmax is only valid on the output layer and is always paired with cross-entropy.
		enum class activation_type : uint32_t
		{
			relu = 0,
			linear = 1,
			softmax = 2
		};
		using activation_fn = float (*)(float);
		// Picks the activation functions for a stored activation code. softmax has no per-neuron
		// function (it reads the whole layer at once), so the forward and backward passes handle it
		// explicitly; these fall back to linear so a stray call cannot apply relu by accident.
		activation_fn activation_for(activation_type type)
		{
			return (type == activation_type::linear || type == activation_type::softmax) ? linear_activation : activation_function;
		}
		activation_fn activation_derivative_for(activation_type type)
		{
			return (type == activation_type::linear || type == activation_type::softmax) ? linear_activation_derivative : activation_function_derivative;
		}
		// The canonical name of an activation, for messages and command line output
		const char *activation_name(activation_type type)
		{
			switch (type)
			{
			case activation_type::linear:
				return "linear";
			case activation_type::softmax:
				return "softmax";
			default:
				return "relu";
			}
		}
		// Picks an activation from its name, ignoring case. Text belongs at the edges (flags, messages),
		// never in the forward or backward pass, where the code is carried as an integer and resolved once.
		bool activation_from_name(const std::string &name, activation_type &out)
		{
			std::string lowered = name;
			for (char &character : lowered)
			{
				character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
			}

			if (lowered == "relu")
			{
				out = activation_type::relu;
				return true;
			}
			if (lowered == "linear")
			{
				out = activation_type::linear;
				return true;
			}
			if (lowered == "softmax")
			{
				out = activation_type::softmax;
				return true;
			}
			return false;
		}
		float loss_function(float y_hat, float y)
		{
			return ((y_hat - y) * (y_hat - y)) / 2;
		}
		float loss_function_gradient(float y_hat, float y, float activation_derivative_of_z)
		{
			return (y_hat - y) * activation_derivative_of_z;
		}
		// Numerically stable softmax: `out` gets `count` probabilities summing to one. `out` may be
		// the same buffer as `logits`. Non-finite logits fall back to a uniform distribution rather
		// than putting NaNs into the network.
		inline void softmax(const float *logits, size_t count, float *out)
		{
			if (count == 0 || logits == nullptr || out == nullptr)
			{
				return;
			}
			float maximum = logits[0];
			for (size_t i = 1; i < count; i++)
			{
				if (logits[i] > maximum)
				{
					maximum = logits[i];
				}
			}
			if (!std::isfinite(maximum))
			{
				const float uniform = 1.0f / static_cast<float>(count);
				for (size_t i = 0; i < count; i++)
				{
					out[i] = uniform;
				}
				return;
			}
			double sum = 0.0;
			for (size_t i = 0; i < count; i++)
			{
				const double value = std::exp(static_cast<double>(logits[i]) - static_cast<double>(maximum));
				out[i] = static_cast<float>(value);
				sum += value;
			}
			if (!(sum > 0.0) || !std::isfinite(sum))
			{
				const float uniform = 1.0f / static_cast<float>(count);
				for (size_t i = 0; i < count; i++)
				{
					out[i] = uniform;
				}
				return;
			}
			for (size_t i = 0; i < count; i++)
			{
				out[i] = static_cast<float>(static_cast<double>(out[i]) / sum);
			}
		}
		// Mean cross-entropy over `count` outputs, straight from logits and target probabilities:
		// (1 / count) * -sum_j target[j] * (logit[j] - logsumexp(logits)). This is the loss the
		// softmax output layer trains on; the reported value is the full cross-entropy divided by
		// the output count, matching how the MSE loss is reported.
		inline float cross_entropy(const float *logits, const float *targets, size_t count)
		{
			if (count == 0 || logits == nullptr || targets == nullptr)
			{
				return -1.0f;
			}
			float maximum = logits[0];
			for (size_t i = 1; i < count; i++)
			{
				if (logits[i] > maximum)
				{
					maximum = logits[i];
				}
			}
			if (!std::isfinite(maximum))
			{
				return -1.0f;
			}
			double sum = 0.0;
			for (size_t i = 0; i < count; i++)
			{
				sum += std::exp(static_cast<double>(logits[i]) - static_cast<double>(maximum));
			}
			const double log_sum = static_cast<double>(maximum) + std::log(sum);
			double loss = 0.0;
			for (size_t i = 0; i < count; i++)
			{
				loss -= static_cast<double>(targets[i]) * (static_cast<double>(logits[i]) - log_sum);
			}
			if (loss < 0.0)
			{
				loss = 0.0; // rounding can leave a perfect prediction a hair below zero
			}
			return static_cast<float>(loss / static_cast<double>(count));
		}
		// Returns `count` values starting at `start`, or an empty array when the range runs past the end
		std::vector<float> slice(const std::vector<float> &values, size_t start, size_t count)
		{
			if (start > values.size() || count > values.size() - start)
			{
				NEUTRON_CERR << "helper: slice: range " << start << " + " << count << " is out of bounds for an array of " << values.size() << " elements\n";
				return {};
			}

			return std::vector<float>(values.begin() + start, values.begin() + start + count);
		}
		class matrix
		{
			public:
				uint32_t rows, columns;
				std::vector<float> data;

				inline matrix operator-(const matrix &b) const
				{
					if (this->rows != b.rows || this->columns != b.columns)
					{
						NEUTRON_CERR << "matrix: subtraction: matrices must have the same dimensions\n";
						return matrix{};
					}

					matrix result(rows, columns);
					for (size_t i = 0; i < data.size(); ++i)
					{
						result.data[i] = this->data[i] - b.data[i];
					}
					return result;
				}

				matrix() : rows(0), columns(0) {}

				// Makes a new matrix with the given dimensions
				matrix(uint32_t r, uint32_t c) : rows(r), columns(c), data(r * c, 0.0f) {}
				// Makes a new matrix with the given dimensions from a given vector
				matrix(uint32_t r, uint32_t c, std::vector<float> vector) : rows(r), columns(c), data(r * c, 0.0f)
			{
				if (vector.size() != r * c)
				{
					NEUTRON_CERR << "matrix: provided vector array does not match the size of the matrix\n";
					return;
				}

				for (uint32_t i = 0; i < data.size(); i++)
					data[i] = vector[i];
			}
				// Returns the value of a coordinate
				float get(uint32_t r, uint32_t c) const { return data[r * columns + c]; }
				// Sets the value of a coordinate
				void set(uint32_t r, uint32_t c, float value) { data[r * columns + c] = value; }
				// Returns a transposed copy of a given matrix
				matrix transpose() const
				{
					matrix result(columns, rows);
					for (uint32_t r = 0; r < rows; r++)
					{
						for (uint32_t c = 0; c < columns; c++)
						{
							result.set(c, r, this->get(r, c));
						}
					}
					return result;
				}
				// Returns the dot product of two matrices
				matrix dot(const matrix &b) const
				{
					if (this->columns != b.rows)
					{
						NEUTRON_CERR << "matrix: dot: matrices' inner dimensions do not match\n";
						return matrix{};
					}
					matrix result(this->rows, b.columns);
					for (uint32_t i = 0; i < this->rows; i++)
					{
						for (uint32_t j = 0; j < b.columns; j++)
						{
							float sum = 0.0f;
							for (uint32_t k = 0; k < this->columns; k++)
							{
								sum += this->get(i, k) * b.get(k, j);
							}
							result.set(i, j, sum);
						}
					}
					return result;
				}
				// Returns the element-wise product of two identically sized matrices
				matrix element(const matrix &b) const
				{
					if (this->rows != b.rows || this->columns != b.columns)
					{
						NEUTRON_CERR << "matrix: element: matrices must have identical dimensions\n";
						return matrix{};
					}
					matrix result(rows, columns);
					for (size_t i = 0; i < data.size(); i++)
					{
						result.data[i] = this->data[i] * b.data[i];
					}
					return result;
				}
				// Allows you to use float functions on matrices
				matrix map(float (*func)(float)) const
				{
					matrix result(rows, columns);
					for (size_t i = 0; i < data.size(); ++i)
					{
						result.data[i] = func(this->data[i]);
					}
					return result;
				}
				// Returns the outer product of two vectors as an (a.size() x b.size()) matrix
				static matrix outer(const std::vector<float> &a, const std::vector<float> &b)
				{
					matrix result(static_cast<uint32_t>(a.size()), static_cast<uint32_t>(b.size()));
					for (size_t r = 0; r < a.size(); r++)
					{
						for (size_t c = 0; c < b.size(); c++)
						{
							result.data[r * b.size() + c] = a[r] * b[c];
						}
					}
					return result;
				}
		};
	}

	/*
		.neu version 3 file format.

		Layout (all little-endian):
			header        64 bytes at offset 0
			tensor map    map_count x 48 bytes at map_offset, followed directly by
			metadata      meta_size bytes of tag/length records at meta_offset
			tensor data   one block per map entry, each at its own alignment
			ecc parity    optional, trailing at ecc_offset, covering [0, ecc_offset)

		Every byte is covered by exactly one CRC-32: header_crc32 covers the header with its
		own field zeroed, map_crc32 covers the map plus the metadata, and every tensor entry
		carries the CRC of its own data block including its padding.
	*/
	namespace binary
	{
		constexpr uint16_t header_bytes = 64;
		constexpr uint16_t tensor_entry_bytes = 48;
		constexpr uint32_t format_version = 300; // 3.00
		constexpr uint32_t format_magic = 0x3355454E; // "NEU3"
		constexpr uint64_t default_alignment = 4;

		// Data types. The codes are written to files, so never renumber them.
		enum class dtype : uint8_t
		{
			fp32 = 0,
			fp16 = 1,
			bf16 = 2,
			int8 = 3,
			uint8 = 4,
			int4 = 5,
			uint4 = 6,
			int16 = 7
		};

		// What a tensor entry holds
		enum class role : uint8_t
		{
			weights = 0,
			biases = 1
		};

		// Canonical names for tensor map entries, for messages and JSON output
		inline const char *dtype_name(uint8_t code)
		{
			switch (static_cast<dtype>(code))
			{
			case dtype::fp32:
				return "fp32";
			case dtype::fp16:
				return "fp16";
			case dtype::bf16:
				return "bf16";
			case dtype::int8:
				return "int8";
			case dtype::uint8:
				return "uint8";
			case dtype::int4:
				return "int4";
			case dtype::uint4:
				return "uint4";
			case dtype::int16:
				return "int16";
			default:
				return "unknown";
			}
		}
		inline const char *role_name(uint8_t code)
		{
			return (code == static_cast<uint8_t>(role::weights)) ? "weights" : (code == static_cast<uint8_t>(role::biases)) ? "biases" : "unknown";
		}

		// ---------- little-endian field helpers ----------

		inline uint16_t get_u16(const uint8_t *bytes)
		{
			return static_cast<uint16_t>(bytes[0] | (static_cast<uint16_t>(bytes[1]) << 8));
		}
		inline uint32_t get_u32(const uint8_t *bytes)
		{
			return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
				   (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
		}
		inline uint64_t get_u64(const uint8_t *bytes)
		{
			return static_cast<uint64_t>(get_u32(bytes)) | (static_cast<uint64_t>(get_u32(bytes + 4)) << 32);
		}
		inline void put_u16(uint8_t *bytes, uint16_t value)
		{
			bytes[0] = static_cast<uint8_t>(value);
			bytes[1] = static_cast<uint8_t>(value >> 8);
		}
		inline void put_u32(uint8_t *bytes, uint32_t value)
		{
			bytes[0] = static_cast<uint8_t>(value);
			bytes[1] = static_cast<uint8_t>(value >> 8);
			bytes[2] = static_cast<uint8_t>(value >> 16);
			bytes[3] = static_cast<uint8_t>(value >> 24);
		}
		inline void put_u64(uint8_t *bytes, uint64_t value)
		{
			put_u32(bytes, static_cast<uint32_t>(value));
			put_u32(bytes + 4, static_cast<uint32_t>(value >> 32));
		}
		inline float get_f32(const uint8_t *bytes)
		{
			const uint32_t bits = get_u32(bytes);
			float value = 0.0f;
			std::memcpy(&value, &bits, sizeof(float));
			return value;
		}
		inline void put_f32(uint8_t *bytes, float value)
		{
			uint32_t bits = 0;
			std::memcpy(&bits, &value, sizeof(float));
			put_u32(bytes, bits);
		}

		// ---------- CRC-32 (ISO-HDLC) ----------
		// The default is slicing-by-8: 8 KB of tables and eight lookups per eight bytes, which is what
		// makes saving and loading fast. Define NEUTRON_SMALL_CRC to build the nibble version instead,
		// which is far slower but needs only 64 bytes of ROM.

#ifdef NEUTRON_SMALL_CRC
		inline uint32_t crc32(const uint8_t *data, size_t length, uint32_t seed = 0)
		{
			static const uint32_t table[16] = {
				0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
				0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
				0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
				0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};

			uint32_t crc = ~seed;
			for (size_t i = 0; i < length; i++)
			{
				crc ^= data[i];
				crc = (crc >> 4) ^ table[crc & 0x0F];
				crc = (crc >> 4) ^ table[crc & 0x0F];
			}
			return ~crc;
		}
#else
		namespace detail
		{
			// Built at compile time, so this is read-only data with no start-up cost
			struct crc32_tables
			{
				uint32_t t[8][256];

				constexpr crc32_tables() : t{}
				{
					for (uint32_t i = 0; i < 256; i++)
					{
						uint32_t c = i;
						for (int bit = 0; bit < 8; bit++)
						{
							c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
						}
						t[0][i] = c;
					}
					for (int k = 1; k < 8; k++)
					{
						for (uint32_t i = 0; i < 256; i++)
						{
							t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFF];
						}
					}
				}
			};
			inline constexpr crc32_tables crc32_table{};
		}

		inline uint32_t crc32(const uint8_t *data, size_t length, uint32_t seed = 0)
		{
			const detail::crc32_tables &table = detail::crc32_table;
			uint32_t crc = ~seed;
			while (length >= 8)
			{
				crc ^= get_u32(data);
				crc = table.t[7][crc & 0xFF] ^ table.t[6][(crc >> 8) & 0xFF] ^ table.t[5][(crc >> 16) & 0xFF] ^ table.t[4][(crc >> 24) & 0xFF]
					^ table.t[3][data[4]] ^ table.t[2][data[5]] ^ table.t[1][data[6]] ^ table.t[0][data[7]];
				data += 8;
				length -= 8;
			}
			while (length >= 4)
			{
				crc ^= get_u32(data);
				crc = table.t[3][crc & 0xFF] ^ table.t[2][(crc >> 8) & 0xFF] ^ table.t[1][(crc >> 16) & 0xFF] ^ table.t[0][(crc >> 24) & 0xFF];
				data += 4;
				length -= 4;
			}
			while (length-- > 0)
			{
				crc = (crc >> 8) ^ table.t[0][(crc ^ *data++) & 0xFF];
			}
			return ~crc;
		}
#endif
		// ---------- numeric formats ----------

		inline bool dtype_valid(uint8_t code) { return code <= static_cast<uint8_t>(dtype::int16); }

		inline uint8_t dtype_bits(dtype type)
		{
			switch (type)
			{
			case dtype::fp32:
				return 32;
			case dtype::fp16:
			case dtype::bf16:
			case dtype::int16:
				return 16;
			case dtype::int8:
			case dtype::uint8:
				return 8;
			case dtype::int4:
			case dtype::uint4:
				return 4;
			}
			return 0;
		}

		inline bool dtype_is_float(dtype type)
		{
			return type == dtype::fp32 || type == dtype::fp16 || type == dtype::bf16;
		}

		// Bytes needed to store `elements` values of `type`, without alignment padding
		inline uint64_t dtype_packed_bytes(dtype type, uint64_t elements)
		{
			return (static_cast<uint64_t>(dtype_bits(type)) * elements + 7) / 8;
		}

		// IEEE 754 binary16, round to nearest even
		inline uint16_t fp16_encode(float value)
		{
			uint32_t bits = 0;
			std::memcpy(&bits, &value, sizeof(float));
			const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
			const uint32_t exponent = (bits >> 23) & 0xFF;
			const uint32_t mantissa = bits & 0x7FFFFF;

			if (exponent == 0xFF)
			{
				return static_cast<uint16_t>(sign | 0x7C00 | (mantissa != 0 ? 0x0200 : 0)); // inf / nan
			}

			int32_t half_exponent = static_cast<int32_t>(exponent) - 127 + 15;
			if (half_exponent >= 0x1F)
			{
				return static_cast<uint16_t>(sign | 0x7C00); // overflow -> inf
			}

			if (half_exponent <= 0)
			{
				// Subnormal range: shift the full 24-bit mantissa down into the 10-bit field
				const int shift = 126 - static_cast<int32_t>(exponent);
				if (shift > 24)
				{
					return static_cast<uint16_t>(sign); // underflow -> signed zero
				}
				const uint32_t full = mantissa | 0x800000;
				uint32_t rounded = full >> shift;
				const uint32_t rest = full & ((1u << shift) - 1);
				const uint32_t halfway = 1u << (shift - 1);
				if (rest > halfway || (rest == halfway && (rounded & 1)))
				{
					rounded++;
				}
				return static_cast<uint16_t>(sign | rounded);
			}

			// Normal range: round to nearest even by adding half an ulp plus the low bit of the result.
			// A mantissa overflow carries into the exponent field on its own, and if that lands on 0x1F
			// the result is an infinity, which is what the overflow check above would have returned.
			const uint32_t rounded = mantissa + 0xFFFu + ((mantissa >> 13) & 1u);
			return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(half_exponent) << 10) + (rounded >> 13)));
		}

		inline float fp16_decode(uint16_t half)
		{
			const uint32_t sign = static_cast<uint32_t>(half & 0x8000) << 16;
			const uint32_t exponent = (half >> 10) & 0x1F;
			uint32_t mantissa = half & 0x3FF;
			uint32_t bits = 0;

			if (exponent == 0)
			{
				if (mantissa == 0)
				{
					bits = sign; // signed zero
				}
				else
				{
					int32_t unbiased = -14;
					while ((mantissa & 0x400) == 0)
					{
						mantissa <<= 1;
						unbiased--;
					}
					mantissa &= 0x3FF;
					bits = sign | (static_cast<uint32_t>(unbiased + 127) << 23) | (mantissa << 13);
				}
			}
			else if (exponent == 0x1F)
			{
				bits = sign | 0x7F800000u | (mantissa << 13); // inf / nan
			}
			else
			{
				bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
			}

			float value = 0.0f;
			std::memcpy(&value, &bits, sizeof(float));
			return value;
		}

		// bfloat16: the top half of a float32, round to nearest even
		inline uint16_t bf16_encode(float value)
		{
			uint32_t bits = 0;
			std::memcpy(&bits, &value, sizeof(float));
			if ((bits & 0x7FFFFFFF) > 0x7F800000) // nan: keep it a quiet nan
			{
				return static_cast<uint16_t>((bits >> 16) | 0x0040);
			}
			const uint32_t rounding = 0x7FFF + ((bits >> 16) & 1);
			return static_cast<uint16_t>((bits + rounding) >> 16);
		}

		inline float bf16_decode(uint16_t half)
		{
			const uint32_t bits = static_cast<uint32_t>(half) << 16;
			float value = 0.0f;
			std::memcpy(&value, &bits, sizeof(float));
			return value;
		}
		namespace detail
		{
			// Quantises one value with the add-a-magic-number trick: 1.5 * 2^23 makes the float addition
			// round to nearest even, which vectorises, and is valid while |t| < 2^22 (always true after
			// the clamp). Only usable while |zero_point| keeps float's fraction, see encode_floats.
			inline int32_t quantise_fast(float value, float inverse_scale, float zero_point, int32_t qmin, int32_t qmax)
			{
				const float lo = static_cast<float>(qmin);
				const float hi = static_cast<float>(qmax);
				float t = value * inverse_scale + zero_point;
				t = t < lo ? lo : (t > hi ? hi : t);
				int32_t q = static_cast<int32_t>(t + 12582912.0f) - 12582912;
				if (q < qmin) q = qmin;
				if (q > qmax) q = qmax;
				return q;
			}
			// The same in double, for tensors whose zero point sits too far from zero for float arithmetic
			inline int32_t quantise_exact(float value, double inverse_scale, double zero_point, int32_t qmin, int32_t qmax)
			{
				long q = std::lround(static_cast<double>(value) * inverse_scale + zero_point);
				if (q < qmin) q = qmin;
				if (q > qmax) q = qmax;
				return static_cast<int32_t>(q);
			}
		}

		// ---------- float <-> stored dtype ----------

		// Quantises a float tensor into `type`. Integer types use an affine scale and zero point:
		// stored = clamp(round(value / scale + zero_point)), value = scale * (stored - zero_point).
		// Encodes into a caller provided buffer of dtype_packed_bytes(type, elements) bytes, which is
		// written in full, so it does not need clearing first
		inline void encode_floats(dtype type, const float *values, size_t elements, uint8_t *packed, float &scale, int32_t &zero_point)
		{
			scale = 1.0f;
			zero_point = 0;

			if (type == dtype::fp32)
			{
				for (size_t i = 0; i < elements; i++)
				{
					put_f32(packed + i * 4, values[i]);
				}
				return;
			}
			if (type == dtype::fp16)
			{
				for (size_t i = 0; i < elements; i++)
				{
					put_u16(packed + i * 2, fp16_encode(values[i]));
				}
				return;
			}
			if (type == dtype::bf16)
			{
				for (size_t i = 0; i < elements; i++)
				{
					put_u16(packed + i * 2, bf16_encode(values[i]));
				}
				return;
			}

			int32_t qmin = 0;
			int32_t qmax = 0;
			switch (type)
			{
			case dtype::int8: qmin = -128; qmax = 127; break;
			case dtype::uint8: qmin = 0; qmax = 255; break;
			case dtype::int4: qmin = -8; qmax = 7; break;
			case dtype::uint4: qmin = 0; qmax = 15; break;
			case dtype::int16: qmin = -32768; qmax = 32767; break;
			default: qmin = 0; qmax = 0; break;
			}
			if (qmin == qmax || elements == 0)
			{
				return;
			}

			float minimum = values[0];
			float maximum = values[0];
			for (size_t i = 1; i < elements; i++)
			{
				const float value = values[i];
				if (value < minimum) minimum = value;
				if (value > maximum) maximum = value;
			}

			if (maximum == minimum)
			{
				// A constant tensor: put the value on an extreme code so it survives exactly. Falling
				// back to a scale of 1 here would round a constant like 0.71 to 1.0.
				if (minimum > 0.0f)
				{
					scale = minimum / static_cast<float>(qmax);
				}
				else if (minimum < 0.0f && qmin < 0)
				{
					scale = minimum / static_cast<float>(qmin);
				}
				else
				{
					scale = 1.0f; // zero, or a negative constant that an unsigned format cannot hold
				}
				zero_point = 0;
			}
			else
			{
				scale = (maximum - minimum) / static_cast<float>(qmax - qmin);
				// The zero point is an int32 and does not have to land inside the code range: a tensor whose
				// values all sit away from zero keeps the full range of codes.
				double zp = static_cast<double>(qmin) - static_cast<double>(minimum) / static_cast<double>(scale);
				if (zp > 2147483647.0)
				{
					zp = 2147483647.0;
				}
				if (zp < -2147483648.0)
				{
					zp = -2147483648.0;
				}
				zero_point = static_cast<int32_t>(std::lround(zp));
			}

			// The type switch is outside the loop so each format gets one plain loop, and the divide by
			// the scale becomes a multiply by its reciprocal. The loop bodies are written once and
			// handed whichever quantiser fits the zero point.
			const double inverse_scale = 1.0 / static_cast<double>(scale);
			const double zp = static_cast<double>(zero_point);
			const bool fast_range = zero_point >= -(1 << 16) && zero_point <= (1 << 16);

			auto encode_codes = [&](auto &&quantise)
			{
				switch (type)
				{
				case dtype::int8:
					for (size_t i = 0; i < elements; i++)
					{
						packed[i] = static_cast<uint8_t>(static_cast<int8_t>(quantise(values[i])));
					}
					break;
				case dtype::uint8:
					for (size_t i = 0; i < elements; i++)
					{
						packed[i] = static_cast<uint8_t>(quantise(values[i]));
					}
					break;
				case dtype::int16:
					for (size_t i = 0; i < elements; i++)
					{
						put_u16(packed + i * 2, static_cast<uint16_t>(static_cast<int16_t>(quantise(values[i]))));
					}
					break;
				case dtype::int4:
				case dtype::uint4:
					// Two codes per byte: the even element goes in the low nibble
					for (size_t i = 0; i < elements; i += 2)
					{
						uint8_t byte = static_cast<uint8_t>(quantise(values[i]) & 0x0F);
						if (i + 1 < elements)
						{
							byte |= static_cast<uint8_t>((quantise(values[i + 1]) & 0x0F) << 4);
						}
						packed[i / 2] = byte;
					}
					break;
				default:
					break;
				}
			};

			if (fast_range)
			{
				const float inverse_float = static_cast<float>(inverse_scale);
				const float zp_float = static_cast<float>(zero_point);
				encode_codes([&](float value) { return detail::quantise_fast(value, inverse_float, zp_float, qmin, qmax); });
			}
			else
			{
				encode_codes([&](float value) { return detail::quantise_exact(value, inverse_scale, zp, qmin, qmax); });
			}
		}

		// The same, reading the values from a vector and writing into a buffer the caller provides
		inline void encode_floats(dtype type, const std::vector<float> &values, uint8_t *packed, float &scale, int32_t &zero_point)
		{
			encode_floats(type, values.data(), values.size(), packed, scale, zero_point);
		}
		// The same, into a vector that is sized and cleared for the caller
		inline void encode_floats(dtype type, const std::vector<float> &values, std::vector<uint8_t> &packed, float &scale, int32_t &zero_point)
		{
			packed.assign(static_cast<size_t>(dtype_packed_bytes(type, values.size())), 0);
			encode_floats(type, values.data(), values.size(), packed.data(), scale, zero_point);
		}
		// Turns a stored tensor back into floats, undoing the quantisation of encode_floats
		inline void decode_floats(dtype type, const uint8_t *packed, uint64_t elements, float scale, int32_t zero_point, std::vector<float> &out)
		{
			out.resize(static_cast<size_t>(elements));
			const float s = scale == 0.0f ? 1.0f : scale;
			const float zp = static_cast<float>(zero_point);

			// The type switch is outside the loop so each format gets one plain loop
			switch (type)
			{
			case dtype::fp32:
				for (size_t i = 0; i < out.size(); i++)
				{
					out[i] = get_f32(packed + i * 4);
				}
				break;
			case dtype::fp16:
				for (size_t i = 0; i < out.size(); i++)
				{
					out[i] = fp16_decode(get_u16(packed + i * 2));
				}
				break;
			case dtype::bf16:
				for (size_t i = 0; i < out.size(); i++)
				{
					out[i] = bf16_decode(get_u16(packed + i * 2));
				}
				break;
			case dtype::int8:
				for (size_t i = 0; i < out.size(); i++)
				{
					out[i] = s * (static_cast<float>(static_cast<int8_t>(packed[i])) - zp);
				}
				break;
			case dtype::uint8:
				for (size_t i = 0; i < out.size(); i++)
				{
					out[i] = s * (static_cast<float>(packed[i]) - zp);
				}
				break;
			case dtype::int16:
				for (size_t i = 0; i < out.size(); i++)
				{
					out[i] = s * (static_cast<float>(static_cast<int16_t>(get_u16(packed + i * 2))) - zp);
				}
				break;
			case dtype::int4:
				// Two codes per byte: the even element is the low nibble, both are sign extended
				for (size_t i = 0; i + 1 < out.size(); i += 2)
				{
					const uint8_t byte = packed[i / 2];
					const int32_t low = static_cast<int8_t>(byte << 4) >> 4;
					const int32_t high = static_cast<int8_t>(byte) >> 4;
					out[i] = s * (static_cast<float>(low) - zp);
					out[i + 1] = s * (static_cast<float>(high) - zp);
				}
				if ((out.size() & 1) != 0)
				{
					const size_t last = out.size() - 1;
					const int32_t low = static_cast<int8_t>(packed[last / 2] << 4) >> 4;
					out[last] = s * (static_cast<float>(low) - zp);
				}
				break;
			case dtype::uint4:
				for (size_t i = 0; i + 1 < out.size(); i += 2)
				{
					const uint8_t byte = packed[i / 2];
					out[i] = s * (static_cast<float>(byte & 0x0F) - zp);
					out[i + 1] = s * (static_cast<float>(byte >> 4) - zp);
				}
				if ((out.size() & 1) != 0)
				{
					const size_t last = out.size() - 1;
					out[last] = s * (static_cast<float>(packed[last / 2] & 0x0F) - zp);
				}
				break;
			default:
				for (size_t i = 0; i < out.size(); i++)
				{
					out[i] = 0.0f;
				}
				break;
			}
		}
		// ---------- header ----------

		// CRC-32 of a header, with the header_crc32 field itself treated as zero
		inline uint32_t header_checksum(const uint8_t *bytes, size_t header_size)
		{
			static const uint8_t zeros[4] = {0, 0, 0, 0};
			uint32_t crc = crc32(bytes, 52);
			crc = crc32(zeros, 4, crc);
			if (header_size > 56)
			{
				crc = crc32(bytes + 56, header_size - 56, crc);
			}
			return crc;
		}

		constexpr uint16_t flag_little_endian = 1;
		constexpr uint8_t checksum_none = 0;
		constexpr uint8_t checksum_crc32 = 1;
		constexpr uint8_t ecc_none = 0;
		constexpr uint8_t ecc_reed_solomon = 1;

		struct header
		{
			uint32_t version = format_version; // fixed point, 300 = v3.00
			uint16_t header_size = header_bytes;
			uint16_t flags = flag_little_endian;
			uint8_t checksum_algo = checksum_crc32;
			uint8_t ecc_scheme = ecc_none;
			uint8_t ecc_strength = 0; // parity bytes per codeword, 0 when no ecc
			uint8_t reserved = 0;
			uint64_t file_size = 0;
			uint64_t map_offset = 0;
			uint32_t map_count = 0;
			uint32_t map_crc32 = 0; // crc of the map and the metadata that follows it
			uint64_t meta_offset = 0;
			uint32_t meta_size = 0;
			uint32_t header_crc32 = 0;
			uint64_t ecc_offset = 0; // start of the parity section, 0 when no ecc

			void serialize(uint8_t *out) const
			{
				put_u32(out + 0, format_magic);
				put_u32(out + 4, version);
				put_u16(out + 8, header_size);
				put_u16(out + 10, flags);
				out[12] = checksum_algo;
				out[13] = ecc_scheme;
				out[14] = ecc_strength;
				out[15] = reserved;
				put_u64(out + 16, file_size);
				put_u64(out + 24, map_offset);
				put_u32(out + 32, map_count);
				put_u32(out + 36, map_crc32);
				put_u64(out + 40, meta_offset);
				put_u32(out + 48, meta_size);
				put_u32(out + 52, header_crc32);
				put_u64(out + 56, ecc_offset);
			}

			// Parses and structurally validates a header from the start of a file of `size` bytes
			bool parse(const uint8_t *bytes, size_t size)
			{
				if (size < header_bytes || get_u32(bytes) != format_magic)
				{
					return false;
				}

				version = get_u32(bytes + 4);
				if (version / 100 != 3)
				{
					return false;
				}
				header_size = get_u16(bytes + 8);
				if (header_size < header_bytes || header_size > size)
				{
					return false;
				}
				flags = get_u16(bytes + 10);
				if (flags != flag_little_endian)
				{
					return false;
				}
				checksum_algo = bytes[12];
				if (checksum_algo > checksum_crc32)
				{
					return false;
				}
				ecc_scheme = bytes[13];
				if (ecc_scheme > ecc_reed_solomon)
				{
					return false;
				}
				ecc_strength = bytes[14];
				reserved = bytes[15];
				if (reserved != 0)
				{
					return false;
				}
				file_size = get_u64(bytes + 16);
				if (file_size != size)
				{
					return false;
				}
				map_offset = get_u64(bytes + 24);
				map_count = get_u32(bytes + 32);
				map_crc32 = get_u32(bytes + 36);
				meta_offset = get_u64(bytes + 40);
				meta_size = get_u32(bytes + 48);
				header_crc32 = get_u32(bytes + 52);
				ecc_offset = get_u64(bytes + 56);

				if (checksum_algo == checksum_crc32 && header_checksum(bytes, header_size) != header_crc32)
				{
					return false;
				}

				// The map and the metadata must sit inside the file, back to back
				if (map_offset < header_size || map_offset > file_size)
				{
					return false;
				}
				const uint64_t map_bytes = static_cast<uint64_t>(map_count) * tensor_entry_bytes;
				if (map_bytes > file_size - map_offset)
				{
					return false;
				}
				const uint64_t map_end = map_offset + map_bytes;
				if (meta_size > 0)
				{
					if (meta_offset != map_end || static_cast<uint64_t>(meta_size) > file_size - meta_offset)
					{
						return false;
					}
				}
				else if (meta_offset != 0)
				{
					return false;
				}
				const uint64_t directory_end = meta_size > 0 ? meta_offset + meta_size : map_end;

				if (ecc_scheme == ecc_reed_solomon)
				{
					// Reed-Solomon: even parity between 2 and 254, codewords of 255 bytes
					if (ecc_strength < 2 || ecc_strength > 254 || (ecc_strength & 1) != 0)
					{
						return false;
					}
					if (ecc_offset < directory_end || ecc_offset > file_size)
					{
						return false;
					}
					const uint64_t k = 255 - ecc_strength;
					const uint64_t codewords = (ecc_offset + k - 1) / k;
					if (codewords * ecc_strength != file_size - ecc_offset)
					{
						return false;
					}
				}
				else if (ecc_strength != 0 || ecc_offset != 0)
				{
					return false;
				}

				return true;
			}
		};

		// ---------- tensor map entry ----------

		struct tensor_entry
		{
			uint16_t layer = 0;
			uint8_t role = 0;
			uint8_t type = 0; // dtype
			uint64_t elements = 0;
			uint64_t offset = 0;
			uint64_t size = 0; // stored bytes including alignment padding
			uint32_t crc32 = 0;
			float scale = 1.0f;
			int32_t zero_point = 0;
			uint32_t quant_group = 0; // 0 = one scale for the whole tensor
			uint32_t reserved = 0;

			void serialize(uint8_t *out) const
			{
				put_u16(out + 0, layer);
				out[2] = role;
				out[3] = type;
				put_u64(out + 4, elements);
				put_u64(out + 12, offset);
				put_u64(out + 20, size);
				put_u32(out + 28, crc32);
				put_f32(out + 32, scale);
				put_u32(out + 36, static_cast<uint32_t>(zero_point));
				put_u32(out + 40, quant_group);
				put_u32(out + 44, reserved);
			}

			bool parse(const uint8_t *in)
			{
				layer = get_u16(in + 0);
				role = in[2];
				type = in[3];
				elements = get_u64(in + 4);
				offset = get_u64(in + 12);
				size = get_u64(in + 20);
				crc32 = get_u32(in + 28);
				scale = get_f32(in + 32);
				zero_point = static_cast<int32_t>(get_u32(in + 36));
				quant_group = get_u32(in + 40);
				reserved = get_u32(in + 44);
				return reserved == 0 && quant_group == 0 && dtype_valid(type) && role <= static_cast<uint8_t>(role::biases);
			}
		};
		// ---------- metadata records ----------
		// tag u16, flags u16 (must be 0), length u32, then the payload padded to 4 bytes

		constexpr uint16_t tag_input_size = 1;  // u32
		constexpr uint16_t tag_layer_table = 2; // u32 count, then per layer: u32 input, u32 output, u32 activation
		constexpr uint16_t tag_name = 3;        // utf-8 text
		constexpr uint16_t tag_description = 4; // utf-8 text
		constexpr uint16_t tag_license = 5;     // utf-8 text
		constexpr uint16_t tag_producer = 6;    // utf-8 text
		constexpr uint16_t tag_created = 7;     // u64 unix seconds
		constexpr uint16_t tag_training = 8;    // u32 seed, u32 epochs, f32 learning rate, f32 final loss, u32 samples
		constexpr uint16_t tag_labels = 9;      // u32 count, then per label: u32 length, utf-8 bytes
		constexpr uint16_t tag_calibration = 10; // f32 temperature, u32 count, f32 bias[count]
		constexpr uint16_t tag_preprocessing = 11; // utf-8 text
		constexpr uint16_t tag_dataset = 12;    // u32 crc32 of the training csv, u64 bytes
		constexpr uint16_t tag_execution_plan = 13; // fixed-point execution plan for stored integer weights

		struct metadata_record
		{
			uint16_t tag = 0;
			const uint8_t *payload = nullptr;
			uint32_t length = 0;
		};

		inline void metadata_add(std::vector<uint8_t> &out, uint16_t tag, const void *payload, uint32_t length)
		{
			const size_t start = out.size();
			const size_t padded = (static_cast<size_t>(length) + 3) & ~static_cast<size_t>(3);
			out.resize(start + 8 + padded, 0);
			put_u16(out.data() + start, tag);
			put_u16(out.data() + start + 2, 0);
			put_u32(out.data() + start + 4, length);
			if (length > 0)
			{
				std::memcpy(out.data() + start + 8, payload, length);
			}
		}

		inline void metadata_add_string(std::vector<uint8_t> &out, uint16_t tag, const std::string &text)
		{
			metadata_add(out, tag, text.data(), static_cast<uint32_t>(text.size()));
		}

		inline bool metadata_parse(const uint8_t *meta, size_t size, std::vector<metadata_record> &out)
		{
			out.clear();
			size_t offset = 0;

			while (offset < size)
			{
				if (size - offset < 8)
				{
					return false;
				}
				const uint16_t tag = get_u16(meta + offset);
				const uint16_t flags = get_u16(meta + offset + 2);
				const uint32_t length = get_u32(meta + offset + 4);
				if (flags != 0)
				{
					return false;
				}
				const size_t padded = (static_cast<size_t>(length) + 3) & ~static_cast<size_t>(3);
				if (padded > size - offset - 8)
				{
					return false;
				}
				for (const metadata_record &existing : out)
				{
					if (existing.tag == tag)
					{
						return false; // the same tag twice is invalid
					}
				}
				out.push_back({tag, meta + offset + 8, length});
				offset += 8 + padded;
			}

			return true;
		}

		inline bool metadata_find(const std::vector<metadata_record> &records, uint16_t tag, metadata_record &out)
		{
			for (const metadata_record &record : records)
			{
				if (record.tag == tag)
				{
					out = record;
					return true;
				}
			}
			return false;
		}
		// ---------- execution plan ----------
		// Optional metadata (tag 13) that gives integer-file inference the fixed-point parameters
		// it cannot get from the stored weight bytes alone: activation scales, integer biases and
		// per-neuron requantisation. The tensor bytes are untouched; the plan only describes how
		// to run the stored affine weights at a chosen weight width.

		inline bool execution_plan_weight_bits(dtype type, int &bits)
		{
			switch (type)
			{
			case dtype::int4:
			case dtype::uint4:
				bits = 4;
				return true;
			case dtype::int8:
			case dtype::uint8:
				bits = 8;
				return true;
			case dtype::int16:
				bits = 16;
				return true;
			default:
				return false;
			}
		}

		namespace plan_detail
		{
			// Same fixed-point requantisation search as quantised_model, parameterised by width.
			inline void choose_requant(int weight_bits, double ratio, double bound, uint8_t &pre_shift_out, uint8_t &post_shift_out, uint64_t &multiplier_out)
			{
				int pre_shift = 0;
				int post_shift = 0;
				uint64_t multiplier = 1;
				if (weight_bits == 16)
				{
					while (bound / std::ldexp(1.0, pre_shift) > 1073741824.0 && pre_shift < 60)
					{
						pre_shift++;
					}
					double scaled = ratio * std::ldexp(1.0, pre_shift);
					while (scaled > 1073741824.0 && pre_shift < 60)
					{
						pre_shift++;
						scaled *= 0.5;
					}
					while (scaled < 536870912.0 && post_shift < 60)
					{
						post_shift++;
						scaled *= 2.0;
					}
					const long long rounded = std::llround(scaled);
					if (rounded < 1)
					{
						multiplier = 1;
					}
					else if (rounded > 1073741824LL)
					{
						multiplier = 1073741824ULL;
					}
					else
					{
						multiplier = static_cast<uint64_t>(rounded);
					}
				}
				else
				{
					while (bound / std::ldexp(1.0, pre_shift) > 32000.0 && pre_shift < 30)
					{
						pre_shift++;
					}
					double scaled = ratio * std::ldexp(1.0, pre_shift);
					while (scaled > 60000.0 && pre_shift < 30)
					{
						pre_shift++;
						scaled *= 0.5;
					}
					while (scaled < 16384.0 && post_shift < 30)
					{
						post_shift++;
						scaled *= 2.0;
					}
					const long rounded = std::lround(scaled);
					if (rounded < 1)
					{
						multiplier = 1;
					}
					else if (rounded > 65535)
					{
						multiplier = 65535;
					}
					else
					{
						multiplier = static_cast<uint64_t>(rounded);
					}
				}
				pre_shift_out = static_cast<uint8_t>(pre_shift);
				post_shift_out = static_cast<uint8_t>(post_shift);
				multiplier_out = multiplier;
			}
		}

		struct execution_plan_layer
		{
			uint32_t input_size = 0;
			uint32_t output_size = 0;
			uint8_t weight_type = 0; // dtype code; int4, uint4, int8, uint8 or int16
			uint8_t activation = 0;  // stored activation code, for validation and softmax handling
			float input_scale = 0.0f;
			float output_scale = 0.0f;
			float weight_scale = 0.0f;
			int32_t weight_zero_point = 0;
			uint32_t weight_crc32 = 0;
			uint32_t bias_crc32 = 0;
			std::vector<int64_t> biases;       // accumulator units
			std::vector<uint64_t> multipliers; // per neuron requantisation multiplier
			std::vector<uint8_t> pre_shifts;
			std::vector<uint8_t> post_shifts;
		};

		struct execution_plan
		{
			uint32_t input_size = 0;
			float input_scale = 0.0f;
			std::vector<execution_plan_layer> layers;
		};

		inline bool encode_execution_plan(const execution_plan &plan, std::vector<uint8_t> &out, std::string &error)
		{
			error.clear();
			out.clear();
			if (!std::isfinite(plan.input_scale) || plan.input_scale <= 0.0f)
			{
				error = "the input scale must be finite and positive";
				return false;
			}
			if (plan.input_size == 0 || plan.layers.empty() || plan.layers.size() > 65535)
			{
				error = "the plan has no layers or too many layers";
				return false;
			}

			out.reserve(20);
			uint8_t field[8] = {0};
			auto add_u32 = [&](uint32_t value) { put_u32(field, value); out.insert(out.end(), field, field + 4); };
			auto add_f32 = [&](float value) { put_f32(field, value); out.insert(out.end(), field, field + 4); };
			add_u32(1);
			add_u32(plan.input_size);
			add_f32(plan.input_scale);
			add_u32(static_cast<uint32_t>(plan.layers.size()));
			add_u32(0);

			for (size_t i = 0; i < plan.layers.size(); i++)
			{
				const execution_plan_layer &layer = plan.layers[i];
				int bits = 0;
				if (layer.input_size == 0 || layer.output_size == 0 || !execution_plan_weight_bits(static_cast<dtype>(layer.weight_type), bits))
				{
					error = "layer " + std::to_string(i) + " has unsupported dimensions or weight dtype";
					return false;
				}
				if (layer.activation > static_cast<uint8_t>(helper::activation_type::softmax))
				{
					error = "layer " + std::to_string(i) + " has an unknown activation";
					return false;
				}
				if (!std::isfinite(layer.input_scale) || layer.input_scale <= 0.0f ||
					!std::isfinite(layer.output_scale) || layer.output_scale <= 0.0f ||
					!std::isfinite(layer.weight_scale) || layer.weight_scale <= 0.0f)
				{
					error = "layer " + std::to_string(i) + " has a non-positive or non-finite scale";
					return false;
				}
				if (i == 0)
				{
					if (layer.input_size != plan.input_size || layer.input_scale != plan.input_scale)
					{
						error = "the first layer does not match the plan input";
						return false;
					}
				}
				else
				{
					const execution_plan_layer &previous = plan.layers[i - 1];
					if (layer.input_size != previous.output_size || layer.input_scale != previous.output_scale)
					{
						error = "layer " + std::to_string(i) + " does not chain from the previous layer";
						return false;
					}
				}
				if (layer.biases.size() != layer.output_size || layer.multipliers.size() != layer.output_size ||
					layer.pre_shifts.size() != layer.output_size || layer.post_shifts.size() != layer.output_size)
				{
					error = "layer " + std::to_string(i) + " has mismatched per-neuron arrays";
					return false;
				}

				add_u32(layer.input_size);
				add_u32(layer.output_size);
				out.push_back(layer.weight_type);
				out.push_back(layer.activation);
				out.push_back(0);
				out.push_back(0);
				add_f32(layer.input_scale);
				add_f32(layer.output_scale);
				add_f32(layer.weight_scale);
				add_u32(static_cast<uint32_t>(layer.weight_zero_point));
				add_u32(layer.weight_crc32);
				add_u32(layer.bias_crc32);

				if (bits == 16)
				{
					for (const int64_t bias : layer.biases)
					{
						put_u64(field, static_cast<uint64_t>(bias));
						out.insert(out.end(), field, field + 8);
					}
					for (const uint64_t multiplier : layer.multipliers)
					{
						if (multiplier > 0x7FFFFFFFFFFFFFFFULL)
						{
							error = "layer " + std::to_string(i) + " has an out of range multiplier";
							return false;
						}
						put_u64(field, multiplier);
						out.insert(out.end(), field, field + 8);
					}
				}
				else
				{
					for (const int64_t bias : layer.biases)
					{
						if (bias < -2147483648LL || bias > 2147483647LL)
						{
							error = "layer " + std::to_string(i) + " has an out of range bias";
							return false;
						}
						put_u32(field, static_cast<uint32_t>(static_cast<int32_t>(bias)));
						out.insert(out.end(), field, field + 4);
					}
					for (const uint64_t multiplier : layer.multipliers)
					{
						if (multiplier > 65535)
						{
							error = "layer " + std::to_string(i) + " has an out of range multiplier";
							return false;
						}
						put_u16(field, static_cast<uint16_t>(multiplier));
						out.insert(out.end(), field, field + 2);
					}
				}
				const uint8_t shift_limit = bits == 16 ? 60 : 30;
				for (const uint8_t shift : layer.pre_shifts)
				{
					if (shift > shift_limit)
					{
						error = "layer " + std::to_string(i) + " has an out of range pre shift";
						return false;
					}
					out.push_back(shift);
				}
				for (const uint8_t shift : layer.post_shifts)
				{
					if (shift > shift_limit)
					{
						error = "layer " + std::to_string(i) + " has an out of range post shift";
						return false;
					}
					out.push_back(shift);
				}
			}
			return true;
		}

		inline bool decode_execution_plan(const uint8_t *payload, size_t length, execution_plan &out)
		{
			out = execution_plan{};
			size_t cursor = 0;
			auto read_u32 = [&](uint32_t &value) -> bool
			{
				if (length - cursor < 4)
				{
					return false;
				}
				value = get_u32(payload + cursor);
				cursor += 4;
				return true;
			};
			auto read_f32 = [&](float &value) -> bool
			{
				if (length - cursor < 4)
				{
					return false;
				}
				value = get_f32(payload + cursor);
				cursor += 4;
				return true;
			};

			uint32_t version = 0;
			uint32_t layer_count = 0;
			uint32_t reserved = 0;
			if (!read_u32(version) || version != 1 || !read_u32(out.input_size) || !read_f32(out.input_scale) ||
				!read_u32(layer_count) || !read_u32(reserved) || reserved != 0)
			{
				return false;
			}
			if (out.input_size == 0 || layer_count == 0 || layer_count > 65535 ||
				!std::isfinite(out.input_scale) || out.input_scale <= 0.0f ||
				static_cast<uint64_t>(layer_count) * 36u > static_cast<uint64_t>(length - cursor))
			{
				return false;
			}
			out.layers.resize(layer_count);
			for (uint32_t i = 0; i < layer_count; i++)
			{
				execution_plan_layer &layer = out.layers[i];
				if (length - cursor < 36)
				{
					return false;
				}
				layer.input_size = get_u32(payload + cursor);
				layer.output_size = get_u32(payload + cursor + 4);
				layer.weight_type = payload[cursor + 8];
				layer.activation = payload[cursor + 9];
				if (payload[cursor + 10] != 0 || payload[cursor + 11] != 0)
				{
					return false;
				}
				layer.input_scale = get_f32(payload + cursor + 12);
				layer.output_scale = get_f32(payload + cursor + 16);
				layer.weight_scale = get_f32(payload + cursor + 20);
				layer.weight_zero_point = static_cast<int32_t>(get_u32(payload + cursor + 24));
				layer.weight_crc32 = get_u32(payload + cursor + 28);
				layer.bias_crc32 = get_u32(payload + cursor + 32);
				cursor += 36;

				int bits = 0;
				if (layer.input_size == 0 || layer.output_size == 0 ||
					!execution_plan_weight_bits(static_cast<dtype>(layer.weight_type), bits) ||
					layer.activation > static_cast<uint8_t>(helper::activation_type::softmax) ||
					!std::isfinite(layer.input_scale) || layer.input_scale <= 0.0f ||
					!std::isfinite(layer.output_scale) || layer.output_scale <= 0.0f ||
					!std::isfinite(layer.weight_scale) || layer.weight_scale <= 0.0f)
				{
					return false;
				}
				if (i == 0)
				{
					if (layer.input_size != out.input_size || layer.input_scale != out.input_scale)
					{
						return false;
					}
				}
				else if (layer.input_size != out.layers[i - 1].output_size || layer.input_scale != out.layers[i - 1].output_scale)
				{
					return false;
				}
				const uint64_t count = layer.output_size;
				const uint64_t bias_bytes = bits == 16 ? 8 : 4;
				const uint64_t multiplier_bytes = bits == 16 ? 8 : 2;
				if (count > (length - cursor) / (bias_bytes + multiplier_bytes + 2))
				{
					return false;
				}
				layer.biases.resize(static_cast<size_t>(count));
				layer.multipliers.resize(static_cast<size_t>(count));
				layer.pre_shifts.resize(static_cast<size_t>(count));
				layer.post_shifts.resize(static_cast<size_t>(count));
				if (bits == 16)
				{
					for (uint64_t j = 0; j < count; j++)
					{
						layer.biases[static_cast<size_t>(j)] = static_cast<int64_t>(get_u64(payload + cursor));
						cursor += 8;
					}
					for (uint64_t j = 0; j < count; j++)
					{
						layer.multipliers[static_cast<size_t>(j)] = get_u64(payload + cursor);
						cursor += 8;
					}
				}
				else
				{
					for (uint64_t j = 0; j < count; j++)
					{
						layer.biases[static_cast<size_t>(j)] = static_cast<int32_t>(get_u32(payload + cursor));
						cursor += 4;
					}
					for (uint64_t j = 0; j < count; j++)
					{
						layer.multipliers[static_cast<size_t>(j)] = get_u16(payload + cursor);
						cursor += 2;
					}
				}
				const uint8_t shift_limit = bits == 16 ? 60 : 30;
				for (uint64_t j = 0; j < count; j++)
				{
					layer.pre_shifts[static_cast<size_t>(j)] = payload[cursor++];
					if (layer.pre_shifts[static_cast<size_t>(j)] > shift_limit)
					{
						return false;
					}
				}
				for (uint64_t j = 0; j < count; j++)
				{
					layer.post_shifts[static_cast<size_t>(j)] = payload[cursor++];
					if (layer.post_shifts[static_cast<size_t>(j)] > shift_limit)
					{
						return false;
					}
				}
			}
			return cursor == length;
		}

		// ---------- Reed-Solomon over GF(256) ----------
		// Field built from x^8 + x^4 + x^3 + x^2 + 1 (0x11D) with generator 2.

		namespace gf256
		{
			inline const uint8_t *exp_table()
			{
				static const uint8_t *table = []()
				{
					static uint8_t values[512];
					uint32_t value = 1;
					for (int i = 0; i < 255; i++)
					{
						values[i] = static_cast<uint8_t>(value);
						value <<= 1;
						if (value & 0x100)
						{
							value ^= 0x11D;
						}
					}
					for (int i = 255; i < 512; i++)
					{
						values[i] = values[i - 255];
					}
					return values;
				}();
				return table;
			}

			inline const uint8_t *log_table()
			{
				static const uint8_t *table = []()
				{
					static uint8_t values[256];
					const uint8_t *exponents = exp_table();
					for (int i = 0; i < 255; i++)
					{
						values[exponents[i]] = static_cast<uint8_t>(i);
					}
					return values;
				}();
				return table;
			}

			inline uint8_t multiply(uint8_t a, uint8_t b)
			{
				if (a == 0 || b == 0)
				{
					return 0;
				}
				return exp_table()[static_cast<int>(log_table()[a]) + static_cast<int>(log_table()[b])];
			}

			inline uint8_t divide(uint8_t a, uint8_t b)
			{
				if (a == 0)
				{
					return 0;
				}
				return exp_table()[static_cast<int>(log_table()[a]) + 255 - static_cast<int>(log_table()[b])];
			}

			// 2 raised to `exponent`, which may be negative
			inline uint8_t power(int exponent)
			{
				int reduced = exponent % 255;
				if (reduced < 0)
				{
					reduced += 255;
				}
				return exp_table()[reduced];
			}
		}

		// Generator polynomial of degree p with roots 2^0 .. 2^(p-1), highest coefficient first
		inline void rs_generator(uint8_t p, uint8_t *gen)
		{
			for (uint8_t i = 0; i <= p; i++)
			{
				gen[i] = 0;
			}
			gen[0] = 1;

			for (uint8_t root = 0; root < p; root++)
			{
				const uint8_t alpha = gf256::power(root);
				// multiply by (x + alpha), working from the constant term upwards so nothing is overwritten too early
				gen[root + 1] = gf256::multiply(gen[root], alpha);
				for (uint8_t j = root; j >= 1; j--)
				{
					gen[j] = gen[j] ^ gf256::multiply(gen[j - 1], alpha);
				}
			}
		}

		// A 256-entry row of multiply(x, coefficient), so one byte-wise field multiply is one load
		struct rs_mul_table
		{
			uint8_t row[256];
		};

		inline void rs_fill_mul_table(rs_mul_table &table, uint8_t coefficient)
		{
			for (int x = 0; x < 256; x++)
			{
				table.row[x] = gf256::multiply(static_cast<uint8_t>(x), coefficient);
			}
		}

		// Parity bytes of one codeword: p parity bytes for k data bytes, parity first in parity[0].
		// `tables[m]` multiplies by the generator's coefficient gen[m + 1].
		inline void rs_parity(const rs_mul_table *tables, const uint8_t *data, size_t k, uint8_t p, uint8_t *parity)
		{
			// remainder[0] is the highest degree coefficient
			uint8_t remainder[255];
			for (uint8_t i = 0; i < p; i++)
			{
				remainder[i] = 0;
			}

			for (size_t n = 0; n < k + p; n++)
			{
				// The p zeros after the data are what shift the message up by x^p
				const uint8_t coefficient = n < k ? data[n] : 0;
				const uint8_t factor = remainder[0];
				for (uint8_t j = 0; static_cast<uint8_t>(j + 1) < p; j++)
				{
					remainder[j] = remainder[j + 1] ^ tables[j].row[factor];
				}
				remainder[p - 1] = coefficient ^ tables[p - 1].row[factor];
			}

			for (uint8_t j = 0; j < p; j++)
			{
				parity[j] = remainder[j];
			}
		}

		// Parity of two codewords at once: the two byte-wide lookup chains are independent, so running
		// them side by side hides the latency of the table loads
		inline void rs_parity_pair(const rs_mul_table *tables, const uint8_t *data0, const uint8_t *data1, size_t k, uint8_t p, uint8_t *parity0, uint8_t *parity1)
		{
			uint8_t remainder0[255];
			uint8_t remainder1[255];
			for (uint8_t i = 0; i < p; i++)
			{
				remainder0[i] = 0;
				remainder1[i] = 0;
			}

			for (size_t n = 0; n < k + p; n++)
			{
				const uint8_t coefficient0 = n < k ? data0[n] : 0;
				const uint8_t coefficient1 = n < k ? data1[n] : 0;
				const uint8_t factor0 = remainder0[0];
				const uint8_t factor1 = remainder1[0];
				for (uint8_t j = 0; static_cast<uint8_t>(j + 1) < p; j++)
				{
					remainder0[j] = remainder0[j + 1] ^ tables[j].row[factor0];
					remainder1[j] = remainder1[j + 1] ^ tables[j].row[factor1];
				}
				remainder0[p - 1] = coefficient0 ^ tables[p - 1].row[factor0];
				remainder1[p - 1] = coefficient1 ^ tables[p - 1].row[factor1];
			}

			for (uint8_t j = 0; j < p; j++)
			{
				parity0[j] = remainder0[j];
				parity1[j] = remainder1[j];
			}
		}

		// The generator's multiplication tables for one strength, so many codewords can share them
		inline void rs_parity_tables(uint8_t p, std::vector<rs_mul_table> &tables)
		{
			uint8_t gen[256];
			rs_generator(p, gen);
			tables.resize(p);
			for (uint8_t m = 0; m < p; m++)
			{
				rs_fill_mul_table(tables[m], gen[m + 1]);
			}
		}

		// Parity of a single codeword, building the tables itself
		inline void rs_parity(const uint8_t *data, size_t k, uint8_t p, uint8_t *parity)
		{
			std::vector<rs_mul_table> tables;
			rs_parity_tables(p, tables);
			rs_parity(tables.data(), data, k, p, parity);
		}
		// The syndrome multiplication tables for one strength: `tables[j]` multiplies by 2^j
		inline void rs_syndrome_tables(uint8_t p, std::vector<rs_mul_table> &tables)
		{
			tables.resize(p);
			for (uint8_t j = 0; j < p; j++)
			{
				rs_fill_mul_table(tables[j], gf256::power(j));
			}
		}

		// True when one 255 byte codeword has all-zero syndromes. `syndrome_tables` come from
		// rs_syndrome_tables.
		inline bool rs_check(const uint8_t *codeword, const rs_mul_table *syndrome_tables, uint8_t p)
		{
			for (uint8_t j = 0; j < p; j++)
			{
				const rs_mul_table &table = syndrome_tables[j];
				uint8_t value = 0;
				for (size_t i = 0; i < 255; i++)
				{
					value = table.row[value] ^ codeword[i];
				}
				if (value != 0)
				{
					return false;
				}
			}
			return true;
		}

		// Corrects up to p/2 byte errors in one 255 byte codeword (k data + p parity) in place.
		// `syndrome_tables` come from rs_syndrome_tables. Returns the amount of corrected bytes, or -1
		// when the errors cannot be corrected.
		inline int rs_correct(uint8_t *codeword, const rs_mul_table *syndrome_tables, uint8_t p)
		{
			const size_t n = 255;

			// Syndromes S_j = codeword(2^j), j = 0 .. p-1
			uint8_t syndrome[255];
			bool clean = true;
			// Two syndromes are computed together so their lookup chains overlap
			uint8_t j = 0;
			for (; static_cast<uint8_t>(j + 1) < p; j += 2)
			{
				uint8_t value0 = 0;
				uint8_t value1 = 0;
				const rs_mul_table &table0 = syndrome_tables[j];
				const rs_mul_table &table1 = syndrome_tables[j + 1];
				for (size_t i = 0; i < n; i++)
				{
					const uint8_t byte = codeword[i];
					value0 = table0.row[value0] ^ byte;
					value1 = table1.row[value1] ^ byte;
				}
				syndrome[j] = value0;
				syndrome[j + 1] = value1;
				if (value0 != 0 || value1 != 0)
				{
					clean = false;
				}
			}
			if (j < p)
			{
				uint8_t value = 0;
				const rs_mul_table &table = syndrome_tables[j];
				for (size_t i = 0; i < n; i++)
				{
					value = table.row[value] ^ codeword[i];
				}
				syndrome[j] = value;
				if (value != 0)
				{
					clean = false;
				}
			}
			if (clean)
			{
				return 0;
			}

			// Berlekamp-Massey for the error locator C(x) = 1 + C_1 x + ... + C_L x^L
			uint8_t C[256];
			uint8_t B[256];
			uint8_t T[256];
			for (int i = 0; i < 256; i++)
			{
				C[i] = 0;
				B[i] = 0;
			}
			C[0] = 1;
			B[0] = 1;

			int L = 0;
			int m = 1;
			uint8_t b = 1;

			for (int step = 0; step < p; step++)
			{
				uint8_t discrepancy = syndrome[step];
				for (int i = 1; i <= L; i++)
				{
					discrepancy ^= gf256::multiply(C[i], syndrome[step - i]);
				}

				if (discrepancy == 0)
				{
					m++;
					continue;
				}

				std::memcpy(T, C, sizeof(T));
				const uint8_t factor = gf256::divide(discrepancy, b);
				for (int i = 0; i + m < 256; i++)
				{
					C[i + m] ^= gf256::multiply(factor, B[i]);
				}

				if (2 * L <= step)
				{
					L = step + 1 - L;
					std::memcpy(B, T, sizeof(B));
					b = discrepancy;
					m = 1;
				}
				else
				{
					m++;
				}
			}

			if (L == 0 || L > static_cast<int>(p) / 2)
			{
				return -1; // too many errors for the parity available
			}

			// Chien search: the roots of C(x) are the inverses of the error locators
			int positions[256];
			int count = 0;
			for (int i = 0; i < static_cast<int>(n); i++)
			{
				const uint8_t xinv = gf256::power(-(static_cast<int>(n) - 1 - i));
				uint8_t value = 0;
				for (int k = L; k >= 0; k--)
				{
					value = gf256::multiply(value, xinv) ^ C[k];
				}
				if (value == 0)
				{
					positions[count] = i;
					count++;
				}
			}
			if (count != L)
			{
				return -1;
			}

			// Forney: e = X * omega(X^-1) / C'(X^-1), with omega(x) = S(x) C(x) mod x^p
			uint8_t omega[256];
			for (int i = 0; i < p; i++)
			{
				uint8_t sum = 0;
				for (int k = 0; k <= i; k++)
				{
					sum ^= gf256::multiply(syndrome[i - k], C[k]);
				}
				omega[i] = sum;
			}

			for (int t = 0; t < count; t++)
			{
				const int i = positions[t];
				const int exponent = static_cast<int>(n) - 1 - i;
				const uint8_t x = gf256::power(exponent);
				const uint8_t xinv = gf256::power(-exponent);

				uint8_t value = 0;
				for (int k = static_cast<int>(p) - 1; k >= 0; k--)
				{
					value = gf256::multiply(value, xinv) ^ omega[k];
				}

				// derivative of C(x): only odd powers survive in GF(2^m)
				uint8_t derivative = 0;
				for (int degree = L - 1; degree >= 0; degree--)
				{
					const uint8_t coefficient = ((degree + 1) % 2 == 1) ? C[degree + 1] : 0;
					derivative = gf256::multiply(derivative, xinv) ^ coefficient;
				}
				if (derivative == 0)
				{
					return -1;
				}

				codeword[i] ^= gf256::multiply(x, gf256::divide(value, derivative));
			}

			// The corrected codeword must now have no syndromes
			for (uint8_t j = 0; j < p; j++)
			{
				const uint8_t x = gf256::power(j);
				uint8_t value = 0;
				for (size_t i = 0; i < n; i++)
				{
					value = gf256::multiply(value, x) ^ codeword[i];
				}
				if (value != 0)
				{
					return -1;
				}
			}

			return count;
		}
		// Correction of a single codeword, building the syndrome tables itself
		inline int rs_correct(uint8_t *codeword, uint8_t p)
		{
			std::vector<rs_mul_table> tables;
			rs_syndrome_tables(p, tables);
			return rs_correct(codeword, tables.data(), p);
		}
		// Parity for a protected region of `data_size` bytes: `strength` parity bytes per 255 byte
		// codeword. Data byte i belongs to codeword (i % codewords), so a contiguous burst of up to
		// `codewords` bytes touches every codeword at most once.
		inline bool ecc_parity(const uint8_t *data, uint64_t data_size, uint8_t strength, std::vector<uint8_t> &parity)
		{
			parity.clear();
			if (strength == 0)
			{
				return true;
			}
			if (strength < 2 || strength > 254 || (strength & 1) != 0)
			{
				return false;
			}

			const uint64_t k = 255 - strength;
			const uint64_t codewords = (data_size + k - 1) / k;
			parity.assign(static_cast<size_t>(codewords * strength), 0);

			// The parity tables only depend on the strength, so every codeword shares them
			std::vector<rs_mul_table> parity_tables;
			rs_parity_tables(strength, parity_tables);

			// Two codewords at a time, so the two remainder loops overlap
			std::vector<uint8_t> codeword0(255, 0);
			std::vector<uint8_t> codeword1(255, 0);
			uint64_t c = 0;
			for (; c + 1 < codewords; c += 2)
			{
				std::fill(codeword0.begin(), codeword0.end(), 0);
				std::fill(codeword1.begin(), codeword1.end(), 0);
				for (uint64_t j = 0; j < k; j++)
				{
					const uint64_t index0 = c + j * codewords;
					const uint64_t index1 = c + 1 + j * codewords;
					codeword0[j] = index0 < data_size ? data[index0] : 0;
					codeword1[j] = index1 < data_size ? data[index1] : 0;
				}

				rs_parity_pair(parity_tables.data(), codeword0.data(), codeword1.data(), static_cast<size_t>(k), strength, codeword0.data() + k, codeword1.data() + k);

				for (uint64_t p = 0; p < strength; p++)
				{
					parity[static_cast<size_t>(c * strength + p)] = codeword0[k + p];
					parity[static_cast<size_t>((c + 1) * strength + p)] = codeword1[k + p];
				}
			}
			for (; c < codewords; c++)
			{
				std::fill(codeword0.begin(), codeword0.end(), 0);
				for (uint64_t j = 0; j < k; j++)
				{
					const uint64_t index = c + j * codewords;
					codeword0[j] = index < data_size ? data[index] : 0;
				}

				rs_parity(parity_tables.data(), codeword0.data(), static_cast<size_t>(k), strength, codeword0.data() + k);

				for (uint64_t p = 0; p < strength; p++)
				{
					parity[static_cast<size_t>(c * strength + p)] = codeword0[k + p];
				}
			}

			return true;
		}

		// Corrects a protected region in place against its parity section.
		// Returns the amount of corrected bytes, or -1 when the region cannot be corrected.
		inline int ecc_correct(uint8_t *data, uint64_t data_size, uint8_t *parity, uint8_t strength)
		{
			if (strength == 0)
			{
				return 0;
			}
			if (strength < 2 || strength > 254 || (strength & 1) != 0)
			{
				return -1;
			}

			const uint64_t k = 255 - strength;
			const uint64_t codewords = (data_size + k - 1) / k;
			int corrected = 0;

			// The syndrome tables only depend on the strength, so every codeword shares them
			std::vector<rs_mul_table> syndrome_tables;
			rs_syndrome_tables(strength, syndrome_tables);

			std::vector<uint8_t> codeword(255, 0);
			for (uint64_t c = 0; c < codewords; c++)
			{
				std::fill(codeword.begin(), codeword.end(), 0);
				for (uint64_t j = 0; j < k; j++)
				{
					const uint64_t index = c + j * codewords;
					if (index < data_size)
					{
						codeword[j] = data[index];
					}
				}
				for (uint64_t p = 0; p < strength; p++)
				{
					codeword[k + p] = parity[c * strength + p];
				}

				const int result = rs_correct(codeword.data(), syndrome_tables.data(), strength);
				if (result < 0)
				{
					return -1;
				}
				corrected += result;

				for (uint64_t j = 0; j < k; j++)
				{
					const uint64_t index = c + j * codewords;
					if (index < data_size)
					{
						data[index] = codeword[j];
					}
				}
				for (uint64_t p = 0; p < strength; p++)
				{
					parity[c * strength + p] = codeword[k + p];
				}
			}

			return corrected;
		}

		// Checks a protected region against its parity section without modifying either.
		// Returns true only when every codeword has no syndromes.
		inline bool ecc_check(const uint8_t *data, uint64_t data_size, const uint8_t *parity, uint8_t strength)
		{
			if (strength == 0)
			{
				return true;
			}
			if (strength < 2 || strength > 254 || (strength & 1) != 0)
			{
				return false;
			}

			const uint64_t k = 255 - strength;
			const uint64_t codewords = (data_size + k - 1) / k;

			// The syndrome tables only depend on the strength, so every codeword shares them
			std::vector<rs_mul_table> syndrome_tables;
			rs_syndrome_tables(strength, syndrome_tables);

			std::vector<uint8_t> codeword(255, 0);
			for (uint64_t c = 0; c < codewords; c++)
			{
				std::fill(codeword.begin(), codeword.end(), 0);
				for (uint64_t j = 0; j < k; j++)
				{
					const uint64_t index = c + j * codewords;
					if (index < data_size)
					{
						codeword[j] = data[index];
					}
				}
				for (uint64_t p = 0; p < strength; p++)
				{
					codeword[k + p] = parity[c * strength + p];
				}
				if (!rs_check(codeword.data(), syndrome_tables.data(), strength))
				{
					return false;
				}
			}

			return true;
		}
		// ---------- describing a model (tier one metadata) ----------

		struct training_info
		{
			uint32_t seed = 0;
			uint32_t epochs = 0;
			float learning_rate = 0.0f;
			float final_loss = 0.0f;
			uint32_t samples = 0;
		};

		struct model_info
		{
			std::string name;
			std::string description;
			std::string license;
			std::string producer;
			uint64_t created = 0; // unix seconds, 0 = not written
			bool has_training = false;
			training_info training;
			std::vector<std::string> labels; // one class label per output, optional
			bool has_calibration = false;
			float temperature = 1.0f; // p = softmax(logits / temperature + bias)
			std::vector<float> bias;  // one per output, optional; bias[0] is the softmax gauge zero
			std::string preprocessing; // free text describing how inputs are fed to the model
			bool has_dataset = false;
			uint32_t dataset_crc32 = 0; // crc-32 of the training csv file's bytes
			uint64_t dataset_bytes = 0;
		};

		// One layer as stored in the metadata's layer table
		struct layer_info
		{
			uint32_t input_size = 0;
			uint32_t output_size = 0;
			uint32_t activation = 0;
		};

		struct save_options
		{
			dtype weights_dtype = dtype::fp32;
			dtype biases_dtype = dtype::fp32;
			uint16_t alignment = 4; // power of two, each block is padded to it
			bool checksums = true;
			uint8_t ecc_strength = 0; // parity bytes per codeword, 0 = no error correction
			model_info info;
		};

		struct tensor_data
		{
			uint16_t layer = 0;
			uint8_t role = 0; // role::weights or role::biases
			dtype type = dtype::fp32;
			std::vector<float> values;
		};

		// A tensor on its way into a file: the same fields as tensor_data, but by reference so the
		// weights are not copied on the way out
		struct tensor_view
		{
			uint16_t layer = 0;
			uint8_t role = 0; // role::weights or role::biases
			dtype type = dtype::fp32;
			const float *values = nullptr;
			size_t elements = 0;
		};

		inline uint64_t align_up(uint64_t value, uint64_t alignment)
		{
			return (value + alignment - 1) / alignment * alignment;
		}
		// ---------- writing ----------

		// Writes a complete v3 image. Two passes: sizes are worked out first, then the bytes are laid down.
		// Builds the whole v3 .neu image in memory: the same bytes write_image() puts in a file
		inline bool build_image(std::vector<uint8_t> &image, const std::vector<tensor_view> &tensors, const std::vector<uint8_t> &metadata, const save_options &options)
		{
			const uint64_t alignment = options.alignment == 0 ? 1 : options.alignment;
			if ((alignment & (alignment - 1)) != 0)
			{
				NEUTRON_CERR << "build_image: alignment must be a power of two\n";
				return false;
			}
			if (options.ecc_strength != 0 && (options.ecc_strength < 2 || options.ecc_strength > 254 || (options.ecc_strength & 1) != 0))
			{
				NEUTRON_CERR << "build_image: ecc strength must be an even number between 2 and 254\n";
				return false;
			}

			// The entry sizes only depend on the dtype and element count, so the layout can be settled
			// before the payloads are encoded
			std::vector<tensor_entry> entries(tensors.size());
			for (size_t i = 0; i < tensors.size(); i++)
			{
				entries[i].layer = tensors[i].layer;
				entries[i].role = tensors[i].role;
				entries[i].type = static_cast<uint8_t>(tensors[i].type);
				entries[i].elements = tensors[i].elements;
				entries[i].size = align_up(dtype_packed_bytes(tensors[i].type, tensors[i].elements), alignment);
			}

			const uint64_t map_offset = header_bytes;
			const uint64_t map_size = static_cast<uint64_t>(tensor_entry_bytes) * entries.size();
			const uint64_t meta_offset = metadata.empty() ? 0 : map_offset + map_size;
			const uint64_t meta_size = metadata.size();

			uint64_t cursor = align_up(map_offset + map_size + meta_size, alignment);
			for (size_t i = 0; i < entries.size(); i++)
			{
				entries[i].offset = align_up(cursor, alignment);
				cursor = entries[i].offset + entries[i].size;
			}

			const uint64_t data_end = cursor;
			const uint64_t ecc_offset = options.ecc_strength > 0 ? data_end : 0;
			uint64_t parity_size = 0;
			if (options.ecc_strength > 0)
			{
				const uint64_t k = 255 - options.ecc_strength;
				parity_size = ((data_end + k - 1) / k) * options.ecc_strength;
			}
			const uint64_t file_size = data_end + parity_size;
			if (file_size > static_cast<uint64_t>(SIZE_MAX) || entries.size() > UINT32_MAX)
			{
				NEUTRON_CERR << "build_image: model is too large for this platform\n";
				return false;
			}

			image.assign(static_cast<size_t>(file_size), 0);

			// Tensor payloads, encoded straight into the image so they are only written once, and their
			// checksums. The image starts zeroed, so the padding up to the block size is already in place.
			for (size_t i = 0; i < entries.size(); i++)
			{
				float scale = 1.0f;
				int32_t zero_point = 0;
				encode_floats(tensors[i].type, tensors[i].values, tensors[i].elements, image.data() + entries[i].offset, scale, zero_point);
				entries[i].scale = scale;
				entries[i].zero_point = zero_point;
				entries[i].crc32 = options.checksums ? crc32(image.data() + entries[i].offset, static_cast<size_t>(entries[i].size)) : 0;
			}

			// Tensor map
			for (size_t i = 0; i < entries.size(); i++)
			{
				entries[i].serialize(image.data() + map_offset + i * tensor_entry_bytes);
			}

			// Metadata, directly after the map
			if (!metadata.empty())
			{
				std::memcpy(image.data() + meta_offset, metadata.data(), metadata.size());
			}

			// Header, last, because its checksums cover everything above
			header head;
			head.checksum_algo = options.checksums ? checksum_crc32 : checksum_none;
			head.ecc_scheme = options.ecc_strength > 0 ? ecc_reed_solomon : ecc_none;
			head.ecc_strength = options.ecc_strength;
			head.file_size = file_size;
			head.map_offset = map_offset;
			head.map_count = static_cast<uint32_t>(entries.size());
			head.meta_offset = meta_offset;
			head.meta_size = static_cast<uint32_t>(meta_size);
			head.ecc_offset = ecc_offset;

			if (options.checksums)
			{
				const uint64_t directory_end = meta_size > 0 ? meta_offset + meta_size : map_offset + map_size;
				head.map_crc32 = crc32(image.data() + map_offset, static_cast<size_t>(directory_end - map_offset));
			}

			uint8_t header_data[header_bytes];
			head.header_crc32 = 0;
			head.serialize(header_data);
			if (options.checksums)
			{
				head.header_crc32 = header_checksum(header_data, header_bytes);
				head.serialize(header_data);
			}
			std::memcpy(image.data(), header_data, header_bytes);

			// Parity covers everything before it, so it is added after the header is final
			if (options.ecc_strength > 0)
			{
				std::vector<uint8_t> parity;
				if (!ecc_parity(image.data(), ecc_offset, options.ecc_strength, parity) || parity.size() != static_cast<size_t>(parity_size))
				{
					NEUTRON_CERR << "build_image: failed to compute the error correction parity\n";
					return false;
				}
				std::memcpy(image.data() + ecc_offset, parity.data(), parity.size());
			}

			return true;
		}
#ifndef NEUTRON_NO_IO
		// Writes the image build_image() makes to a file
		inline bool write_image(const char *location, const std::vector<tensor_view> &tensors, const std::vector<uint8_t> &metadata, const save_options &options)
		{
			std::vector<uint8_t> image;
			if (!build_image(image, tensors, metadata, options))
			{
				return false;
			}
			std::ofstream file(location, std::ios::binary | std::ios::trunc);
			if (!file.is_open())
			{
				NEUTRON_CERR << "write_image: failed to open \"" << location << "\"\n";
				return false;
			}
			file.write(reinterpret_cast<const char *>(image.data()), static_cast<std::streamsize>(image.size()));
			if (!file)
			{
				NEUTRON_CERR << "write_image: failed to write \"" << location << "\"\n";
				return false;
			}
			return true;
		}
#endif
		// The same, from tensors held by value
#ifndef NEUTRON_NO_IO
		inline bool write_image(const char *location, const std::vector<tensor_data> &tensors, const std::vector<uint8_t> &metadata, const save_options &options)
		{
			std::vector<tensor_view> views(tensors.size());
			for (size_t i = 0; i < tensors.size(); i++)
			{
				views[i].layer = tensors[i].layer;
				views[i].role = tensors[i].role;
				views[i].type = tensors[i].type;
				views[i].values = tensors[i].values.data();
				views[i].elements = tensors[i].values.size();
			}
			return write_image(location, views, metadata, options);
		}
#endif
		// ---------- network metadata ----------

		// Builds the metadata blob of a network: the architecture records, then any tier one info
		inline std::vector<uint8_t> build_metadata(uint32_t input_size, const std::vector<layer_info> &layers, const model_info &info, const execution_plan *plan = nullptr)
		{
			std::vector<uint8_t> meta;

			uint8_t payload[8];
			put_u32(payload, input_size);
			metadata_add(meta, tag_input_size, payload, 4);

			std::vector<uint8_t> table(4 + layers.size() * 12, 0);
			put_u32(table.data(), static_cast<uint32_t>(layers.size()));
			for (size_t i = 0; i < layers.size(); i++)
			{
				put_u32(table.data() + 4 + i * 12, layers[i].input_size);
				put_u32(table.data() + 8 + i * 12, layers[i].output_size);
				put_u32(table.data() + 12 + i * 12, layers[i].activation);
			}
			metadata_add(meta, tag_layer_table, table.data(), static_cast<uint32_t>(table.size()));

			if (!info.name.empty())
			{
				metadata_add_string(meta, tag_name, info.name);
			}
			if (!info.description.empty())
			{
				metadata_add_string(meta, tag_description, info.description);
			}
			if (!info.license.empty())
			{
				metadata_add_string(meta, tag_license, info.license);
			}
			if (!info.producer.empty())
			{
				metadata_add_string(meta, tag_producer, info.producer);
			}
			if (info.created != 0)
			{
				put_u64(payload, info.created);
				metadata_add(meta, tag_created, payload, 8);
			}
			if (info.has_training)
			{
				uint8_t training[20] = {0};
				put_u32(training + 0, info.training.seed);
				put_u32(training + 4, info.training.epochs);
				put_f32(training + 8, info.training.learning_rate);
				put_f32(training + 12, info.training.final_loss);
				put_u32(training + 16, info.training.samples);
				metadata_add(meta, tag_training, training, 20);
			}
			if (!info.labels.empty())
			{
				std::vector<uint8_t> labels(4, 0);
				put_u32(labels.data(), static_cast<uint32_t>(info.labels.size()));
				for (const std::string &label : info.labels)
				{
					const size_t start = labels.size();
					labels.resize(start + 4, 0);
					put_u32(labels.data() + start, static_cast<uint32_t>(label.size()));
					labels.insert(labels.end(), label.begin(), label.end());
				}
				metadata_add(meta, tag_labels, labels.data(), static_cast<uint32_t>(labels.size()));
			}
			if (info.has_calibration && std::isfinite(info.temperature) && info.temperature > 0.0f)
			{
				bool finite = true;
				for (const float value : info.bias)
				{
					if (!std::isfinite(value))
					{
						finite = false;
					}
				}
				if (finite)
				{
					std::vector<uint8_t> calibration(8 + info.bias.size() * 4, 0);
					put_f32(calibration.data(), info.temperature);
					put_u32(calibration.data() + 4, static_cast<uint32_t>(info.bias.size()));
					for (size_t i = 0; i < info.bias.size(); i++)
					{
						put_f32(calibration.data() + 8 + i * 4, info.bias[i]);
					}
					metadata_add(meta, tag_calibration, calibration.data(), static_cast<uint32_t>(calibration.size()));
				}
			}
			if (!info.preprocessing.empty())
			{
				metadata_add_string(meta, tag_preprocessing, info.preprocessing);
			}
			if (info.has_dataset)
			{
				uint8_t dataset[12] = {0};
				put_u32(dataset + 0, info.dataset_crc32);
				put_u64(dataset + 4, info.dataset_bytes);
				metadata_add(meta, tag_dataset, dataset, 12);
			}
			if (plan != nullptr)
			{
				std::vector<uint8_t> payload;
				std::string error;
				if (encode_execution_plan(*plan, payload, error))
				{
					metadata_add(meta, tag_execution_plan, payload.data(), static_cast<uint32_t>(payload.size()));
				}
			}

			return meta;
		}

		// Reads the two architecture records every network file must carry
		inline bool read_architecture(const uint8_t *meta, size_t size, uint32_t &input_size, std::vector<layer_info> &layers)
		{
			std::vector<metadata_record> records;
			if (!metadata_parse(meta, size, records))
			{
				return false;
			}

			metadata_record record;
			if (!metadata_find(records, tag_input_size, record) || record.length != 4)
			{
				return false;
			}
			input_size = get_u32(record.payload);

			if (!metadata_find(records, tag_layer_table, record) || record.length < 4)
			{
				return false;
			}
			const uint32_t count = get_u32(record.payload);
			if (count > (record.length - 4) / 12)
			{
				return false;
			}
			layers.resize(count);
			for (uint32_t i = 0; i < count; i++)
			{
				layers[i].input_size = get_u32(record.payload + 4 + i * 12);
				layers[i].output_size = get_u32(record.payload + 8 + i * 12);
				layers[i].activation = get_u32(record.payload + 12 + i * 12);
			}

			return true;
		}

		// Corrects a whole image byte for byte. Works even when the header or map checksums fail, as
		// long as the magic and the error correction fields can still be read.
		inline bool repair_bytes(std::vector<uint8_t> &bytes, uint32_t &corrected)
		{
			corrected = 0;
			if (bytes.size() < header_bytes || get_u32(bytes.data()) != format_magic)
			{
				return false;
			}
			const uint8_t ecc_scheme = bytes[13];
			const uint8_t ecc_strength = bytes[14];
			const uint64_t ecc_offset = get_u64(bytes.data() + 56);
			if (ecc_scheme != ecc_reed_solomon || ecc_offset == 0 || ecc_offset >= bytes.size())
			{
				return false;
			}
			if (ecc_strength < 2 || ecc_strength > 254 || (ecc_strength & 1) != 0)
			{
				return false;
			}
			const uint64_t k = 255 - ecc_strength;
			const uint64_t codewords = (ecc_offset + k - 1) / k;
			if (codewords * ecc_strength != bytes.size() - ecc_offset)
			{
				return false;
			}

			const int result = ecc_correct(bytes.data(), ecc_offset, bytes.data() + ecc_offset, ecc_strength);
			if (result < 0)
			{
				return false;
			}
			corrected = static_cast<uint32_t>(result);
			return true;
		}

		// ---------- reading ----------

		// A validated view of a v3 image. `parse` works on a caller owned buffer (zero copy, nothing
		// allocated); `load` reads a file into `storage` and then parses it.
		struct image
		{
			std::vector<uint8_t> storage;
			const uint8_t *data = nullptr;
			size_t size = 0;
			header head;

			bool parse(const uint8_t *buffer, size_t buffer_size)
			{
				data = nullptr;
				size = 0;
				if (buffer == nullptr || !head.parse(buffer, buffer_size))
				{
					return false;
				}

				const uint64_t data_end = head.ecc_scheme == ecc_reed_solomon ? head.ecc_offset : head.file_size;
				const uint64_t map_end = head.map_offset + static_cast<uint64_t>(head.map_count) * tensor_entry_bytes;
				const uint64_t directory_end = head.meta_size > 0 ? head.meta_offset + head.meta_size : map_end;

				for (uint32_t i = 0; i < head.map_count; i++)
				{
					tensor_entry entry;
					if (!entry.parse(buffer + head.map_offset + static_cast<uint64_t>(i) * tensor_entry_bytes))
					{
						return false;
					}
					const uint64_t packed = dtype_packed_bytes(static_cast<dtype>(entry.type), entry.elements);
					if (entry.size < packed || entry.offset < directory_end || entry.offset > data_end || entry.size > data_end - entry.offset)
					{
						return false;
					}
				}

				data = buffer;
				size = buffer_size;
				return true;
			}

#ifndef NEUTRON_NO_IO
			bool load(const char *location)
			{
				std::ifstream file(location, std::ios::binary | std::ios::ate);
				if (!file.is_open())
				{
					return false;
				}
				const std::streamoff length = file.tellg();
				if (length <= 0)
				{
					return false;
				}
				storage.resize(static_cast<size_t>(length));
				file.seekg(0, std::ios::beg);
				file.read(reinterpret_cast<char *>(storage.data()), static_cast<std::streamsize>(storage.size()));
				if (!file)
				{
					return false;
				}
				return parse(storage.data(), storage.size());
			}
#endif

			const uint8_t *metadata() const
			{
				return head.meta_size > 0 ? data + head.meta_offset : nullptr;
			}

			bool entry_at(uint32_t index, tensor_entry &out) const
			{
				if (data == nullptr || index >= head.map_count)
				{
					return false;
				}
				return out.parse(data + head.map_offset + static_cast<uint64_t>(index) * tensor_entry_bytes);
			}

			bool find(uint16_t layer, uint8_t role, tensor_entry &out) const
			{
				for (uint32_t i = 0; i < head.map_count; i++)
				{
					tensor_entry entry;
					if (entry_at(i, entry) && entry.layer == layer && entry.role == role)
					{
						out = entry;
						return true;
					}
				}
				return false;
			}

			bool verify_directory() const
			{
				if (data == nullptr)
				{
					return false;
				}
				if (head.checksum_algo != checksum_crc32)
				{
					return true;
				}
				const uint64_t map_end = head.map_offset + static_cast<uint64_t>(head.map_count) * tensor_entry_bytes;
				const uint64_t directory_end = head.meta_size > 0 ? head.meta_offset + head.meta_size : map_end;
				return crc32(data + head.map_offset, static_cast<size_t>(directory_end - head.map_offset)) == head.map_crc32;
			}

			bool verify_tensor(const tensor_entry &entry) const
			{
				if (data == nullptr)
				{
					return false;
				}
				if (head.checksum_algo != checksum_crc32)
				{
					return true;
				}
				return crc32(data + entry.offset, static_cast<size_t>(entry.size)) == entry.crc32;
			}

			// Checks the ECC parity section, if any, against the protected region.
			bool verify_ecc() const
			{
				if (data == nullptr)
				{
					return false;
				}
				if (head.ecc_scheme == ecc_none)
				{
					return true;
				}
				if (head.ecc_scheme != ecc_reed_solomon)
				{
					return false;
				}
				return ecc_check(data, head.ecc_offset, data + head.ecc_offset, head.ecc_strength);
			}

			bool verify() const
			{
				if (!verify_directory())
				{
					return false;
				}
				for (uint32_t i = 0; i < head.map_count; i++)
				{
					tensor_entry entry;
					if (!entry_at(i, entry) || !verify_tensor(entry))
					{
						return false;
					}
				}
				return verify_ecc();
			}

			// Verifies the tensor's checksum, then dequantises it into floats
			bool tensor_to_floats(const tensor_entry &entry, std::vector<float> &out) const
			{
				if (!verify_tensor(entry))
				{
					return false;
				}
				decode_floats(static_cast<dtype>(entry.type), data + entry.offset, entry.elements, entry.scale, entry.zero_point, out);
				return true;
			}

			// Corrects a copy of the image against its parity section. `corrected` counts the repaired bytes.
			bool repair(std::vector<uint8_t> &out, uint32_t &corrected) const
			{
				corrected = 0;
				if (data == nullptr)
				{
					return false;
				}
				out.assign(data, data + size);
				return repair_bytes(out, corrected);
			}
		};

		// Reads the optional execution plan from an image's metadata. Returns false when the tag is
		// absent or malformed; callers fall back to the float path in that case.
		inline bool read_execution_plan(const image &view, execution_plan &out)
		{
			if (view.data == nullptr || view.head.meta_size == 0)
			{
				return false;
			}
			std::vector<metadata_record> records;
			if (!metadata_parse(view.metadata(), view.head.meta_size, records))
			{
				return false;
			}
			metadata_record record;
			if (!metadata_find(records, tag_execution_plan, record))
			{
				return false;
			}
			return decode_execution_plan(record.payload, record.length, out);
		}

		// Rebuilds an image from already encoded tensor blocks: only metadata and layout change,
		// every stored tensor payload is copied byte for byte.
		inline bool build_raw_image(const image &source, const std::vector<uint8_t> &metadata, const save_options &options, std::vector<uint8_t> &out_image)
		{
			if (source.data == nullptr)
			{
				return false;
			}
			const uint64_t alignment = options.alignment == 0 ? 1 : options.alignment;
			if ((alignment & (alignment - 1)) != 0)
			{
				NEUTRON_CERR << "build_raw_image: alignment must be a power of two\n";
				return false;
			}
			if (options.ecc_strength != 0 && (options.ecc_strength < 2 || options.ecc_strength > 254 || (options.ecc_strength & 1) != 0))
			{
				NEUTRON_CERR << "build_raw_image: ecc strength must be an even number between 2 and 254\n";
				return false;
			}

			std::vector<tensor_entry> original(source.head.map_count);
			std::vector<tensor_entry> entries(source.head.map_count);
			for (uint32_t i = 0; i < source.head.map_count; i++)
			{
				if (!source.entry_at(i, original[i]))
				{
					return false;
				}
				entries[i] = original[i];
				entries[i].size = align_up(dtype_packed_bytes(static_cast<dtype>(entries[i].type), entries[i].elements), alignment);
			}

			const uint64_t map_offset = header_bytes;
			const uint64_t map_size = static_cast<uint64_t>(tensor_entry_bytes) * entries.size();
			const uint64_t meta_offset = metadata.empty() ? 0 : map_offset + map_size;
			const uint64_t meta_size = metadata.size();
			uint64_t cursor = align_up(map_offset + map_size + meta_size, alignment);
			for (size_t i = 0; i < entries.size(); i++)
			{
				entries[i].offset = align_up(cursor, alignment);
				cursor = entries[i].offset + entries[i].size;
			}

			const uint64_t data_end = cursor;
			const uint64_t ecc_offset = options.ecc_strength > 0 ? data_end : 0;
			uint64_t parity_size = 0;
			if (options.ecc_strength > 0)
			{
				const uint64_t k = 255 - options.ecc_strength;
				parity_size = ((data_end + k - 1) / k) * options.ecc_strength;
			}
			const uint64_t file_size = data_end + parity_size;
			if (file_size > static_cast<uint64_t>(SIZE_MAX) || entries.size() > UINT32_MAX)
			{
				NEUTRON_CERR << "build_raw_image: model is too large for this platform\n";
				return false;
			}
			out_image.assign(static_cast<size_t>(file_size), 0);

			for (size_t i = 0; i < entries.size(); i++)
			{
				const uint64_t packed = dtype_packed_bytes(static_cast<dtype>(original[i].type), original[i].elements);
				if (packed > entries[i].size)
				{
					return false;
				}
				std::memcpy(out_image.data() + entries[i].offset, source.data + original[i].offset, static_cast<size_t>(packed));
				entries[i].scale = original[i].scale;
				entries[i].zero_point = original[i].zero_point;
				entries[i].crc32 = options.checksums ? crc32(out_image.data() + entries[i].offset, static_cast<size_t>(entries[i].size)) : 0;
			}

			for (size_t i = 0; i < entries.size(); i++)
			{
				entries[i].serialize(out_image.data() + map_offset + i * tensor_entry_bytes);
			}
			if (!metadata.empty())
			{
				std::memcpy(out_image.data() + meta_offset, metadata.data(), metadata.size());
			}

			header head;
			head.checksum_algo = options.checksums ? checksum_crc32 : checksum_none;
			head.ecc_scheme = options.ecc_strength > 0 ? ecc_reed_solomon : ecc_none;
			head.ecc_strength = options.ecc_strength;
			head.file_size = file_size;
			head.map_offset = map_offset;
			head.map_count = static_cast<uint32_t>(entries.size());
			head.meta_offset = meta_offset;
			head.meta_size = static_cast<uint32_t>(meta_size);
			head.ecc_offset = ecc_offset;
			if (options.checksums)
			{
				const uint64_t directory_end = meta_size > 0 ? meta_offset + meta_size : map_offset + map_size;
				head.map_crc32 = crc32(out_image.data() + map_offset, static_cast<size_t>(directory_end - map_offset));
			}
			uint8_t header_data[header_bytes];
			head.header_crc32 = 0;
			head.serialize(header_data);
			if (options.checksums)
			{
				head.header_crc32 = header_checksum(header_data, header_bytes);
				head.serialize(header_data);
			}
			std::memcpy(out_image.data(), header_data, header_bytes);
			if (options.ecc_strength > 0)
			{
				std::vector<uint8_t> parity;
				if (!ecc_parity(out_image.data(), ecc_offset, options.ecc_strength, parity) || parity.size() != static_cast<size_t>(parity_size))
				{
					NEUTRON_CERR << "build_raw_image: failed to compute the error correction parity\n";
					return false;
				}
				std::memcpy(out_image.data() + ecc_offset, parity.data(), parity.size());
			}
			return true;
		}

		// Rebuilds an image with `plan` as tag 13 and every other metadata record preserved. The
		// stored tensor bytes are copied verbatim, so adding a plan never re-quantises weights.
		inline bool build_image_with_plan(const image &source, const execution_plan &plan, std::vector<uint8_t> &out_image, std::string &error)
		{
			error.clear();
			if (source.data == nullptr || !source.verify())
			{
				error = "the source image is not valid";
				return false;
			}
			std::vector<metadata_record> records;
			if (source.head.meta_size > 0 && !metadata_parse(source.metadata(), source.head.meta_size, records))
			{
				error = "the source metadata could not be parsed";
				return false;
			}
			std::vector<uint8_t> metadata;
			for (const metadata_record &record : records)
			{
				if (record.tag != tag_execution_plan)
				{
					metadata_add(metadata, record.tag, record.payload, record.length);
				}
			}
			std::vector<uint8_t> payload;
			if (!encode_execution_plan(plan, payload, error))
			{
				return false;
			}
			metadata_add(metadata, tag_execution_plan, payload.data(), static_cast<uint32_t>(payload.size()));

			save_options options;
			options.checksums = source.head.checksum_algo == checksum_crc32;
			options.ecc_strength = source.head.ecc_strength;
			options.alignment = static_cast<uint16_t>(default_alignment);
			if (!build_raw_image(source, metadata, options, out_image))
			{
				error = "the planned image could not be built";
				return false;
			}
			return true;
		}

#ifndef NEUTRON_NO_IO
		// Writes the planned image to a file.
		inline bool write_image_with_plan(const char *location, const image &source, const execution_plan &plan, std::string &error)
		{
			std::vector<uint8_t> bytes;
			if (!build_image_with_plan(source, plan, bytes, error))
			{
				return false;
			}
			std::ofstream file(location, std::ios::binary | std::ios::trunc);
			if (!file.is_open())
			{
				error = "could not open the output file";
				return false;
			}
			file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
			if (!file)
			{
				error = "could not write the output file";
				return false;
			}
			return true;
		}

		// Reads the tier one metadata of a v3 file. Returns false when the file is not a readable v3 image.
		inline bool read_model_info(const char *location, model_info &out)
		{
			out = model_info{};
			image view;
			if (!view.load(location))
			{
				return false;
			}
			std::vector<metadata_record> records;
			if (!metadata_parse(view.metadata(), view.head.meta_size, records))
			{
				return false;
			}

			metadata_record record;
			if (metadata_find(records, tag_name, record))
			{
				out.name.assign(reinterpret_cast<const char *>(record.payload), record.length);
			}
			if (metadata_find(records, tag_description, record))
			{
				out.description.assign(reinterpret_cast<const char *>(record.payload), record.length);
			}
			if (metadata_find(records, tag_license, record))
			{
				out.license.assign(reinterpret_cast<const char *>(record.payload), record.length);
			}
			if (metadata_find(records, tag_producer, record))
			{
				out.producer.assign(reinterpret_cast<const char *>(record.payload), record.length);
			}
			if (metadata_find(records, tag_created, record) && record.length == 8)
			{
				out.created = get_u64(record.payload);
			}
			if (metadata_find(records, tag_training, record) && record.length == 20)
			{
				out.has_training = true;
				out.training.seed = get_u32(record.payload + 0);
				out.training.epochs = get_u32(record.payload + 4);
				out.training.learning_rate = get_f32(record.payload + 8);
				out.training.final_loss = get_f32(record.payload + 12);
				out.training.samples = get_u32(record.payload + 16);
			}
			if (metadata_find(records, tag_labels, record) && record.length >= 4)
			{
				const uint32_t count = get_u32(record.payload);
				size_t offset = 4;
				std::vector<std::string> labels;
				bool good = true;
				for (uint32_t i = 0; i < count; i++)
				{
					if (record.length - offset < 4)
					{
						good = false;
						break;
					}
					const uint32_t length = get_u32(record.payload + offset);
					offset += 4;
					if (length > record.length - offset)
					{
						good = false;
						break;
					}
					labels.push_back(std::string(reinterpret_cast<const char *>(record.payload + offset), length));
					offset += length;
				}
				if (good && offset == record.length)
				{
					out.labels = labels;
				}
			}
			if (metadata_find(records, tag_calibration, record) && record.length >= 8 && (record.length - 8) % 4 == 0)
			{
				const float temperature = get_f32(record.payload);
				const uint32_t count = get_u32(record.payload + 4);
				const bool shape_ok = count == (record.length - 8) / 4;
				const bool finite = std::isfinite(temperature) && temperature > 0.0f;
				std::vector<float> bias;
				bool bias_finite = true;
				if (shape_ok)
				{
					bias.resize(count);
					for (uint32_t i = 0; i < count; i++)
					{
						bias[i] = get_f32(record.payload + 8 + i * 4);
						if (!std::isfinite(bias[i]))
						{
							bias_finite = false;
						}
					}
				}
				if (shape_ok && finite && bias_finite)
				{
					out.has_calibration = true;
					out.temperature = temperature;
					out.bias = bias;
				}
			}
			if (metadata_find(records, tag_preprocessing, record))
			{
				out.preprocessing.assign(reinterpret_cast<const char *>(record.payload), record.length);
			}
			if (metadata_find(records, tag_dataset, record) && record.length == 12)
			{
				out.has_dataset = true;
				out.dataset_crc32 = get_u32(record.payload + 0);
				out.dataset_bytes = get_u64(record.payload + 4);
			}

			return true;
		}
#endif
	}

	class network;

	// Builds the fixed-point execution plan for an image from the stored tensor parameters and a
	// few float calibration samples. Defined after network so it can run the reference forward pass.
	inline bool make_execution_plan(const binary::image &view, const network &net, const std::vector<std::vector<float>> &samples,
									binary::execution_plan &plan, std::string &error);

	class network
	{
		public:
			struct layer
			{
				std::vector<float> weights;
				std::vector<float> biases;
				uint32_t input_size;
				uint32_t output_size;
				helper::activation_type activation = helper::activation_type::relu;
			};
			struct output
			{
				std::vector<float> outputs;
				std::vector<float> activations;
				std::vector<float> pre_activations;
				std::vector<float> inputs; // Kept so backpropagation can gradient the first layer
			};
			struct backprop_gradients
			{
				std::vector<std::vector<float>> weights;
				std::vector<std::vector<float>> biases;
			};

			std::vector<layer> layers;

			network() = default;
#ifndef NEUTRON_NO_IO
			// Creates an initialized, untrained neural network with the amount of layers being the amount of items in an array, and each item's value being the amount of neurons in that layer and the first layer being excluded as the input size. Initialized from a random seed.
			network(std::vector<uint32_t> layer_sizes) : network(layer_sizes, std::random_device{}()) {}
#endif
			// Same as above, but initialized from a known seed so the starting weights are reproducible.
			network(std::vector<uint32_t> layer_sizes, unsigned int seed)
			{
				size_t length = layer_sizes.size();
				if (length < 2)
				{
					NEUTRON_CERR << "create_network: provided network is too small\n";
					if (length == 0)
					{
						return; // Nothing to name an input size after
					}
				}

				std::mt19937 gen(seed);

				std::vector<layer> new_layers;

				for (size_t i = 1; i < length; i++)
				{
					if (layer_sizes[i] == 0)
					{
						NEUTRON_CERR << "create_network: layer " << (i - 1) << " has zero neurons\n";
					}
					size_t i_minus_one = i - 1;
					neutron::network::layer hidden_layer;
					hidden_layer.input_size = layer_sizes[i_minus_one];
					hidden_layer.output_size = layer_sizes[i];
					size_t weights = (size_t)layer_sizes[i_minus_one] * (size_t)layer_sizes[i];
					hidden_layer.weights.resize(weights);

					for (size_t v = 0; v < weights; v++)
					{
						hidden_layer.weights[v] = helper::initialize_weight(layer_sizes[i_minus_one], gen);
					}
					hidden_layer.biases.resize(layer_sizes[i], 0.01f);
					new_layers.push_back(hidden_layer);
				}

				layers = new_layers;
			}
			// Saves the network into a v3 .neu image in memory: the same bytes save_network() writes
			// to a file. Handy on a microcontroller, where the image goes into flash or out of a port.
			bool save_bytes(std::vector<uint8_t> &out, const neutron::binary::save_options &options = neutron::binary::save_options{}) const
			{
				std::vector<neutron::binary::tensor_view> tensors;
				std::vector<uint8_t> metadata;
				if (!gather_save(tensors, metadata, options))
				{
					return false;
				}
				if (!neutron::binary::build_image(out, tensors, metadata, options))
				{
					NEUTRON_CERR << "save_bytes: failed to build the image\n";
					return false;
				}
				return true;
			}
			// Saves the network and an automatically calibrated execution plan (tag 13) when the
			// stored weights are integer. Tensor bytes are encoded once and then copied verbatim
			// while the plan metadata is added, so adding the plan never re-quantises the model.
			bool save_bytes_with_plan(std::vector<uint8_t> &out, const neutron::binary::save_options &options,
									  const std::vector<std::vector<float>> &samples, std::string *error_out = nullptr) const
			{
				std::vector<uint8_t> base;
				if (!save_bytes(base, options))
				{
					if (error_out != nullptr) *error_out = "the base image could not be built";
					return false;
				}
				neutron::binary::image view;
				if (!view.parse(base.data(), base.size()))
				{
					if (error_out != nullptr) *error_out = "the base image could not be parsed";
					return false;
				}
				network decoded = from_image(view);
				if (decoded.layers.empty())
				{
					if (error_out != nullptr) *error_out = "the base image could not be decoded";
					return false;
				}
				neutron::binary::execution_plan plan;
				std::string error;
				if (!make_execution_plan(view, decoded, samples, plan, error))
				{
					if (error_out != nullptr) *error_out = error;
					return false;
				}
				if (!neutron::binary::build_image_with_plan(view, plan, out, error))
				{
					if (error_out != nullptr) *error_out = error;
					return false;
				}
				return true;
			}
#ifndef NEUTRON_NO_IO
			// Saves the network to a v3 .neu file. Will overwrite without confirmation.
			void save_network(const char *location)
			{
				neutron::binary::save_options options;
				save_network(location, options);
			}
			// Saves the network with the given encoding options and tier one metadata
			void save_network(const char *location, const neutron::binary::save_options &options)
			{
				std::vector<neutron::binary::tensor_view> tensors;
				std::vector<uint8_t> metadata;
				if (!gather_save(tensors, metadata, options))
				{
					return;
				}
				if (!neutron::binary::write_image(location, tensors, metadata, options))
				{
					NEUTRON_CERR << "save_network: failed to write \"" << location << "\"\n";
				}
			}
			// Saves the network with an automatically calibrated execution plan (tag 13). Returns
			// false and reports the reason through `error_out` when the plan cannot be built.
			bool save_network_with_plan(const char *location, const neutron::binary::save_options &options,
										const std::vector<std::vector<float>> &samples, std::string *error_out = nullptr) const
			{
				std::vector<uint8_t> bytes;
				std::string error;
				if (!save_bytes_with_plan(bytes, options, samples, &error))
				{
					if (error_out != nullptr) *error_out = error;
					NEUTRON_CERR << "save_network_with_plan: " << error << "\n";
					return false;
				}
				std::ofstream file(location, std::ios::binary | std::ios::trunc);
				if (!file.is_open())
				{
					if (error_out != nullptr) *error_out = "could not open the output file";
					return false;
				}
				file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
				if (!file)
				{
					if (error_out != nullptr) *error_out = "could not write the output file";
					return false;
				}
				return true;
			}
#endif

			// Reads a network from a v3 .neu image already in memory (for example one stored in
			// flash), the counterpart of save_bytes().
			static network from_bytes(const uint8_t *bytes, size_t length)
			{
				neutron::binary::image view;
				if (!view.parse(bytes, length))
				{
					NEUTRON_CERR << "from_bytes: the data is not a readable v3 neutron image\n";
					return neutron::network{};
				}
				return from_image(view);
			}
#ifndef NEUTRON_NO_IO
			// Reads a v3 .neu file at a given location and returns it in the `neutron::network` struct.
			static network read_network(const char *location)
			{
				neutron::binary::image view;
				if (!view.load(location))
				{
					NEUTRON_CERR << "read_network: \"" << location << "\" is not a valid v3 neutron file\n";
					return neutron::network{};
				}
				return from_image(view);
			}
#endif

			/*
				Scratch space for a training loop. Pass one to train_step and after the first step the
				loop does no heap allocation at all, which is what matters on a microcontroller.
			*/
			struct train_workspace
			{
				output forward;
				backprop_gradients gradients;
				std::vector<float> delta;
				std::vector<float> next;
			};

			// Passes inputs through a neural network and returns the outputs.
			output forward_pass(const std::vector<float> &inputs) const
			{
				neutron::network::output result;
				if (!forward_pass_into(inputs, result))
				{
					return neutron::network::output{};
				}
				return result;
			}
			// Same, but fills `result` and reuses whatever buffers it already has, so an inference loop
			// can run without allocating. Returns false when the inputs do not fit the network.
			bool forward_pass(const std::vector<float> &inputs, output &result) const
			{
				return forward_pass_into(inputs, result);
			}
			// Mean loss of a forward pass against a target, using the loss that matches the output
			// layer: mean cross-entropy for a softmax output, mean squared error otherwise. Returns
			// -1.0f when the output or target does not fit the network.
			float sample_loss(const output &result, const std::vector<float> &target) const
			{
				if (layers.empty() || target.size() != layers.back().output_size || result.outputs.size() != target.size())
				{
					return -1.0f;
				}
				if (layers.back().activation == helper::activation_type::softmax)
				{
					if (result.pre_activations.size() < target.size())
					{
						return -1.0f;
					}
					// Cross-entropy comes straight from the logits, the last layer's pre-activations
					return helper::cross_entropy(result.pre_activations.data() + result.pre_activations.size() - target.size(), target.data(), target.size());
				}
				float loss = 0.0f;
				for (size_t i = 0; i < target.size(); i++)
				{
					loss += helper::loss_function(result.outputs[i], target[i]);
				}
				return loss / static_cast<float>(target.size());
			}
			// Compares forward pass output to the target output and calculates how to nudge the neural network closer to the correct output.
			backprop_gradients backpropagation(const neutron::network::output &output, const std::vector<float> &target_output)
			{
				neutron::network::backprop_gradients result;
				std::vector<float> delta;
				std::vector<float> next;
				if (!backpropagation_into<false>(output, target_output, result, delta, next))
				{
					return neutron::network::backprop_gradients{};
				}
				return result;
			}
			// Applies a set of gradients to the network's weights and biases: value -= learning_rate * gradient
			void apply_gradients(const backprop_gradients &gradients, float learning_rate)
			{
				if (gradients.weights.size() != layers.size() || gradients.biases.size() != layers.size())
				{
					NEUTRON_CERR << "apply_gradients: the gradients do not have one entry per layer\n";
					return;
				}

				// Checked up front so a mismatched gradient cannot be half applied
				for (size_t i = 0; i < layers.size(); i++)
				{
					if (gradients.weights[i].size() != layers[i].weights.size() || gradients.biases[i].size() != layers[i].biases.size())
					{
						NEUTRON_CERR << "apply_gradients: layer " << i << "'s gradients do not match its dimensions\n";
						return;
					}
				}

				for (size_t i = 0; i < layers.size(); i++)
				{
					float *weights = layers[i].weights.data();
					const float *weight_gradients = gradients.weights[i].data();
					const size_t weight_count = layers[i].weights.size();
					for (size_t j = 0; j < weight_count; j++)
					{
						weights[j] -= learning_rate * weight_gradients[j];
					}

					float *biases = layers[i].biases.data();
					const float *bias_gradients = gradients.biases[i].data();
					const size_t bias_count = layers[i].biases.size();
					for (size_t j = 0; j < bias_count; j++)
					{
						biases[j] -= learning_rate * bias_gradients[j];
					}
				}
			}
			// Runs one forward pass, backpropagates the error and applies the gradients to the network.
			// Returns the mean loss over the output neurons of the prediction that was just made, or -1.0f
			// when the step was refused.
			float train_step(const std::vector<float> &inputs, const std::vector<float> &target, float learning_rate)
			{
				train_workspace workspace;
				return train_step(inputs, target, learning_rate, workspace);
			}
			// Same, but reusing a workspace so repeated steps do not allocate
			float train_step(const std::vector<float> &inputs, const std::vector<float> &target, float learning_rate, train_workspace &workspace)
			{
				if (!forward_pass_into(inputs, workspace.forward))
				{
					NEUTRON_CERR << "train_step: the forward pass failed\n";
					return -1.0f;
				}

				if (!backpropagation_into<false>(workspace.forward, target, workspace.gradients, workspace.delta, workspace.next))
				{
					NEUTRON_CERR << "train_step: the backpropagation failed\n";
					return -1.0f;
				}

				const float loss = sample_loss(workspace.forward, target);
				if (loss < 0.0f)
				{
					NEUTRON_CERR << "train_step: the loss could not be computed\n";
					return -1.0f;
				}

				apply_gradients(workspace.gradients, learning_rate);
				return loss;
			}

			// Runs the forward pass and the backward pass for one sample and leaves the loss and the
			// gradients in the workspace: nothing about the network changes, so separate threads can
			// each use their own workspace on the same network. With `accumulate` the gradients are
			// added to what the workspace already holds (zero it first), which is what mini-batches
			// and the parallel trainer do. Returns the mean loss over the outputs, or -1.0f when the
			// sample was refused.
			float backpropagate(const std::vector<float> &inputs, const std::vector<float> &target, train_workspace &workspace, bool accumulate = false) const
			{
				if (!forward_pass_into(inputs, workspace.forward))
				{
					NEUTRON_CERR << "backpropagate: the forward pass failed\n";
					return -1.0f;
				}

				const bool gradients_ok = accumulate
					? backpropagation_into<true>(workspace.forward, target, workspace.gradients, workspace.delta, workspace.next)
					: backpropagation_into<false>(workspace.forward, target, workspace.gradients, workspace.delta, workspace.next);
				if (!gradients_ok)
				{
					NEUTRON_CERR << "backpropagate: the backpropagation failed\n";
					return -1.0f;
				}

				return sample_loss(workspace.forward, target);
			}

			// Prints out the contents of a neural network. Does nothing under NEUTRON_NO_IO.
			void output_network()
			{
#ifndef NEUTRON_NO_IO
				NEUTRON_COUT << "layers: " << layers.size() << "\n\n";
				for (size_t i = 0; i < layers.size(); i++)
				{
					int digits = (i == 0) ? 1 : (int)std::log10((double)i) + 1;
					NEUTRON_COUT << i;
					for (int i = 0; i < 4 - digits; ++i)
						NEUTRON_COUT << ' ';

					NEUTRON_COUT << "weights:    ";
					for (size_t v = 0; v < layers[i].weights.size(); v++)
					{
						NEUTRON_COUT << layers[i].weights[v] << "  ";
					}
					NEUTRON_COUT << "\n    biases:     ";
					for (size_t v = 0; v < layers[i].biases.size(); v++)
					{
						NEUTRON_COUT << layers[i].biases[v] << "  ";
					}
					NEUTRON_COUT << "\n\n";
				}
#endif
			}
		private:
			// Collects views of the layers and the architecture metadata for save_bytes() and save_network()
			bool gather_save(std::vector<neutron::binary::tensor_view> &tensors, std::vector<uint8_t> &metadata, const neutron::binary::save_options &options) const
			{
				if (layers.empty())
				{
					NEUTRON_CERR << "save_network: provided network is too small\n";
					return false;
				}
				if (layers.size() > UINT16_MAX)
				{
					NEUTRON_CERR << "save_network: too many layers for the file format\n";
					return false;
				}

				std::vector<neutron::binary::layer_info> description;
				tensors.clear();
				tensors.reserve(layers.size() * 2);
				description.reserve(layers.size());

				for (size_t i = 0; i < layers.size(); i++)
				{
					if (layers[i].weights.size() != static_cast<size_t>(layers[i].input_size) * layers[i].output_size || layers[i].biases.size() != layers[i].output_size)
					{
						NEUTRON_CERR << "save_network: layer " << i << "'s weights or biases do not match its dimensions\n";
						return false;
					}

					// Views of the layer's own vectors, so saving does not copy every weight first
					neutron::binary::tensor_view weights;
					weights.layer = static_cast<uint16_t>(i);
					weights.role = static_cast<uint8_t>(neutron::binary::role::weights);
					weights.type = options.weights_dtype;
					weights.values = layers[i].weights.data();
					weights.elements = layers[i].weights.size();
					tensors.push_back(weights);

					neutron::binary::tensor_view biases;
					biases.layer = static_cast<uint16_t>(i);
					biases.role = static_cast<uint8_t>(neutron::binary::role::biases);
					biases.type = options.biases_dtype;
					biases.values = layers[i].biases.data();
					biases.elements = layers[i].biases.size();
					tensors.push_back(biases);

					neutron::binary::layer_info info;
					info.input_size = layers[i].input_size;
					info.output_size = layers[i].output_size;
					info.activation = static_cast<uint32_t>(layers[i].activation);
					description.push_back(info);
				}

				metadata = neutron::binary::build_metadata(layers[0].input_size, description, options.info);
				return true;
			}
			// Builds a network from an image already parsed from bytes, shared by from_bytes() and
			// read_network()
			static network from_image(const neutron::binary::image &view)
			{
				if (!view.verify_directory())
				{
					NEUTRON_CERR << "read_network: the map failed its checksum\n";
					return neutron::network{};
				}

				uint32_t input_size = 0;
				std::vector<neutron::binary::layer_info> description;
				if (!neutron::binary::read_architecture(view.metadata(), view.head.meta_size, input_size, description))
				{
					NEUTRON_CERR << "read_network: the image has no readable architecture metadata\n";
					return neutron::network{};
				}
				if (description.empty())
				{
					NEUTRON_CERR << "read_network: the image holds no layers\n";
					return neutron::network{};
				}
				if (description[0].input_size != input_size)
				{
					NEUTRON_CERR << "read_network: the image has an input size that does not match its first layer\n";
					return neutron::network{};
				}

				neutron::network new_network;
				new_network.layers.resize(description.size());

				for (size_t i = 0; i < description.size(); i++)
				{
					network::layer &layer = new_network.layers[i];
					layer.input_size = description[i].input_size;
					layer.output_size = description[i].output_size;
					if (description[i].activation > static_cast<uint32_t>(helper::activation_type::softmax))
					{
						NEUTRON_CERR << "read_network: layer " << i << " has an unknown activation code " << description[i].activation << ", using relu\n";
						layer.activation = helper::activation_type::relu;
					}
					else if (description[i].activation == static_cast<uint32_t>(helper::activation_type::softmax) && i + 1 != description.size())
					{
						NEUTRON_CERR << "read_network: layer " << i << " uses softmax, only the output layer may\n";
						return neutron::network{};
					}
					else
					{
						layer.activation = static_cast<helper::activation_type>(description[i].activation);
					}

					neutron::binary::tensor_entry weights;
					neutron::binary::tensor_entry biases;
					if (!view.find(static_cast<uint16_t>(i), static_cast<uint8_t>(neutron::binary::role::weights), weights) ||
						!view.find(static_cast<uint16_t>(i), static_cast<uint8_t>(neutron::binary::role::biases), biases))
					{
						NEUTRON_CERR << "read_network: layer " << i << " is missing a weights or biases tensor\n";
						return neutron::network{};
					}
					if (weights.elements != static_cast<uint64_t>(layer.input_size) * layer.output_size || biases.elements != layer.output_size)
					{
						NEUTRON_CERR << "read_network: layer " << i << "'s tensors do not match its dimensions\n";
						return neutron::network{};
					}
					if (!view.tensor_to_floats(weights, layer.weights) || !view.tensor_to_floats(biases, layer.biases))
					{
						NEUTRON_CERR << "read_network: layer " << i << " failed its checksum\n";
						return neutron::network{};
					}
				}

				return new_network;
			}
			// Fills `result` with the activations of a forward pass, reusing whatever buffers it already has
			bool forward_pass_into(const std::vector<float> &inputs, output &result) const
			{
				if (layers.empty())
				{
					NEUTRON_CERR << "forward_pass: network has no layers\n";
					return false;
				}
				if (inputs.size() != layers[0].input_size)
				{
					NEUTRON_CERR << "forward_pass: inputs do not match that of the provided neural network\n";
					return false;
				}
				for (size_t i = 0; i + 1 < layers.size(); i++)
				{
					if (layers[i].activation == helper::activation_type::softmax)
					{
						NEUTRON_CERR << "forward_pass: layer " << i << " uses softmax, only the output layer may\n";
						return false;
					}
				}

				result.inputs = inputs;
				result.activations.clear();
				result.pre_activations.clear();

				// One activation and one pre-activation per neuron of every layer
				size_t neurons = 0;
				for (const layer &current : layers)
				{
					neurons += current.output_size;
				}
				result.activations.reserve(neurons);
				result.pre_activations.reserve(neurons);

				size_t offset = 0;
				for (size_t i = 0; i < layers.size(); i++)
				{
					const layer &current = layers[i];

					// The previous layer's activations live in `result.activations`, the inputs in `result.inputs`
					const float *layer_inputs = (i == 0) ? result.inputs.data() : result.activations.data() + offset - layers[i - 1].output_size;
					const float *weights = current.weights.data();
					const float *biases = current.biases.data();

					// The sums first, then the activation in one pass over the layer: a switch here beats a
					// function pointer per neuron and lets the relu pass vectorise
					for (size_t j = 0; j < current.output_size; j++)
					{
						const float sum = biases[j] + helper::dot(layer_inputs, weights + j * current.input_size, current.input_size);
						result.pre_activations.push_back(sum);
						result.activations.push_back(sum);
					}

					float *activations = result.activations.data() + offset;
					switch (current.activation)
					{
					case helper::activation_type::relu:
						for (size_t j = 0; j < current.output_size; j++)
						{
							activations[j] = std::max(0.0f, activations[j]);
						}
						break;
					case helper::activation_type::linear:
						break; // the sums are already the activations
					case helper::activation_type::softmax:
						helper::softmax(activations, current.output_size, activations);
						break;
					default:
					{
						const helper::activation_fn activate = helper::activation_for(current.activation);
						for (size_t j = 0; j < current.output_size; j++)
						{
							activations[j] = activate(activations[j]);
						}
						break;
					}
					}

					offset += current.output_size;
				}

				// The last layer's activations are the network's outputs
				const size_t last_offset = offset - layers.back().output_size;
				result.outputs.assign(result.activations.begin() + static_cast<std::ptrdiff_t>(last_offset), result.activations.end());
				return true;
			}
			// Fills `result` with the gradients of a forward pass, reusing whatever buffers it already has
			template <bool accumulate>
			bool backpropagation_into(const neutron::network::output &output, const std::vector<float> &target_output, backprop_gradients &result, std::vector<float> &delta, std::vector<float> &next) const
			{
				// Basic checks
				if (output.activations.empty())
				{
					NEUTRON_CERR << "backpropagation: activations array is empty\n";
					return false;
				}
				if (output.pre_activations.empty())
				{
					NEUTRON_CERR << "backpropagation: pre-activations array is empty\n";
					return false;
				}
				if (layers.empty())
				{
					NEUTRON_CERR << "backpropagation: network has no layers\n";
					return false;
				}
				if (target_output.size() != layers.back().output_size)
				{
					NEUTRON_CERR << "backpropagation: target outputs do not match that of the provided neural network\n";
					return false;
				}
				if (output.outputs.size() != layers.back().output_size)
				{
					NEUTRON_CERR << "backpropagation: outputs do not match that of the provided neural network\n";
					return false;
				}
				if (output.inputs.size() != layers[0].input_size)
				{
					NEUTRON_CERR << "backpropagation: inputs do not match that of the provided neural network\n";
					return false;
				}
				// Count neurons to check if they match the amount of activations and pre-activations,
				// and make sure every layer is internally consistent before reading it
				size_t neurons = 0;
				for (size_t i = 0; i < layers.size(); i++)
				{
					if (layers[i].weights.size() != static_cast<size_t>(layers[i].input_size) * layers[i].output_size)
					{
						NEUTRON_CERR << "backpropagation: layer " << i << "'s weights do not match its dimensions\n";
						return false;
					}
					if (layers[i].biases.size() != layers[i].output_size)
					{
						NEUTRON_CERR << "backpropagation: layer " << i << "'s biases do not match its dimensions\n";
						return false;
					}
					if (i > 0 && layers[i].input_size != layers[i - 1].output_size)
					{
						NEUTRON_CERR << "backpropagation: layer " << i << "'s input size does not match the previous layer\n";
						return false;
					}
					if (layers[i].activation == helper::activation_type::softmax && i + 1 != layers.size())
					{
						NEUTRON_CERR << "backpropagation: layer " << i << " uses softmax, only the output layer may\n";
						return false;
					}
					neurons += layers[i].output_size;
				}
				if (output.activations.size() != neurons)
				{
					NEUTRON_CERR << "backpropagation: activations array does not match the provided network\n";
					return false;
				}
				if (output.pre_activations.size() != neurons)
				{
					NEUTRON_CERR << "backpropagation: pre-activations array does not match the provided network\n";
					return false;
				}
				result.weights.resize(layers.size());
				result.biases.resize(layers.size());
				size_t widest = 0;
				for (size_t i = 0; i < layers.size(); i++)
				{
					result.weights[i].resize(layers[i].weights.size());
					result.biases[i].resize(layers[i].output_size);
					if (layers[i].output_size > widest)
					{
						widest = layers[i].output_size;
					}
				}
				delta.resize(widest, 0.0f);
				next.resize(widest, 0.0f);

				/*
					The output layer's error: how far off the prediction was, gated by the derivative of
					the activation function. `offset` is where that layer starts in the flat arrays and
					walks backwards with the loop.
				*/
				const size_t last = layers.size() - 1;
				size_t offset = output.activations.size() - layers[last].output_size;
				{
					const float *pre_activations = output.pre_activations.data() + offset;
					switch (layers[last].activation)
					{
					case helper::activation_type::relu:
						for (size_t j = 0; j < layers[last].output_size; j++)
						{
							const float difference = output.outputs[j] - target_output[j];
							delta[j] = pre_activations[j] > 0.0f ? difference : 0.0f;
						}
						break;
					case helper::activation_type::linear:
						for (size_t j = 0; j < layers[last].output_size; j++)
						{
							delta[j] = output.outputs[j] - target_output[j];
						}
						break;
					case helper::activation_type::softmax:
						// Combined softmax and cross-entropy: the error is the probability minus the target
						for (size_t j = 0; j < layers[last].output_size; j++)
						{
							delta[j] = output.outputs[j] - target_output[j];
						}
						break;
					default:
					{
						const helper::activation_fn derivative = helper::activation_derivative_for(layers[last].activation);
						for (size_t j = 0; j < layers[last].output_size; j++)
						{
							delta[j] = (output.outputs[j] - target_output[j]) * derivative(pre_activations[j]);
						}
						break;
					}
					}
				}

				// Walk backwards through the layers, turning each layer's error into its gradients
				for (size_t i = layers.size(); i-- > 0;)
				{
					const layer &current = layers[i];
					const size_t in_size = current.input_size;
					const size_t out_size = current.output_size;
					const size_t previous_size = i == 0 ? 0 : layers[i - 1].output_size;
					const size_t previous_offset = offset - previous_size;

					// The activations that went into this layer. The first layer is fed the network's
					// inputs rather than another layer's activations.
					const float *previous_activations = (i == 0) ? output.inputs.data() : output.activations.data() + previous_offset;

					// A neuron's bias gradient is its error, and a weight's gradient is the error of the
					// neuron it feeds into multiplied by the activation it was given.
					float *bias_gradient = result.biases[i].data();
					float *weight_gradient = result.weights[i].data();
					for (size_t j = 0; j < out_size; j++)
					{
						const float error = delta[j];
						if constexpr (accumulate)
						{
							bias_gradient[j] += error;
						}
						else
						{
							bias_gradient[j] = error;
						}

						float *gradient_row = weight_gradient + j * in_size;
						if constexpr (accumulate)
						{
							for (size_t k = 0; k < in_size; k++)
							{
								gradient_row[k] += error * previous_activations[k];
							}
						}
						else
						{
							for (size_t k = 0; k < in_size; k++)
							{
								gradient_row[k] = error * previous_activations[k];
							}
						}
					}

					if (i == 0)
					{
						break;
					}

					// Send this layer's error back through its weights, then gate it by the derivative of
					// the previous layer's activation function. Adding whole weight rows keeps the memory
					// access linear instead of striding down columns.
					const float *weights = current.weights.data();
					std::fill(next.begin(), next.begin() + static_cast<std::ptrdiff_t>(previous_size), 0.0f);
					for (size_t j = 0; j < out_size; j++)
					{
						const float error = delta[j];
						const float *row = weights + j * in_size;
						for (size_t k = 0; k < previous_size; k++)
						{
							next[k] += row[k] * error;
						}
					}

					const float *previous_pre_activations = output.pre_activations.data() + previous_offset;
					switch (layers[i - 1].activation)
					{
					case helper::activation_type::relu:
						for (size_t k = 0; k < previous_size; k++)
						{
							next[k] = previous_pre_activations[k] > 0.0f ? next[k] : 0.0f;
						}
						break;
					case helper::activation_type::linear:
						break; // the derivative is one, so the error passes straight through
					default:
					{
						const helper::activation_fn previous_derivative = helper::activation_derivative_for(layers[i - 1].activation);
						for (size_t k = 0; k < previous_size; k++)
						{
							next[k] *= previous_derivative(previous_pre_activations[k]);
						}
						break;
					}
					}

					delta.swap(next);
					offset = previous_offset;
				}

				return true;
			}
	};

	// Builds the execution plan for the stored integer weights in `view`. Activation scales are
	// calibrated from the float reference network; weight scales and zero points come straight
	// from the tensor map, so the plan describes the bytes that are already in the file.
	inline bool make_execution_plan(const binary::image &view, const network &net, const std::vector<std::vector<float>> &samples,
									binary::execution_plan &plan, std::string &error)
	{
		error.clear();
		plan = binary::execution_plan{};
		if (view.data == nullptr || net.layers.empty() || samples.empty())
		{
			error = "the image, network or calibration samples are empty";
			return false;
		}
		uint32_t input_size = 0;
		std::vector<binary::layer_info> layers_info;
		if (!binary::read_architecture(view.metadata(), view.head.meta_size, input_size, layers_info) ||
			layers_info.size() != net.layers.size() || input_size != net.layers.front().input_size)
		{
			error = "the architecture metadata does not match the network";
			return false;
		}
		for (size_t i = 0; i < net.layers.size(); i++)
		{
			if (layers_info[i].input_size != net.layers[i].input_size || layers_info[i].output_size != net.layers[i].output_size)
			{
				error = "the architecture metadata does not match the network";
				return false;
			}
			if (net.layers[i].activation == helper::activation_type::softmax && i + 1 != net.layers.size())
			{
				error = "only the output layer may use softmax";
				return false;
			}
		}
		for (const std::vector<float> &sample : samples)
		{
			if (sample.size() != input_size)
			{
				error = "a calibration sample does not match the network's input size";
				return false;
			}
			for (const float value : sample)
			{
				if (!std::isfinite(value))
				{
					error = "a calibration sample has a value that is not finite";
					return false;
				}
			}
		}

		const bool softmax_output = net.layers.back().activation == helper::activation_type::softmax;
		float input_peak = 0.0f;
		for (const std::vector<float> &sample : samples)
		{
			for (const float value : sample)
			{
				const float magnitude = value < 0.0f ? -value : value;
				if (magnitude > input_peak)
				{
					input_peak = magnitude;
				}
			}
		}
		std::vector<std::vector<float>> activation_peaks(net.layers.size());
		for (size_t i = 0; i < net.layers.size(); i++)
		{
			activation_peaks[i].assign(net.layers[i].output_size, 0.0f);
		}
		for (const std::vector<float> &sample : samples)
		{
			const network::output result = net.forward_pass(sample);
			if (result.activations.empty())
			{
				error = "the network refused a calibration sample";
				return false;
			}
			size_t offset = 0;
			for (size_t i = 0; i < net.layers.size(); i++)
			{
				const bool logits = softmax_output && i + 1 == net.layers.size();
				const std::vector<float> &values = logits ? result.pre_activations : result.activations;
				for (size_t j = 0; j < net.layers[i].output_size; j++)
				{
					float value = values[offset + j];
					if (value < 0.0f) value = -value;
					if (value > activation_peaks[i][j]) activation_peaks[i][j] = value;
				}
				offset += net.layers[i].output_size;
			}
		}

		plan.input_size = input_size;
		plan.input_scale = input_peak > 0.0f ? input_peak / 127.0f : 1.0f / 127.0f;
		plan.layers.resize(net.layers.size());
		for (size_t i = 0; i < net.layers.size(); i++)
		{
			const network::layer &source = net.layers[i];
			binary::tensor_entry weights_entry;
			binary::tensor_entry biases_entry;
			if (!view.find(static_cast<uint16_t>(i), static_cast<uint8_t>(binary::role::weights), weights_entry) ||
				!view.find(static_cast<uint16_t>(i), static_cast<uint8_t>(binary::role::biases), biases_entry) ||
				!view.verify_tensor(weights_entry) || !view.verify_tensor(biases_entry))
			{
				error = "layer " + std::to_string(i) + " is missing readable weights or biases";
				return false;
			}
			const binary::dtype weight_type = static_cast<binary::dtype>(weights_entry.type);
			int bits = 0;
			if (!binary::execution_plan_weight_bits(weight_type, bits))
			{
				error = "layer " + std::to_string(i) + " weights must be int4, uint4, int8, uint8 or int16 for an execution plan";
				return false;
			}
			if (weights_entry.elements != static_cast<uint64_t>(source.input_size) * source.output_size ||
				biases_entry.elements != source.output_size)
			{
				error = "layer " + std::to_string(i) + " tensors do not match the layer dimensions";
				return false;
			}
			if (!std::isfinite(weights_entry.scale) || weights_entry.scale <= 0.0f)
			{
				error = "layer " + std::to_string(i) + " has an invalid weight scale";
				return false;
			}
			if (i == 0)
			{
				const float activation_step = bits == 16 ? 32767.0f : 127.0f;
				plan.input_scale = input_peak > 0.0f ? input_peak / activation_step : 1.0f / activation_step;
			}

			binary::execution_plan_layer &target = plan.layers[i];
			target.input_size = source.input_size;
			target.output_size = source.output_size;
			target.weight_type = weights_entry.type;
			target.activation = static_cast<uint8_t>(layers_info[i].activation);
			target.input_scale = i == 0 ? plan.input_scale : plan.layers[i - 1].output_scale;
			float output_peak = 0.0f;
			for (const float value : activation_peaks[i])
			{
				if (value > output_peak) output_peak = value;
			}
			const int activation_max = bits == 16 ? 32767 : 127;
			target.output_scale = output_peak > 0.0f ? output_peak / static_cast<float>(activation_max) : target.input_scale;
			target.weight_scale = weights_entry.scale;
			target.weight_zero_point = weights_entry.zero_point;
			target.weight_crc32 = binary::crc32(view.data + weights_entry.offset,
											   static_cast<size_t>(binary::dtype_packed_bytes(weight_type, weights_entry.elements)));
			target.bias_crc32 = binary::crc32(view.data + biases_entry.offset,
											  static_cast<size_t>(binary::dtype_packed_bytes(static_cast<binary::dtype>(biases_entry.type), biases_entry.elements)));

			int64_t max_centered = 0;
			const uint8_t *packed = view.data + weights_entry.offset;
			for (size_t j = 0; j < source.output_size; j++)
			{
				for (size_t k = 0; k < source.input_size; k++)
				{
					const size_t index = j * source.input_size + k;
					int32_t code = 0;
					switch (weight_type)
					{
					case binary::dtype::int8: code = static_cast<int8_t>(packed[index]); break;
					case binary::dtype::uint8: code = packed[index]; break;
					case binary::dtype::int16: code = static_cast<int16_t>(binary::get_u16(packed + index * 2)); break;
					case binary::dtype::int4:
					{
						const uint8_t byte = packed[index / 2];
						code = (index & 1) == 0 ? (static_cast<int8_t>(byte << 4) >> 4) : (static_cast<int8_t>(byte) >> 4);
						break;
					}
					case binary::dtype::uint4:
					{
						const uint8_t byte = packed[index / 2];
						code = (index & 1) == 0 ? (byte & 0x0F) : (byte >> 4);
						break;
					}
					default: break;
					}
					const int64_t centered = static_cast<int64_t>(code) - static_cast<int64_t>(weights_entry.zero_point);
					const int64_t magnitude = centered < 0 ? -centered : centered;
					if (magnitude > max_centered) max_centered = magnitude;
				}
			}
			if (bits != 16 && max_centered > 2147483647LL)
			{
				error = "layer " + std::to_string(i) + " needs an accumulator wider than 32 bits";
				return false;
			}
			std::vector<float> stored_biases;
			if (!view.tensor_to_floats(biases_entry, stored_biases))
			{
				error = "layer " + std::to_string(i) + " biases could not be decoded";
				return false;
			}
			const double bias_step = static_cast<double>(target.weight_scale) * static_cast<double>(target.input_scale);
			const double bias_limit = bits == 16 ? 1099511627776.0 : 1073741823.0;
			target.biases.resize(source.output_size);
			target.multipliers.resize(source.output_size);
			target.pre_shifts.resize(source.output_size);
			target.post_shifts.resize(source.output_size);
			for (size_t j = 0; j < source.output_size; j++)
			{
				if (!std::isfinite(stored_biases[j]))
				{
					error = "layer " + std::to_string(i) + " has a bias that is not finite";
					return false;
				}
				double bias_value = bias_step > 0.0 ? static_cast<double>(stored_biases[j]) / bias_step : 0.0;
				if (bias_value > bias_limit) bias_value = bias_limit;
				if (bias_value < -bias_limit) bias_value = -bias_limit;
				const int64_t bias_code = static_cast<int64_t>(bias_value >= 0.0 ? bias_value + 0.5 : bias_value - 0.5);
				target.biases[j] = bias_code;
				const double bias_peak = bias_code < 0 ? -static_cast<double>(bias_code) : static_cast<double>(bias_code);
				const double bound = static_cast<double>(source.input_size) * static_cast<double>(max_centered) *
										 static_cast<double>(activation_max) + bias_peak;
				if (!std::isfinite(bound) || bound > (bits == 16 ? 4.0e18 : 2147483647.0))
				{
					error = "layer " + std::to_string(i) + " needs an accumulator wider than the fixed-point path";
					return false;
				}
				const double ratio = static_cast<double>(target.weight_scale) * static_cast<double>(target.input_scale) /
									 static_cast<double>(target.output_scale);
				if (!std::isfinite(ratio) || ratio <= 0.0)
				{
					error = "layer " + std::to_string(i) + " has an invalid requantisation ratio";
					return false;
				}
				binary::plan_detail::choose_requant(bits, ratio, bound, target.pre_shifts[j], target.post_shifts[j], target.multipliers[j]);
			}
		}
		std::vector<uint8_t> check;
		if (!binary::encode_execution_plan(plan, check, error))
		{
			return false;
		}
		return true;
	}

	/*
		A fixed-point copy of a network that runs on integer arithmetic only: integer weights and
		activations, a wide integer accumulator, and one fixed-point requantisation per layer. This
		is what runs fast on a microcontroller with no FPU, where a float multiply is a few dozen
		cycles and a 8 bit integer multiply is two.

		`WeightBits` picks the width. 4 packs two weights per byte (coarsest, half the memory of 8),
		8 is the sweet spot on an AVR, and 16 is the most accurate at twice the memory and a 64 bit
		accumulator. Weight and activation codes are symmetric around zero (+/-(2^(bits-1) - 1), no
		zero point), which keeps the inner loop to one multiply and one add per weight at the cost
		of about a bit of precision. Build it from a trained float network with build(), which
		measures the activations on a few sample inputs to pick the per-layer activation scales.
		Each output neuron's row of weights is scaled on its own, so a row with small weights keeps
		its full code range instead of losing bits to a larger neighbour (the big win for 4 bit
		weights); the cost is one multiplier and two shift counts per neuron, which forward()
		reads alongside that neuron's bias. forward() allocates nothing and touches no floats;
		forward_pass() is the float in, float out convenience wrapper for desktop use and tests.
	*/
	template <int WeightBits>
	class quantised_model
	{
		static_assert(WeightBits == 4 || WeightBits == 8 || WeightBits == 16, "quantised_model takes 4, 8 or 16 weight bits");

		public:
			// Activations are int8 for 4 and 8 bit weights, int16 for 16 bit ones
			using code_type = std::conditional_t<WeightBits == 16, int16_t, int8_t>;
			// Weights are one per element, except 4 bit ones which are packed two per byte
			using weight_type = std::conditional_t<WeightBits == 4, uint8_t, code_type>;
			using accumulator_type = std::conditional_t<WeightBits == 16, int64_t, int32_t>;
			using bias_type = accumulator_type;
			// The requantisation multiplier: the 32 bit accumulator path keeps it under 65536, so the
			// 4 and 8 bit models store it in two bytes per neuron, which matters on an 8 bit MCU
			using multiplier_type = std::conditional_t<WeightBits == 16, int64_t, uint16_t>;

			// The largest code a weight and an activation can hold (the code a peak maps to)
			static constexpr int weight_max = static_cast<int>((1ul << (WeightBits - 1)) - 1);
			static constexpr int activation_max = WeightBits == 16 ? 32767 : 127;

			struct layer
			{
				uint32_t input_size = 0;
				uint32_t output_size = 0;
				helper::activation_type activation = helper::activation_type::relu;
				std::vector<weight_type> weights;           // neuron-major [output][input]; 4 bit ones pack the even input in the low nibble
				std::vector<bias_type> biases;              // one per neuron, already in accumulator units
				std::vector<multiplier_type> multipliers;   // one per neuron: the row is requantised with its own scale
				std::vector<uint8_t> pre_shifts;            // one per neuron: the accumulator is rounded and shifted right by this
				std::vector<uint8_t> post_shifts;           // one per neuron: then rounded and shifted right by this
				float input_scale = 0.0f;
				float output_scale = 0.0f;
			};

			// Builds the quantised copy of `net`. `samples` are input vectors used to measure how
			// large each layer's activations get, and at least one is needed. Returns false when
			// the network or a sample is unusable.
			bool build(const neutron::network &net, const std::vector<std::vector<float>> &samples)
			{
				layers.clear();
				widest = 0;
				first_scale = 0.0f;
				softmax_output = false;
				if (net.layers.empty())
				{
					NEUTRON_CERR << "quantised_model: the network has no layers\n";
					return false;
				}
				for (size_t i = 0; i + 1 < net.layers.size(); i++)
				{
					if (net.layers[i].activation == helper::activation_type::softmax)
					{
						NEUTRON_CERR << "quantised_model: only the output layer may use softmax\n";
						return false;
					}
				}
				softmax_output = net.layers.back().activation == helper::activation_type::softmax;
				if (samples.empty())
				{
					NEUTRON_CERR << "quantised_model: needs at least one sample to calibrate the scales\n";
					return false;
				}
				const size_t input_count = net.layers.front().input_size;
				for (const std::vector<float> &sample : samples)
				{
					if (sample.size() != input_count)
					{
						NEUTRON_CERR << "quantised_model: a sample does not match the network's input size\n";
						return false;
					}
				}
				for (const neutron::network::layer &current : net.layers)
				{
					if (current.weights.size() != static_cast<size_t>(current.input_size) * current.output_size || current.biases.size() != current.output_size)
					{
						NEUTRON_CERR << "quantised_model: a layer's weights or biases do not match its dimensions\n";
						return false;
					}
					if (current.output_size > widest)
					{
						widest = current.output_size;
					}
				}

				// Calibrate: run the float network over the samples and keep the largest absolute
				// input and activation each layer produces
				float input_peak = 0.0f;
				for (const std::vector<float> &sample : samples)
				{
					for (const float value : sample)
					{
						const float size = value < 0.0f ? -value : value;
						if (size > input_peak)
						{
							input_peak = size;
						}
					}
				}
				std::vector<std::vector<float>> activation_peaks(net.layers.size());
				for (size_t i = 0; i < net.layers.size(); i++)
				{
					activation_peaks[i].assign(net.layers[i].output_size, 0.0f);
				}
				for (const std::vector<float> &sample : samples)
				{
					neutron::network::output result = net.forward_pass(sample);
					if (result.activations.empty())
					{
						NEUTRON_CERR << "quantised_model: the network refused a calibration sample\n";
						return false;
					}
					size_t offset = 0;
					for (size_t i = 0; i < net.layers.size(); i++)
					{
						// A softmax output is quantised as raw logits, so measure the pre-activations
						const bool logits = softmax_output && i + 1 == net.layers.size();
						const std::vector<float> &values = logits ? result.pre_activations : result.activations;
						for (size_t j = 0; j < net.layers[i].output_size; j++)
						{
							float value = values[offset + j];
							if (value < 0.0f)
							{
								value = -value;
							}
							if (value > activation_peaks[i][j])
							{
								activation_peaks[i][j] = value;
							}
						}
						offset += net.layers[i].output_size;
					}
				}

				// One activation scale per tensor: the peak maps to the largest code. Each output
				// neuron's row of weights gets its own scale, so a small row keeps its code range.
				const float activation_step = static_cast<float>(activation_max);
				first_scale = input_peak > 0.0f ? input_peak / activation_step : 1.0f / activation_step;
				layers.resize(net.layers.size());
				for (size_t i = 0; i < net.layers.size(); i++)
				{
					const neutron::network::layer &source = net.layers[i];
					layer &target = layers[i];
					target.input_size = source.input_size;
					target.output_size = source.output_size;
					// A softmax output layer is quantised as raw logits; forward_pass applies softmax
					target.activation = (softmax_output && i + 1 == net.layers.size()) ? helper::activation_type::linear : source.activation;
					target.input_scale = i == 0 ? first_scale : layers[i - 1].output_scale;

					float output_peak = 0.0f;
					for (const float value : activation_peaks[i])
					{
						if (value > output_peak)
						{
							output_peak = value;
						}
					}
					target.output_scale = output_peak > 0.0f ? output_peak / activation_step : target.input_scale;

					const size_t rows = source.output_size;
					const size_t columns = source.input_size;
					const float weight_step = static_cast<float>(weight_max);
					target.biases.resize(rows);
					target.multipliers.resize(rows);
					target.pre_shifts.resize(rows);
					target.post_shifts.resize(rows);
					// Two codes per byte, the even input in the low nibble, rows padded to whole bytes
					const size_t row_bytes = (columns + 1) / 2;
					target.weights.assign(WeightBits == 4 ? row_bytes * rows : rows * columns, weight_type(0));

					for (size_t j = 0; j < rows; j++)
					{
						// Weights, symmetric around zero, with this row's peak mapped to the largest code
						const float *row_weights = source.weights.data() + j * columns;
						float weight_peak = 0.0f;
						for (size_t k = 0; k < columns; k++)
						{
							const float value = row_weights[k];
							const float size = value < 0.0f ? -value : value;
							if (size > weight_peak)
							{
								weight_peak = size;
							}
						}
						const float weight_scale = weight_peak > 0.0f ? weight_peak / weight_step : 1.0f;
						if constexpr (WeightBits == 4)
						{
							for (size_t k = 0; k < columns; k++)
							{
								const int code = clamp_code(std::lround(static_cast<double>(row_weights[k]) / static_cast<double>(weight_scale)), weight_max);
								if ((k & 1) == 0)
								{
									target.weights[j * row_bytes + k / 2] |= static_cast<uint8_t>(code & 0x0F);
								}
								else
								{
									target.weights[j * row_bytes + k / 2] |= static_cast<uint8_t>((code & 0x0F) << 4);
								}
							}
						}
						else
						{
							for (size_t k = 0; k < columns; k++)
							{
								target.weights[j * columns + k] = static_cast<weight_type>(clamp_code(std::lround(static_cast<double>(row_weights[k]) / static_cast<double>(weight_scale)), weight_max));
							}
						}

						// Biases in accumulator units: one accumulator step is this row's weight_scale * input_scale
						const double bias_step = static_cast<double>(weight_scale) * static_cast<double>(target.input_scale);
						const double bias_limit = WeightBits == 16 ? 1099511627776.0 : 1073741823.0;
						double quantised = bias_step > 0.0 ? static_cast<double>(source.biases[j]) / bias_step : 0.0;
						if (quantised > bias_limit)
						{
							quantised = bias_limit;
						}
						if (quantised < -bias_limit)
						{
							quantised = -bias_limit;
						}
						const bias_type code = static_cast<bias_type>(quantised >= 0.0 ? quantised + 0.5 : quantised - 0.5);
						target.biases[j] = code;
						const double bias_peak = code < 0 ? -static_cast<double>(code) : static_cast<double>(code);

						// Requantisation: output = accumulator * weight_scale * input_scale / output_scale,
						// evaluated as ((acc >> pre_shift) * multiplier) >> post_shift with the shifts and
						// multiplier chosen so nothing leaves the accumulator type
						const double ratio = static_cast<double>(weight_scale) * static_cast<double>(target.input_scale) / static_cast<double>(target.output_scale);
						const double bound = static_cast<double>(columns) * static_cast<double>(weight_max) * static_cast<double>(activation_max) + bias_peak;
						choose_requant(ratio, bound, target.pre_shifts[j], target.post_shifts[j], target.multipliers[j]);
					}
				}
				return true;
			}
			size_t input_size() const { return layers.empty() ? 0 : layers.front().input_size; }
			size_t output_size() const { return layers.empty() ? 0 : layers.back().output_size; }
			size_t layer_count() const { return layers.size(); }
			// Read-only view of one layer's quantised data (index below layer_count()), for inspecting
			// or exporting a built model
			const layer &layer_at(size_t index) const { return layers[index]; }
			// How many codes one forward() call needs for `scratch` (code_type elements)
			size_t scratch_size() const { return 2 * widest; }
			// RAM the quantised weights, biases and per-neuron requantisation parameters take
			size_t weight_bytes() const
			{
				size_t total = 0;
				for (const layer &current : layers)
				{
					total += current.weights.size() * sizeof(weight_type) + current.biases.size() * sizeof(bias_type) +
							 current.multipliers.size() * sizeof(multiplier_type) + current.pre_shifts.size() + current.post_shifts.size();
				}
				return total;
			}
			// Float size of one input step and of one output step
			float input_scale() const { return first_scale; }
			float output_scale() const { return layers.empty() ? 0.0f : layers.back().output_scale; }
			// True when the source network had a softmax output layer. forward() returns logit codes
			// in that case and forward_pass() applies the softmax in float.
			bool has_softmax_output() const { return softmax_output; }

			// Quantises a float input (input_size values) with the input scale
			void quantise_input(const float *input, code_type *out) const
			{
				const double inverse = first_scale > 0.0f ? 1.0 / static_cast<double>(first_scale) : 1.0;
				const double limit = static_cast<double>(activation_max);
				for (size_t i = 0; i < input_size(); i++)
				{
					const double scaled = static_cast<double>(input[i]) * inverse;
					if (scaled >= limit)
					{
						out[i] = static_cast<code_type>(activation_max);
					}
					else if (scaled <= -limit)
					{
						out[i] = static_cast<code_type>(-activation_max);
					}
					else
					{
						out[i] = static_cast<code_type>(std::lround(scaled));
					}
				}
			}

			// Turns one quantised output back into a float
			float dequantise_output(code_type value) const
			{
				return static_cast<float>(value) * output_scale();
			}

			// Integer inference: `output` gets output_size codes, and `scratch` needs scratch_size()
			// codes that may be reused between calls. Allocates nothing and does no float arithmetic.
			bool forward(const code_type *input, code_type *output, code_type *scratch) const
			{
				if (layers.empty() || input == nullptr || output == nullptr || scratch == nullptr)
				{
					NEUTRON_CERR << "quantised_model: forward needs a built model, an input, an output and scratch\n";
					return false;
				}

				// The layer outputs ping-pong between the two halves of the scratch
				code_type *buffers[2] = {scratch, scratch + widest};
				const code_type *source = input;
				code_type *target = buffers[0];
				for (size_t i = 0; i < layers.size(); i++)
				{
					const layer &current = layers[i];
					const weight_type *weights = current.weights.data();
					const size_t row_step = WeightBits == 4 ? (static_cast<size_t>(current.input_size) + 1) / 2 : static_cast<size_t>(current.input_size);
					for (size_t j = 0; j < current.output_size; j++)
					{
						const weight_type *row = weights + static_cast<size_t>(j) * row_step;
						accumulator_type accumulator = current.biases[j];
						if constexpr (WeightBits == 4)
						{
							// Two weights per byte, the even input in the low nibble
							size_t k = 0;
							for (; k + 1 < current.input_size; k += 2)
							{
								const uint8_t byte = row[k / 2];
								const int32_t low = static_cast<int8_t>(byte << 4) >> 4;
								const int32_t high = static_cast<int8_t>(byte) >> 4;
								accumulator += low * static_cast<int32_t>(source[k]) + high * static_cast<int32_t>(source[k + 1]);
							}
							if (k < current.input_size)
							{
								const int32_t low = static_cast<int8_t>(row[k / 2] << 4) >> 4;
								accumulator += low * static_cast<int32_t>(source[k]);
							}
						}
						else
						{
							for (size_t k = 0; k < current.input_size; k++)
							{
								accumulator += static_cast<accumulator_type>(row[k]) * static_cast<accumulator_type>(source[k]);
							}
						}

						accumulator_type value = requantise(accumulator, current.pre_shifts[j], current.multipliers[j], current.post_shifts[j]);
						if (value > activation_max)
						{
							value = activation_max;
						}
						if (value < -activation_max)
						{
							value = -activation_max;
						}
						if (current.activation == helper::activation_type::relu && value < 0)
						{
							value = 0;
						}
						target[j] = static_cast<code_type>(value);
					}
					source = target;
					target = target == buffers[0] ? buffers[1] : buffers[0];
				}

				for (size_t i = 0; i < layers.back().output_size; i++)
				{
					output[i] = source[i];
				}
				return true;
			}
			// Float in, float out: quantises the input, runs forward() and scales the outputs
			std::vector<float> forward_pass(const std::vector<float> &inputs) const
			{
				std::vector<float> outputs;
				if (layers.empty() || inputs.size() != input_size())
				{
					NEUTRON_CERR << "quantised_model: forward_pass got an input that does not match the model\n";
					return outputs;
				}

				std::vector<code_type> quantised(input_size());
				std::vector<code_type> codes(output_size());
				std::vector<code_type> scratch(scratch_size());
				quantise_input(inputs.data(), quantised.data());
				forward(quantised.data(), codes.data(), scratch.data());

				outputs.resize(output_size());
				const float step = layers.back().output_scale;
				for (size_t i = 0; i < outputs.size(); i++)
				{
					outputs[i] = static_cast<float>(codes[i]) * step;
				}
				if (softmax_output)
				{
					helper::softmax(outputs.data(), outputs.size(), outputs.data());
				}
				return outputs;
			}

		private:
			// Picks the shifts and multiplier that turn one row's accumulator into activation codes:
			// ratio is weight_scale * input_scale / output_scale and bound caps the accumulator, and
			// the value is evaluated as ((acc >> pre_shift) * multiplier) >> post_shift. The shifts
			// and the multiplier are chosen so nothing leaves the accumulator type.
			static void choose_requant(double ratio, double bound, uint8_t &pre_shift_out, uint8_t &post_shift_out, multiplier_type &multiplier_out)
			{
				int pre_shift = 0;
				int post_shift = 0;
				accumulator_type multiplier = 1;
				if constexpr (WeightBits == 16)
				{
					// 64 bit accumulator: |t| stays under 2^30 and the multiplier under 2^30, so
					// the product stays under 2^60 and there are about 30 bits of multiplier
					while (bound / std::ldexp(1.0, pre_shift) > 1073741824.0 && pre_shift < 60)
					{
						pre_shift++;
					}
					double scaled = ratio * std::ldexp(1.0, pre_shift);
					while (scaled > 1073741824.0 && pre_shift < 60)
					{
						pre_shift++;
						scaled *= 0.5;
					}
					while (scaled < 536870912.0 && post_shift < 60)
					{
						post_shift++;
						scaled *= 2.0;
					}
					multiplier = static_cast<accumulator_type>(std::llround(scaled));
					if (multiplier < 1)
					{
						multiplier = 1;
					}
					if (multiplier > 1073741824)
					{
						multiplier = 1073741824;
					}
				}
				else
				{
					// 32 bit accumulator: |t| stays under 32000 and the multiplier under 65535, so
					// the product stays inside int32
					while (bound / std::ldexp(1.0, pre_shift) > 32000.0 && pre_shift < 30)
					{
						pre_shift++;
					}
					double scaled = ratio * std::ldexp(1.0, pre_shift);
					while (scaled > 60000.0 && pre_shift < 30)
					{
						pre_shift++;
						scaled *= 0.5;
					}
					while (scaled < 16384.0 && post_shift < 30)
					{
						post_shift++;
						scaled *= 2.0;
					}
					multiplier = static_cast<accumulator_type>(std::lround(scaled));
					if (multiplier < 1)
					{
						multiplier = 1;
					}
					if (multiplier > 65535)
					{
						multiplier = 65535;
					}
				}
				pre_shift_out = static_cast<uint8_t>(pre_shift);
				post_shift_out = static_cast<uint8_t>(post_shift);
				multiplier_out = static_cast<multiplier_type>(multiplier);
			}

			// The fixed-point requantisation, in integers only: (value + half) then a shift is a
			// rounding shift for negatives as well as positives
			static accumulator_type requantise(accumulator_type accumulator, uint8_t pre_shift, multiplier_type multiplier, uint8_t post_shift)
			{
				accumulator_type value = accumulator;
				if (pre_shift > 0)
				{
					value = (value + (static_cast<accumulator_type>(1) << (pre_shift - 1))) >> pre_shift;
				}
				value = value * static_cast<accumulator_type>(multiplier);
				if (post_shift > 0)
				{
					value = (value + (static_cast<accumulator_type>(1) << (post_shift - 1))) >> post_shift;
				}
				return value;
			}

			// Clamps a rounded code into the symmetric range
			static int clamp_code(long value, int limit)
			{
				if (value < -limit)
				{
					return -limit;
				}
				if (value > limit)
				{
					return limit;
				}
				return static_cast<int>(value);
			}

			std::vector<layer> layers;
			float first_scale = 0.0f;
			size_t widest = 0;
			bool softmax_output = false;
	};

	// Integer inference at 4, 8 or 16 bits per weight
	using int4_model = quantised_model<4>;
	using int8_model = quantised_model<8>;
	using int16_model = quantised_model<16>;

	/*
		Integer inference directly from a .neu file's stored tensor bytes plus the optional execution
		plan (metadata tag 13). Unlike quantised_model, which re-quantises a float network into its
		own symmetric per-row layout, this model copies the stored affine weight codes verbatim and
		uses the plan's activation scales, integer biases and requantisation parameters. The forward
		pass is integer only; loading a file without a valid plan returns false and callers should
		fall back to network/read_network or quantised_model.
	*/
	template <int WeightBits>
	class native_model
	{
		static_assert(WeightBits == 4 || WeightBits == 8 || WeightBits == 16, "native_model takes 4, 8 or 16 weight bits");

		public:
			using code_type = std::conditional_t<WeightBits == 16, int16_t, int8_t>;
			using accumulator_type = std::conditional_t<WeightBits == 16, int64_t, int32_t>;
			using bias_type = accumulator_type;
			using multiplier_type = std::conditional_t<WeightBits == 16, int64_t, uint16_t>;
			static constexpr int activation_max = WeightBits == 16 ? 32767 : 127;

			struct layer
			{
				uint32_t input_size = 0;
				uint32_t output_size = 0;
				helper::activation_type activation = helper::activation_type::relu;
				binary::dtype weight_type = binary::dtype::int8;
				std::vector<uint8_t> weights; // stored packed codes, exactly as in the file
				std::vector<bias_type> biases;
				std::vector<multiplier_type> multipliers;
				std::vector<uint8_t> pre_shifts;
				std::vector<uint8_t> post_shifts;
				float input_scale = 0.0f;
				float output_scale = 0.0f;
				float weight_scale = 1.0f;
				int32_t weight_zero_point = 0;
			};

			// Loads and validates an in-memory image. Returns false when the image is corrupt,
			// has no plan, or its plan does not match the stored tensors and architecture.
			bool load(const binary::image &view)
			{
				layers.clear();
				widest = 0;
				first_scale = 0.0f;
				softmax_output = false;
				if (!view.verify())
				{
					NEUTRON_CERR << "native_model: the image failed its checksum or parity check\n";
					return false;
				}
				uint32_t input_size = 0;
				std::vector<binary::layer_info> description;
				if (!binary::read_architecture(view.metadata(), view.head.meta_size, input_size, description) || description.empty())
				{
					NEUTRON_CERR << "native_model: the image has no readable architecture metadata\n";
					return false;
				}
				binary::execution_plan plan;
				if (!binary::read_execution_plan(view, plan))
				{
					NEUTRON_CERR << "native_model: the image has no valid execution plan\n";
					return false;
				}
				if (plan.input_size != input_size || plan.layers.size() != description.size())
				{
					NEUTRON_CERR << "native_model: the execution plan does not match the architecture\n";
					return false;
				}
				first_scale = plan.input_scale;
				layers.resize(description.size());
				for (size_t i = 0; i < description.size(); i++)
				{
					const binary::execution_plan_layer &planned = plan.layers[i];
					const binary::layer_info &arch = description[i];
					int bits = 0;
					if (!binary::execution_plan_weight_bits(static_cast<binary::dtype>(planned.weight_type), bits) || bits != WeightBits ||
						planned.input_size != arch.input_size || planned.output_size != arch.output_size ||
						planned.activation != arch.activation || arch.activation > static_cast<uint32_t>(helper::activation_type::softmax))
					{
						NEUTRON_CERR << "native_model: layer " << i << " does not match the plan or weight width\n";
						return false;
					}
					if (arch.activation == static_cast<uint32_t>(helper::activation_type::softmax) && i + 1 != description.size())
					{
						NEUTRON_CERR << "native_model: only the output layer may use softmax\n";
						return false;
					}
					binary::tensor_entry weights_entry;
					binary::tensor_entry biases_entry;
					if (!view.find(static_cast<uint16_t>(i), static_cast<uint8_t>(binary::role::weights), weights_entry) ||
						!view.find(static_cast<uint16_t>(i), static_cast<uint8_t>(binary::role::biases), biases_entry))
					{
						NEUTRON_CERR << "native_model: layer " << i << " is missing weights or biases\n";
						return false;
					}
					if (weights_entry.type != planned.weight_type || weights_entry.scale != planned.weight_scale ||
						weights_entry.zero_point != planned.weight_zero_point ||
						weights_entry.elements != static_cast<uint64_t>(arch.input_size) * arch.output_size ||
						biases_entry.elements != arch.output_size ||
						binary::crc32(view.data + weights_entry.offset,
										  static_cast<size_t>(binary::dtype_packed_bytes(static_cast<binary::dtype>(weights_entry.type), weights_entry.elements))) != planned.weight_crc32 ||
						binary::crc32(view.data + biases_entry.offset,
										  static_cast<size_t>(binary::dtype_packed_bytes(static_cast<binary::dtype>(biases_entry.type), biases_entry.elements))) != planned.bias_crc32)
					{
						NEUTRON_CERR << "native_model: the plan for layer " << i << " does not match the stored tensors\n";
						return false;
					}
					if (planned.biases.size() != arch.output_size || planned.multipliers.size() != arch.output_size ||
						planned.pre_shifts.size() != arch.output_size || planned.post_shifts.size() != arch.output_size)
					{
						NEUTRON_CERR << "native_model: the plan for layer " << i << " has mismatched arrays\n";
						return false;
					}
					layer &target = layers[i];
					target.input_size = arch.input_size;
					target.output_size = arch.output_size;
					target.weight_type = static_cast<binary::dtype>(planned.weight_type);
					target.activation = static_cast<helper::activation_type>(arch.activation);
					target.input_scale = planned.input_scale;
					target.output_scale = planned.output_scale;
					target.weight_scale = planned.weight_scale;
					target.weight_zero_point = planned.weight_zero_point;
					if (target.activation == helper::activation_type::softmax)
					{
						target.activation = helper::activation_type::linear;
						softmax_output = true;
					}
					const uint64_t packed = binary::dtype_packed_bytes(target.weight_type, weights_entry.elements);
					target.weights.assign(view.data + weights_entry.offset, view.data + weights_entry.offset + static_cast<size_t>(packed));
					target.biases.resize(arch.output_size);
					target.multipliers.resize(arch.output_size);
					target.pre_shifts = planned.pre_shifts;
					target.post_shifts = planned.post_shifts;
					for (size_t j = 0; j < arch.output_size; j++)
					{
						const int64_t bias = planned.biases[j];
						if (WeightBits != 16 && (bias < -2147483648LL || bias > 2147483647LL))
						{
							NEUTRON_CERR << "native_model: a bias does not fit the accumulator\n";
							return false;
						}
						if (WeightBits != 16 && planned.multipliers[j] > 65535)
						{
							NEUTRON_CERR << "native_model: a multiplier does not fit the requantisation width\n";
							return false;
						}
						if (WeightBits == 16 && planned.multipliers[j] > 0x7FFFFFFFFFFFFFFFULL)
						{
							NEUTRON_CERR << "native_model: a multiplier does not fit the requantisation width\n";
							return false;
						}
						target.biases[j] = static_cast<bias_type>(bias);
						target.multipliers[j] = static_cast<multiplier_type>(planned.multipliers[j]);
					}
					if (target.output_size > widest)
					{
						widest = target.output_size;
					}
				}
				return true;
			}
			bool load(const uint8_t *bytes, size_t length)
			{
				binary::image view;
				if (!view.parse(bytes, length))
				{
					NEUTRON_CERR << "native_model: the data is not a readable v3 neutron image\n";
					return false;
				}
				return load(view);
			}
#ifndef NEUTRON_NO_IO
			bool load(const char *location)
			{
				binary::image view;
				if (!view.load(location))
				{
					NEUTRON_CERR << "native_model: \"" << location << "\" is not a readable v3 neutron file\n";
					return false;
				}
				return load(view);
			}
#endif
			size_t input_size() const { return layers.empty() ? 0 : layers.front().input_size; }
			size_t output_size() const { return layers.empty() ? 0 : layers.back().output_size; }
			size_t layer_count() const { return layers.size(); }
			const layer &layer_at(size_t index) const { return layers[index]; }
			size_t scratch_size() const { return 2 * widest; }
			float input_scale() const { return first_scale; }
			float output_scale() const { return layers.empty() ? 0.0f : layers.back().output_scale; }
			bool has_softmax_output() const { return softmax_output; }
			// RAM the copied weights, integer biases and requantisation parameters take.
			size_t weight_bytes() const
			{
				size_t total = 0;
				for (const layer &current : layers)
				{
					total += current.weights.size() + current.biases.size() * sizeof(bias_type) +
							 current.multipliers.size() * sizeof(multiplier_type) + current.pre_shifts.size() + current.post_shifts.size();
				}
				return total;
			}

			// Quantises a float input with the plan's input scale, using the activation code range
			// of this model's weight width.
			void quantise_input(const float *input, code_type *out) const
			{
				const double inverse = first_scale > 0.0f ? 1.0 / static_cast<double>(first_scale) : 1.0;
				const double limit = static_cast<double>(activation_max);
				for (size_t i = 0; i < input_size(); i++)
				{
					const double scaled = static_cast<double>(input[i]) * inverse;
					if (scaled >= limit)
					{
						out[i] = static_cast<code_type>(activation_max);
					}
					else if (scaled <= -limit)
					{
						out[i] = static_cast<code_type>(-activation_max);
					}
					else
					{
						out[i] = static_cast<code_type>(std::lround(scaled));
					}
				}
			}

			float dequantise_output(code_type value) const
			{
				return static_cast<float>(value) * output_scale();
			}

			// Integer inference over the stored affine weights: `output` gets output_size codes,
			// and `scratch` needs scratch_size() codes. Allocates nothing and touches no floats.
			bool forward(const code_type *input, code_type *output, code_type *scratch) const
			{
				if (layers.empty() || input == nullptr || output == nullptr || scratch == nullptr)
				{
					NEUTRON_CERR << "native_model: forward needs a loaded model, an input, an output and scratch\n";
					return false;
				}
				code_type *buffers[2] = {scratch, scratch + widest};
				const code_type *source = input;
				code_type *target = buffers[0];
				for (size_t i = 0; i < layers.size(); i++)
				{
					const layer &current = layers[i];
					const accumulator_type zero_point = static_cast<accumulator_type>(current.weight_zero_point);
					for (size_t j = 0; j < current.output_size; j++)
					{
						accumulator_type accumulator = current.biases[j];
						if constexpr (WeightBits == 4)
						{
							const bool signed_codes = current.weight_type == binary::dtype::int4;
							const size_t row_offset = j * static_cast<size_t>(current.input_size);
							for (size_t k = 0; k < current.input_size; k++)
							{
								const size_t index = row_offset + k;
								const uint8_t byte = current.weights[index / 2];
								int32_t code = 0;
								if ((index & 1) == 0)
								{
									code = signed_codes ? (static_cast<int8_t>(byte << 4) >> 4) : (byte & 0x0F);
								}
								else
								{
									code = signed_codes ? (static_cast<int8_t>(byte) >> 4) : (byte >> 4);
								}
								accumulator += (static_cast<accumulator_type>(code) - zero_point) *
											   static_cast<accumulator_type>(source[k]);
							}
						}
						else if constexpr (WeightBits == 8)
						{
							const uint8_t *row = current.weights.data() + j * static_cast<size_t>(current.input_size);
							const bool signed_codes = current.weight_type == binary::dtype::int8;
							for (size_t k = 0; k < current.input_size; k++)
							{
								const int32_t code = signed_codes ? static_cast<int8_t>(row[k]) : static_cast<int32_t>(row[k]);
								accumulator += (static_cast<accumulator_type>(code) - zero_point) *
											   static_cast<accumulator_type>(source[k]);
							}
						}
						else
						{
							const uint8_t *row = current.weights.data() + j * static_cast<size_t>(current.input_size) * 2;
							for (size_t k = 0; k < current.input_size; k++)
							{
								const int32_t code = static_cast<int16_t>(binary::get_u16(row + k * 2));
								accumulator += (static_cast<accumulator_type>(code) - zero_point) *
											   static_cast<accumulator_type>(source[k]);
							}
						}
						accumulator_type value = requantise(accumulator, current.pre_shifts[j], current.multipliers[j], current.post_shifts[j]);
						if (value > activation_max) value = activation_max;
						if (value < -activation_max) value = -activation_max;
						if (current.activation == helper::activation_type::relu && value < 0) value = 0;
						target[j] = static_cast<code_type>(value);
					}
					source = target;
					target = target == buffers[0] ? buffers[1] : buffers[0];
				}
				for (size_t i = 0; i < layers.back().output_size; i++)
				{
					output[i] = source[i];
				}
				return true;
			}

			// Float in, float out convenience wrapper: quantise the input, run the integer forward
			// pass and scale the output codes. Softmax models return probabilities here, while
			// forward() returns raw logit codes.
			std::vector<float> forward_pass(const std::vector<float> &inputs) const
			{
				std::vector<float> outputs;
				if (layers.empty() || inputs.size() != input_size())
				{
					NEUTRON_CERR << "native_model: forward_pass got an input that does not match the model\n";
					return outputs;
				}
				std::vector<code_type> quantised(input_size());
				std::vector<code_type> codes(output_size());
				std::vector<code_type> scratch(scratch_size());
				quantise_input(inputs.data(), quantised.data());
				if (!forward(quantised.data(), codes.data(), scratch.data()))
				{
					return outputs;
				}
				outputs.resize(output_size());
				const float step = layers.back().output_scale;
				for (size_t i = 0; i < outputs.size(); i++)
				{
					outputs[i] = static_cast<float>(codes[i]) * step;
				}
				if (softmax_output)
				{
					helper::softmax(outputs.data(), outputs.size(), outputs.data());
				}
				return outputs;
			}

		private:
			// Same fixed-point requantisation as quantised_model: round with a half-shift for
			// negatives as well as positives, then multiply and shift.
			static accumulator_type requantise(accumulator_type accumulator, uint8_t pre_shift, multiplier_type multiplier, uint8_t post_shift)
			{
				accumulator_type value = accumulator;
				if (pre_shift > 0)
				{
					value = (value + (static_cast<accumulator_type>(1) << (pre_shift - 1))) >> pre_shift;
				}
				value = value * static_cast<accumulator_type>(multiplier);
				if (post_shift > 0)
				{
					value = (value + (static_cast<accumulator_type>(1) << (post_shift - 1))) >> post_shift;
				}
				return value;
			}

			std::vector<layer> layers;
			float first_scale = 0.0f;
			size_t widest = 0;
			bool softmax_output = false;
	};

	using native_int4_model = native_model<4>;
	using native_int8_model = native_model<8>;
	using native_int16_model = native_model<16>;

	// The floating formats float_model can keep its weights and activations in
	enum class float_format : uint8_t
	{
		fp32 = 0,
		fp16 = 1,
		bf16 = 2
	};

	/*
		A network that runs inference in a chosen floating format: weights, biases and activations
		are stored in it, which halves the memory for fp16 and bf16, and the arithmetic runs in
		that width on a core whose FPU has it.

		The compute scalar is the format's own type where the compiler has one (`_Float16`,
		`__bf16`) and float otherwise. In the float case every multiply and add is rounded back to
		the format through the exact codecs, so the results repeat on every target, but that
		fallback is only worth it for the memory saving. Either way each operation is rounded to
		the format, which is what accumulating in it on hardware does. fp32 is the reference path.
		Note that a 32 bit FPU (the usual MCU kind) is fastest with fp32: pick fp16 or bf16 when
		memory matters or when the core has half precision arithmetic.
	*/
	template <float_format Format>
	class float_model
	{
		public:
// The scalar types are used where the compiler has them; define NEUTRON_NO_FLOAT16 or
// NEUTRON_NO_BFLOAT16 to force the float and codec fallback (what a target without them gets).
#if defined(__FLT16_MANT_DIG__) && !defined(NEUTRON_NO_FLOAT16)
			using half_type = _Float16;
#else
			using half_type = float; // no scalar half here: compute in float, round through the codec
#endif
#if defined(__BFLT16_MANT_DIG__) && !defined(NEUTRON_NO_BFLOAT16)
			using bfloat_type = __bf16;
#else
			using bfloat_type = float;
#endif
			// What the arithmetic runs in: the format itself where the compiler has it, else float
			using scalar = std::conditional_t<Format == float_format::fp16, half_type,
				std::conditional_t<Format == float_format::bf16, bfloat_type, float>>;
			// What the values are stored as: float for fp32, the 16 bit encoding for the others
			using storage_type = std::conditional_t<Format == float_format::fp32, float, uint16_t>;

			struct layer
			{
				uint32_t input_size = 0;
				uint32_t output_size = 0;
				helper::activation_type activation = helper::activation_type::relu;
				std::vector<storage_type> weights; // neuron-major [output][input]
				std::vector<storage_type> biases;
			};

			// Copies the network into the chosen format. Returns false when it is unusable.
			bool build(const neutron::network &net)
			{
				layers.clear();
				widest = 0;
				softmax_output = false;
				if (net.layers.empty())
				{
					NEUTRON_CERR << "float_model: the network has no layers\n";
					return false;
				}
				for (size_t i = 0; i < net.layers.size(); i++)
				{
					const neutron::network::layer &current = net.layers[i];
					if (current.weights.size() != static_cast<size_t>(current.input_size) * current.output_size || current.biases.size() != current.output_size)
					{
						NEUTRON_CERR << "float_model: a layer's weights or biases do not match its dimensions\n";
						return false;
					}
					if (current.activation == helper::activation_type::softmax && i + 1 != net.layers.size())
					{
						NEUTRON_CERR << "float_model: only the output layer may use softmax\n";
						return false;
					}
					if (current.output_size > widest)
					{
						widest = current.output_size;
					}
				}
				softmax_output = net.layers.back().activation == helper::activation_type::softmax;

				layers.resize(net.layers.size());
				for (size_t i = 0; i < net.layers.size(); i++)
				{
					const neutron::network::layer &source = net.layers[i];
					layer &target = layers[i];
					target.input_size = source.input_size;
					target.output_size = source.output_size;
					// A softmax output layer is stored as raw logits; forward_pass applies softmax
					target.activation = (softmax_output && i + 1 == net.layers.size()) ? helper::activation_type::linear : source.activation;
					target.weights.resize(source.weights.size());
					for (size_t k = 0; k < source.weights.size(); k++)
					{
						target.weights[k] = pack(source.weights[k]);
					}
					target.biases.resize(source.biases.size());
					for (size_t j = 0; j < source.biases.size(); j++)
					{
						target.biases[j] = pack(source.biases[j]);
					}
				}
				return true;
			}

			size_t input_size() const { return layers.empty() ? 0 : layers.front().input_size; }
			size_t output_size() const { return layers.empty() ? 0 : layers.back().output_size; }
			size_t layer_count() const { return layers.size(); }
			// How many scalars one forward() call needs for `scratch`
			size_t scratch_size() const { return 2 * widest; }
			// True when the source network had a softmax output layer. forward() returns logits in
			// that case and forward_pass() applies the softmax in float.
			bool has_softmax_output() const { return softmax_output; }
			// RAM the stored weights and biases take
			size_t weight_bytes() const
			{
				size_t total = 0;
				for (const layer &current : layers)
				{
					total += (current.weights.size() + current.biases.size()) * sizeof(storage_type);
				}
				return total;
			}
			// Packs a float into storage, rounded to the format (exact and identical everywhere)
			static storage_type pack(float value)
			{
				if constexpr (Format == float_format::fp16)
				{
					return neutron::binary::fp16_encode(value);
				}
				else if constexpr (Format == float_format::bf16)
				{
					return neutron::binary::bf16_encode(value);
				}
				else
				{
					return value;
				}
			}

			// Unpacks storage back to float
			static float unpack(storage_type stored)
			{
				if constexpr (Format == float_format::fp16)
				{
					return neutron::binary::fp16_decode(stored);
				}
				else if constexpr (Format == float_format::bf16)
				{
					return neutron::binary::bf16_decode(stored);
				}
				else
				{
					return stored;
				}
			}

			// Storage into the compute scalar
			static scalar load(storage_type stored)
			{
				if constexpr (std::is_same<scalar, float>::value)
				{
					return unpack(stored);
				}
				else
				{
					// the scalar is the format itself, so the stored bits are its bits
					scalar value = static_cast<scalar>(0.0f);
					std::memcpy(&value, &stored, sizeof(storage_type));
					return value;
				}
			}

			// Compute scalar back into storage
			static storage_type store(scalar value)
			{
				if constexpr (std::is_same<scalar, float>::value)
				{
					return pack(value);
				}
				else
				{
					storage_type bits = 0;
					std::memcpy(&bits, &value, sizeof(storage_type));
					return bits;
				}
			}

			// Rounds a scalar back to what the format holds: identity when the scalar is the format,
			// and the codec round trip when it is the float fallback
			static scalar narrow(scalar value)
			{
				if constexpr (std::is_same<scalar, float>::value && Format != float_format::fp32)
				{
					return static_cast<scalar>(unpack(pack(value)));
				}
				else
				{
					return value;
				}
			}

			static scalar multiply(scalar left, scalar right)
			{
				return narrow(left * right);
			}

			static scalar add(scalar left, scalar right)
			{
				return narrow(left + right);
			}

			// Rounds a float input to the format, ready for forward()
			void encode_input(const float *input, scalar *out) const
			{
				for (size_t i = 0; i < input_size(); i++)
				{
					out[i] = narrow(static_cast<scalar>(input[i]));
				}
			}

			// Widens the outputs of forward() back to floats
			void decode_output(const scalar *input, float *out) const
			{
				for (size_t i = 0; i < output_size(); i++)
				{
					out[i] = static_cast<float>(input[i]);
				}
			}
			// Inference in the chosen format: `output` gets output_size scalars, `scratch` needs
			// scratch_size() scalars that may be reused between calls. Allocates nothing; the only
			// widening happens when this target has no scalar type for the format.
			bool forward(const scalar *input, scalar *output, scalar *scratch) const
			{
				if (layers.empty() || input == nullptr || output == nullptr || scratch == nullptr)
				{
					NEUTRON_CERR << "float_model: forward needs a built model, an input, an output and scratch\n";
					return false;
				}

				// The layer outputs ping-pong between the two halves of the scratch
				scalar *buffers[2] = {scratch, scratch + widest};
				const scalar *source = input;
				scalar *target = buffers[0];
				for (size_t i = 0; i < layers.size(); i++)
				{
					const layer &current = layers[i];
					const storage_type *weights = current.weights.data();
					const storage_type *biases = current.biases.data();
					for (size_t j = 0; j < current.output_size; j++)
					{
						scalar accumulator = load(biases[j]);
						const storage_type *row = weights + static_cast<size_t>(j) * current.input_size;
						for (size_t k = 0; k < current.input_size; k++)
						{
							accumulator = add(accumulator, multiply(load(row[k]), source[k]));
						}
						if (current.activation == helper::activation_type::relu)
						{
							const scalar zero = static_cast<scalar>(0.0f);
							accumulator = accumulator > zero ? accumulator : zero;
						}
						target[j] = narrow(accumulator);
					}
					source = target;
					target = target == buffers[0] ? buffers[1] : buffers[0];
				}

				for (size_t i = 0; i < layers.back().output_size; i++)
				{
					output[i] = source[i];
				}
				return true;
			}

			// Float in, float out: rounds the input to the format, runs forward() and widens the
			// outputs back
			std::vector<float> forward_pass(const std::vector<float> &inputs) const
			{
				std::vector<float> outputs;
				if (layers.empty() || inputs.size() != input_size())
				{
					NEUTRON_CERR << "float_model: forward_pass got an input that does not match the model\n";
					return outputs;
				}

				std::vector<scalar> encoded(input_size());
				std::vector<scalar> results(output_size());
				std::vector<scalar> scratch(scratch_size());
				encode_input(inputs.data(), encoded.data());
				forward(encoded.data(), results.data(), scratch.data());
				outputs.resize(output_size());
				decode_output(results.data(), outputs.data());
				if (softmax_output)
				{
					helper::softmax(outputs.data(), outputs.size(), outputs.data());
				}
				return outputs;
			}

		private:
			std::vector<layer> layers;
			size_t widest = 0;
			bool softmax_output = false;
	};

	// Inference in a chosen floating format
	using fp32_model = float_model<float_format::fp32>;
	using fp16_model = float_model<float_format::fp16>;
	using bf16_model = float_model<float_format::bf16>;
}

#endif
