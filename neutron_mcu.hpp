#ifndef NEUTRON_MCU_HPP
#define NEUTRON_MCU_HPP

/*
	Integer inference for a microcontroller that has no C++ standard library: fixed buffers, no
	heap, and no floating point in the forward pass.

	This is the embedded side of neutron::quantised_model<WeightBits> from neutron.hpp. A model
	is built and checked on a desktop, written out as flash tables by neutroncli export
	(export.hpp), and run here with kernel<WeightBits>::forward(). The tables and the arithmetic
	are the same as the desktop model's, so given the same weights the two agree bit for bit
	(see tests/mcu.hpp, which holds them to it).

	What differs from quantised_model: the tables live in flash and are read through the
	NEUTRON_MCU_READ_* macros below, the layers are a plain array the sketch fills (the header
	neutroncli export writes has a neutron_model_layers() helper for it), and nothing here
	includes a standard library header beyond the C ones, so it compiles under the Arduino AVR
	toolchain (gnu++11) as well as on a desktop, where it is used to test the exporter.

	Tables, as written by neutroncli export:
	  weights      one code per input per output neuron, neuron-major; 4 bit models pack two
	               codes per byte, the even input in the low nibble, rows padded to whole bytes
	  biases       one accumulator sized value per output neuron, already in accumulator units
	  multipliers  one per output neuron: the row's fixed-point requantisation multiplier
	  pre_shifts   one byte per output neuron: the accumulator is rounded and shifted right by it
	  post_shifts  one byte per output neuron: then the product is rounded and shifted right by it
*/

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVR__)
#include <avr/pgmspace.h>
#endif

/*
	How the tables are read. On AVR the tables live in flash and are read with pgm_read_*, using
	near (64 KiB) addresses; on any other target the pointers are ordinary data pointers, which
	is what host tests use. Define these three before including this header to read through some
	other bus or address space (XMEGA's __memx, an external SPI flash, and so on).
*/
#ifndef NEUTRON_MCU_READ_BYTE
#if defined(__AVR__)
#define NEUTRON_MCU_READ_BYTE(address) pgm_read_byte(address)
#define NEUTRON_MCU_READ_WORD(address) pgm_read_word(address)
#define NEUTRON_MCU_READ_DWORD(address) pgm_read_dword(address)
#else
#define NEUTRON_MCU_READ_BYTE(address) neutron::mcu::detail::read_flash<uint8_t>(address)
#define NEUTRON_MCU_READ_WORD(address) neutron::mcu::detail::read_flash<uint16_t>(address)
#define NEUTRON_MCU_READ_DWORD(address) neutron::mcu::detail::read_flash<uint32_t>(address)
#endif
#endif

namespace neutron
{
	namespace mcu
	{
		// One layer's data, each pointer aimed at a table in the layout described above
		struct layer
		{
			const void *weights;
			const void *biases;
			const void *multipliers;
			const void *pre_shifts;
			const void *post_shifts;
			uint16_t input_size;
			uint16_t output_size;
			uint8_t activation; // 0 = relu, 1 = linear: the codes .neu files store except softmax, which exports as logits
		};

		namespace detail
		{
			// The direct reader used everywhere that is not AVR: a bitwise copy, so the table can
			// hold any integer type and the pointer's alignment does not matter
			template <typename T>
			inline T read_flash(const void *address)
			{
				T value;
				memcpy(&value, address, sizeof(T));
				return value;
			}

			inline uint8_t flash_byte(const void *table, uint32_t index)
			{
				return static_cast<uint8_t>(NEUTRON_MCU_READ_BYTE(static_cast<const uint8_t *>(table) + index));
			}
			inline int16_t flash_int16(const void *table, uint32_t index)
			{
				return static_cast<int16_t>(static_cast<uint16_t>(NEUTRON_MCU_READ_WORD(static_cast<const uint8_t *>(table) + index * 2)));
			}
			inline uint16_t flash_uint16(const void *table, uint32_t index)
			{
				return static_cast<uint16_t>(NEUTRON_MCU_READ_WORD(static_cast<const uint8_t *>(table) + index * 2));
			}
			inline int32_t flash_int32(const void *table, uint32_t index)
			{
				return static_cast<int32_t>(static_cast<uint32_t>(NEUTRON_MCU_READ_DWORD(static_cast<const uint8_t *>(table) + index * 4)));
			}
			inline int64_t flash_int64(const void *table, uint32_t index)
			{
				const uint8_t *address = static_cast<const uint8_t *>(table) + static_cast<uint32_t>(index) * 8;
				const uint32_t low = static_cast<uint32_t>(NEUTRON_MCU_READ_DWORD(address));
				const uint32_t high = static_cast<uint32_t>(NEUTRON_MCU_READ_DWORD(address + 4));
				return static_cast<int64_t>((static_cast<uint64_t>(high) << 32) | static_cast<uint64_t>(low));
			}

			// What the 4 and 8 bit models share: int8 codes, an int32 accumulator and a uint16
			// multiplier, the same types quantised_model uses for them
			struct kernel32
			{
				typedef int8_t code_type;
				typedef int32_t accumulator_type;
				typedef uint16_t multiplier_type;
				enum
				{
					activation_max = 127
				};
				static accumulator_type bias(const void *table, uint32_t index) { return flash_int32(table, index); }
				static multiplier_type multiplier(const void *table, uint32_t index) { return flash_uint16(table, index); }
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
			};

			// The forward pass every width shares, the same steps as quantised_model::forward:
			// each row is accumulated, requantised, clamped and passed through the activation, and
			// the layer outputs ping-pong between the two halves of the scratch buffer
			template <typename Kernel>
			inline bool run(const layer *layers, uint8_t layer_count, const typename Kernel::code_type *input, typename Kernel::code_type *output, typename Kernel::code_type *scratch, uint16_t widest)
			{
				if (layers == 0 || layer_count == 0 || input == 0 || output == 0 || scratch == 0 || widest == 0)
				{
					return false;
				}

				typename Kernel::code_type *buffers[2] = {scratch, scratch + widest};
				const typename Kernel::code_type *source = input;
				typename Kernel::code_type *target = buffers[0];
				for (uint8_t i = 0; i < layer_count; i++)
				{
					const layer &current = layers[i];
					if (current.output_size > widest)
					{
						return false;
					}
					for (uint16_t j = 0; j < current.output_size; j++)
					{
						const typename Kernel::accumulator_type accumulator = Kernel::bias(current.biases, j) + Kernel::add_row(current.weights, j, current.input_size, source);
						typename Kernel::accumulator_type value = Kernel::requantise(accumulator, flash_byte(current.pre_shifts, j), Kernel::multiplier(current.multipliers, j), flash_byte(current.post_shifts, j));
						if (value > Kernel::activation_max)
						{
							value = Kernel::activation_max;
						}
						if (value < -Kernel::activation_max)
						{
							value = -Kernel::activation_max;
						}
						if (current.activation == 0 && value < 0)
						{
							value = 0;
						}
						target[j] = static_cast<typename Kernel::code_type>(value);
					}
					source = target;
					target = target == buffers[0] ? buffers[1] : buffers[0];
				}

				for (uint16_t i = 0; i < layers[layer_count - 1].output_size; i++)
				{
					output[i] = source[i];
				}
				return true;
			}
		}

		// The integer model for one weight width, matching quantised_model<WeightBits>:
		// code_type is the activation type and accumulator_type the bias and requantisation width
		template <int WeightBits>
		struct kernel;

		template <>
		struct kernel<4> : detail::kernel32
		{
			static accumulator_type add_row(const void *weights, uint16_t row, uint16_t input_size, const code_type *source)
			{
				// Two codes per byte, the even input in the low nibble, rows padded to whole bytes
				const uint32_t row_bytes = static_cast<uint32_t>(input_size + 1u) / 2u;
				const uint8_t *bytes = static_cast<const uint8_t *>(weights) + static_cast<uint32_t>(row) * row_bytes;
				accumulator_type accumulator = 0;
				uint16_t k = 0;
				for (; k + 1u < input_size; k = static_cast<uint16_t>(k + 2u))
				{
					const uint8_t byte = detail::flash_byte(bytes, k / 2u);
					const accumulator_type low = static_cast<int8_t>(byte << 4) >> 4;
					const accumulator_type high = static_cast<int8_t>(byte) >> 4;
					accumulator += low * static_cast<accumulator_type>(source[k]) + high * static_cast<accumulator_type>(source[k + 1u]);
				}
				if (k < input_size)
				{
					const accumulator_type low = static_cast<int8_t>(detail::flash_byte(bytes, k / 2u) << 4) >> 4;
					accumulator += low * static_cast<accumulator_type>(source[k]);
				}
				return accumulator;
			}
			static bool forward(const layer *layers, uint8_t layer_count, const code_type *input, code_type *output, code_type *scratch, uint16_t widest)
			{
				return detail::run<kernel<4> >(layers, layer_count, input, output, scratch, widest);
			}
			// Copies `count` codes out of a table, for example the exported golden vectors
			static void load_codes(const void *table, uint32_t first, code_type *out, uint16_t count)
			{
				for (uint16_t i = 0; i < count; i++)
				{
					out[i] = static_cast<code_type>(detail::flash_byte(table, static_cast<uint32_t>(first + i)));
				}
			}
		};

		template <>
		struct kernel<8> : detail::kernel32
		{
			static accumulator_type add_row(const void *weights, uint16_t row, uint16_t input_size, const code_type *source)
			{
				const uint32_t offset = static_cast<uint32_t>(row) * input_size;
				accumulator_type accumulator = 0;
				for (uint16_t k = 0; k < input_size; k++)
				{
					accumulator += static_cast<accumulator_type>(static_cast<int8_t>(detail::flash_byte(weights, offset + k))) * static_cast<accumulator_type>(source[k]);
				}
				return accumulator;
			}
			static bool forward(const layer *layers, uint8_t layer_count, const code_type *input, code_type *output, code_type *scratch, uint16_t widest)
			{
				return detail::run<kernel<8> >(layers, layer_count, input, output, scratch, widest);
			}
			static void load_codes(const void *table, uint32_t first, code_type *out, uint16_t count)
			{
				for (uint16_t i = 0; i < count; i++)
				{
					out[i] = static_cast<code_type>(detail::flash_byte(table, static_cast<uint32_t>(first + i)));
				}
			}
		};

		template <>
		struct kernel<16>
		{
			typedef int16_t code_type;
			typedef int64_t accumulator_type;
			typedef int64_t multiplier_type;
			enum
			{
				activation_max = 32767
			};
			static accumulator_type bias(const void *table, uint32_t index) { return detail::flash_int64(table, index); }
			static multiplier_type multiplier(const void *table, uint32_t index) { return detail::flash_int64(table, index); }
			static accumulator_type add_row(const void *weights, uint16_t row, uint16_t input_size, const code_type *source)
			{
				const uint32_t offset = static_cast<uint32_t>(row) * input_size;
				accumulator_type accumulator = 0;
				for (uint16_t k = 0; k < input_size; k++)
				{
					accumulator += static_cast<accumulator_type>(detail::flash_int16(weights, offset + k)) * static_cast<accumulator_type>(source[k]);
				}
				return accumulator;
			}
			static accumulator_type requantise(accumulator_type accumulator, uint8_t pre_shift, multiplier_type multiplier, uint8_t post_shift)
			{
				accumulator_type value = accumulator;
				if (pre_shift > 0)
				{
					value = (value + (static_cast<accumulator_type>(1) << (pre_shift - 1))) >> pre_shift;
				}
				value = value * multiplier;
				if (post_shift > 0)
				{
					value = (value + (static_cast<accumulator_type>(1) << (post_shift - 1))) >> post_shift;
				}
				return value;
			}
			static bool forward(const layer *layers, uint8_t layer_count, const code_type *input, code_type *output, code_type *scratch, uint16_t widest)
			{
				return detail::run<kernel<16> >(layers, layer_count, input, output, scratch, widest);
			}
			static void load_codes(const void *table, uint32_t first, code_type *out, uint16_t count)
			{
				for (uint16_t i = 0; i < count; i++)
				{
					out[i] = detail::flash_int16(table, static_cast<uint32_t>(first + i));
				}
			}
		};
	}
}

#endif
