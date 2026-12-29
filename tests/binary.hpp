#ifndef BINARY_HPP
#define BINARY_HPP

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include "harness.hpp"
#include "../neutron.hpp"

/*
	Test side readers and writers, written against the documented format in docs/BINARY.md rather
	than against the library, so the expectations never come from the code under test.
*/
namespace binary
{
	using testman::context;
	using testman::temp_file;

	// ---------- v3 helpers, parsed straight from the spec ----------

	inline std::vector<uint8_t> read_file(const char *path)
	{
		std::ifstream file(path, std::ios::binary | std::ios::ate);
		if (!file.is_open())
		{
			return {};
		}
		const size_t size = static_cast<size_t>(file.tellg());
		std::vector<uint8_t> bytes(size);
		file.seekg(0, std::ios::beg);
		file.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(size));
		return bytes;
	}

	inline void write_file(const char *path, const std::vector<uint8_t> &bytes)
	{
		std::ofstream file(path, std::ios::binary | std::ios::trunc);
		file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	}

	inline uint16_t le16(const std::vector<uint8_t> &b, size_t o) { return static_cast<uint16_t>(b[o] | (static_cast<uint16_t>(b[o + 1]) << 8)); }
	inline uint32_t le32(const std::vector<uint8_t> &b, size_t o) { return static_cast<uint32_t>(b[o]) | (static_cast<uint32_t>(b[o + 1]) << 8) | (static_cast<uint32_t>(b[o + 2]) << 16) | (static_cast<uint32_t>(b[o + 3]) << 24); }
	inline uint64_t le64(const std::vector<uint8_t> &b, size_t o) { return static_cast<uint64_t>(le32(b, o)) | (static_cast<uint64_t>(le32(b, o + 4)) << 32); }
	inline float lef32(const std::vector<uint8_t> &b, size_t o) { uint32_t bits = le32(b, o); float f = 0.0f; std::memcpy(&f, &bits, 4); return f; }

	struct v3_header
	{
		uint32_t magic = 0;
		uint32_t version = 0;
		uint16_t header_size = 0;
		uint16_t flags = 0;
		uint8_t checksum = 0;
		uint8_t ecc_scheme = 0;
		uint8_t ecc_strength = 0;
		uint8_t reserved = 0;
		uint64_t file_size = 0;
		uint64_t map_offset = 0;
		uint32_t map_count = 0;
		uint32_t map_crc32 = 0;
		uint64_t meta_offset = 0;
		uint32_t meta_size = 0;
		uint32_t header_crc32 = 0;
		uint64_t ecc_offset = 0;
	};

	inline v3_header read_v3_header(const std::vector<uint8_t> &b)
	{
		v3_header h;
		if (b.size() < 64)
		{
			return h;
		}
		h.magic = le32(b, 0);
		h.version = le32(b, 4);
		h.header_size = le16(b, 8);
		h.flags = le16(b, 10);
		h.checksum = b[12];
		h.ecc_scheme = b[13];
		h.ecc_strength = b[14];
		h.reserved = b[15];
		h.file_size = le64(b, 16);
		h.map_offset = le64(b, 24);
		h.map_count = le32(b, 32);
		h.map_crc32 = le32(b, 36);
		h.meta_offset = le64(b, 40);
		h.meta_size = le32(b, 48);
		h.header_crc32 = le32(b, 52);
		h.ecc_offset = le64(b, 56);
		return h;
	}

	struct v3_entry
	{
		uint16_t layer = 0;
		uint8_t role = 0;
		uint8_t type = 0;
		uint64_t elements = 0;
		uint64_t offset = 0;
		uint64_t size = 0;
		uint32_t crc = 0;
		float scale = 1.0f;
		int32_t zero_point = 0;
		uint32_t quant_group = 0;
		uint32_t reserved = 0;
	};

	inline v3_entry read_v3_entry(const std::vector<uint8_t> &b, size_t at)
	{
		v3_entry e;
		e.layer = le16(b, at + 0);
		e.role = b[at + 2];
		e.type = b[at + 3];
		e.elements = le64(b, at + 4);
		e.offset = le64(b, at + 12);
		e.size = le64(b, at + 20);
		e.crc = le32(b, at + 28);
		e.scale = lef32(b, at + 32);
		e.zero_point = static_cast<int32_t>(le32(b, at + 36));
		e.quant_group = le32(b, at + 40);
		e.reserved = le32(b, at + 44);
		return e;
	}

	inline std::vector<v3_entry> read_v3_map(const std::vector<uint8_t> &b)
	{
		v3_header h = read_v3_header(b);
		std::vector<v3_entry> entries;
		for (uint32_t i = 0; i < h.map_count; i++)
		{
			entries.push_back(read_v3_entry(b, static_cast<size_t>(h.map_offset) + i * 48));
		}
		return entries;
	}

	// Finds one metadata record by tag, copying its payload out
	inline bool find_v3_metadata(const std::vector<uint8_t> &b, const v3_header &h, uint16_t tag, std::vector<uint8_t> &payload)
	{
		if (h.meta_size == 0)
		{
			return false;
		}
		size_t offset = static_cast<size_t>(h.meta_offset);
		const size_t end = offset + h.meta_size;
		while (offset + 8 <= end)
		{
			const uint16_t found = le16(b, offset);
			const uint32_t length = le32(b, offset + 4);
			const size_t padded = (static_cast<size_t>(length) + 3) & ~static_cast<size_t>(3);
			if (found == tag)
			{
				payload.assign(b.begin() + static_cast<std::ptrdiff_t>(offset + 8), b.begin() + static_cast<std::ptrdiff_t>(offset + 8 + length));
				return true;
			}
			offset += 8 + padded;
		}
		return false;
	}

	// Reads an fp32 tensor block as floats
	inline std::vector<float> v3_floats(const std::vector<uint8_t> &b, const v3_entry &e)
	{
		std::vector<float> out(static_cast<size_t>(e.elements));
		for (size_t i = 0; i < out.size(); i++)
		{
			out[i] = lef32(b, static_cast<size_t>(e.offset) + i * 4);
		}
		return out;
	}

	inline bool crc32_known()
	{
		context test("binary: crc32_known");

		const char *digits = "123456789";
		test.expect(neutron::binary::crc32(reinterpret_cast<const uint8_t *>(digits), 9) == 0xCBF43926u, "the standard CRC-32 check value is wrong");
		test.expect(neutron::binary::crc32(nullptr, 0) == 0u, "the CRC of nothing is not zero");

		// Feeding a CRC back in as the seed must chain exactly like one pass over both parts
		const uint8_t both[] = {1, 2, 3, 4, 5, 6};
		const uint32_t chained = neutron::binary::crc32(both + 4, 2, neutron::binary::crc32(both, 4));
		test.expect(neutron::binary::crc32(both, 6) == chained, "a chained CRC does not match one pass over the data");

		return test.passed();
	}

	inline bool dtypes()
	{
		context test("binary: dtypes");
		using neutron::binary::dtype;

		// fp16 and bf16 known bit patterns
		test.expect(neutron::binary::fp16_encode(1.0f) == 0x3C00, "fp16 of 1.0 is not 0x3C00");
		test.expect(neutron::binary::fp16_encode(-2.0f) == 0xC000, "fp16 of -2.0 is not 0xC000");
		test.expect(neutron::binary::fp16_encode(0.5f) == 0x3800, "fp16 of 0.5 is not 0x3800");
		test.expect(neutron::binary::fp16_encode(65504.0f) == 0x7BFF, "fp16 of 65504 is not 0x7BFF");
		test.expect(neutron::binary::fp16_encode(65520.0f) == 0x7C00, "fp16 of 65520 did not overflow to infinity");
		test.expect(neutron::binary::fp16_encode(5.9604645e-8f) == 0x0001, "the smallest fp16 subnormal is not 0x0001");
		test.expect_near(neutron::binary::fp16_decode(0x3C00), 1.0f, 0.0f, "fp16 decode of 0x3C00 is not 1.0");
		test.expect_near(neutron::binary::fp16_decode(0x7BFF), 65504.0f, 0.0f, "fp16 decode of 0x7BFF is not 65504");
		test.expect_near(neutron::binary::fp16_decode(0x0001), 5.9604645e-8f, 1e-12f, "fp16 decode of the smallest subnormal is wrong");
		test.expect(neutron::binary::fp16_encode(0.0f) == 0x0000 && neutron::binary::fp16_encode(-0.0f) == 0x8000, "fp16 zero lost its sign");
		test.expect(neutron::binary::bf16_encode(1.0f) == 0x3F80, "bf16 of 1.0 is not 0x3F80");
		test.expect(neutron::binary::bf16_encode(-2.0f) == 0xC000, "bf16 of -2.0 is not 0xC000");
		test.expect_near(neutron::binary::bf16_decode(neutron::binary::bf16_encode(3.14159f)), 3.140625f, 1e-3f, "bf16 roundtrip is wrong");

		// fp32 and fp16 roundtrips through the tensor codec
		const std::vector<float> exact = {0.0f, 1.0f, -2.5f, 0.125f, 100.0f, -0.0625f};
		{
			std::vector<uint8_t> packed; float scale = 0.0f; int32_t zero_point = 0; std::vector<float> back;
			neutron::binary::encode_floats(dtype::fp32, exact, packed, scale, zero_point);
			test.expect(packed.size() == exact.size() * 4, "fp32 packing is not 4 bytes per value");
			neutron::binary::decode_floats(dtype::fp32, packed.data(), exact.size(), scale, zero_point, back);
			test.expect(back == exact, "fp32 roundtrip is not exact");
		}
		{
			std::vector<uint8_t> packed; float scale = 0.0f; int32_t zero_point = 0; std::vector<float> back;
			neutron::binary::encode_floats(dtype::fp16, exact, packed, scale, zero_point);
			test.expect(packed.size() == exact.size() * 2, "fp16 packing is not 2 bytes per value");
			neutron::binary::decode_floats(dtype::fp16, packed.data(), exact.size(), scale, zero_point, back);
			for (size_t i = 0; i < exact.size(); i++)
			{
				test.expect_near(back[i], exact[i], 0.001f, "an fp16 roundtrip value is wrong");
			}
		}

		// Quantised formats: within half a step of the value range
		const std::vector<float> values = {1.0f, -1.0f, 0.5f, -0.25f, 0.0f, 0.75f};
		const struct
		{
			dtype type;
			float tolerance;
		} quantised[] = {
			{dtype::int8, 0.01f},
			{dtype::uint8, 0.01f},
			{dtype::int4, 0.08f},
			{dtype::uint4, 0.08f},
			{dtype::int16, 0.0001f},
		};
		for (const auto &test_case : quantised)
		{
			std::vector<uint8_t> packed; float scale = 0.0f; int32_t zero_point = 0; std::vector<float> back;
			neutron::binary::encode_floats(test_case.type, values, packed, scale, zero_point);
			neutron::binary::decode_floats(test_case.type, packed.data(), values.size(), scale, zero_point, back);

			bool ok = back.size() == values.size();
			for (size_t i = 0; i < values.size() && ok; i++)
			{
				ok = std::abs(back[i] - values[i]) <= test_case.tolerance;
			}
			test.expect(ok, "a quantised roundtrip is outside its tolerance");
			test.expect(scale > 0.0f, "a quantised tensor came back with a zero scale");
		}

		// A constant tensor must come back exactly: it sits on an extreme code
		const float constant_values[] = {0.71f, -3.25f, 0.0f, 5.0f};
		for (float constant : constant_values)
		{
			const std::vector<float> input(4, constant);
			const dtype types[] = {dtype::int8, dtype::uint8, dtype::int4, dtype::uint4, dtype::int16};
			for (dtype type : types)
			{
				std::vector<uint8_t> packed;
				float scale = 0.0f;
				int32_t zero_point = 0;
				std::vector<float> back;
				neutron::binary::encode_floats(type, input, packed, scale, zero_point);
				neutron::binary::decode_floats(type, packed.data(), input.size(), scale, zero_point, back);
				const bool unsigned_type = type == dtype::uint8 || type == dtype::uint4;
				const float expected = (constant < 0.0f && unsigned_type) ? 0.0f : constant;
				test.expect_near(back[0], expected, 1e-4f, "a constant tensor was not quantised exactly");
				test.expect(std::isfinite(back[0]), "a constant tensor came back as not-a-number");
			}
		}

		// int4 nibble order: the low nibble holds the even element, and values are two's complement
		{
			const uint8_t byte[1] = {0x21}; // low 1, high 2
			std::vector<float> back;
			neutron::binary::decode_floats(dtype::int4, byte, 2, 1.0f, 0, back);
			test.expect_near(back[0], 1.0f, 0.0f, "the low nibble is not the even element");
			test.expect_near(back[1], 2.0f, 0.0f, "the high nibble is not the odd element");
		}
		{
			const uint8_t byte[1] = {0x0F}; // low 0xF -> -1, high 0 -> 0
			std::vector<float> back;
			neutron::binary::decode_floats(dtype::int4, byte, 2, 1.0f, 0, back);
			test.expect_near(back[0], -1.0f, 0.0f, "int4 is not two's complement");
			test.expect_near(back[1], 0.0f, 0.0f, "the int4 high nibble is wrong");
		}

		// Packed sizes round up to whole bytes
		test.expect(neutron::binary::dtype_packed_bytes(dtype::int4, 5) == 3, "five int4 values do not pack into 3 bytes");
		test.expect(neutron::binary::dtype_packed_bytes(dtype::int4, 6) == 3, "six int4 values do not pack into 3 bytes");
		test.expect(neutron::binary::dtype_packed_bytes(dtype::fp32, 4) == 16, "four fp32 values are not 16 bytes");

		return test.passed();
	}

	inline bool v3_layout()
	{
		context test("binary: v3_layout");
		temp_file file("v3_layout");

		std::vector<neutron::binary::tensor_data> tensors(2);
		tensors[0].layer = 0;
		tensors[0].role = 0; // weights
		tensors[0].type = neutron::binary::dtype::fp32;
		tensors[0].values = {1.0f, 2.0f, 3.0f};
		tensors[1].layer = 0;
		tensors[1].role = 1; // biases
		tensors[1].type = neutron::binary::dtype::fp32;
		tensors[1].values = {0.5f, -0.5f};

		const std::vector<neutron::binary::layer_info> layers = {{3, 2, 0}};
		neutron::binary::model_info info;
		info.name = "layout";
		const std::vector<uint8_t> metadata = neutron::binary::build_metadata(3, layers, info);

		neutron::binary::save_options options;
		if (!test.expect(neutron::binary::write_image(file.name(), tensors, metadata, options), "write_image failed"))
		{
			return test.passed();
		}

		const std::vector<uint8_t> bytes = read_file(file.name());
		const v3_header h = read_v3_header(bytes);

		test.expect(h.magic == 0x3355454Eu, "the magic is not NEU3");
		test.expect(h.version == 300, "the version is not 300");
		test.expect(h.header_size == 64, "header_size is not 64");
		test.expect(h.flags == 1, "flags is not the little endian bit");
		test.expect(h.checksum == 1, "the checksum algo is not CRC-32");
		test.expect(h.ecc_scheme == 0 && h.ecc_strength == 0 && h.ecc_offset == 0, "an ecc free file still claims ecc");
		test.expect(h.file_size == bytes.size(), "file_size does not match the file");
		test.expect(h.map_offset == 64, "the map does not start right after the header");
		test.expect(h.map_count == 2, "map_count is not 2");
		test.expect(h.meta_offset == 64 + 2 * 48, "the metadata is not directly after the map");
		test.expect(h.meta_size == metadata.size(), "meta_size is not the metadata size");

		const std::vector<v3_entry> entries = read_v3_map(bytes);
		if (!test.expect(entries.size() == 2, "the map did not parse two entries"))
		{
			return test.passed();
		}
		test.expect(entries[0].layer == 0 && entries[0].role == 0, "entry 0 is not layer 0's weights");
		test.expect(entries[1].layer == 0 && entries[1].role == 1, "entry 1 is not layer 0's biases");
		test.expect(entries[0].type == 0 && entries[1].type == 0, "the entries are not fp32");
		test.expect(entries[0].elements == 3 && entries[1].elements == 2, "the element counts are wrong");
		test.expect(entries[0].offset % 4 == 0 && entries[1].offset % 4 == 0, "tensor data is not 4 byte aligned");
		test.expect(entries[0].size == 12 && entries[1].size == 8, "the stored sizes are wrong");
		test.expect(entries[0].offset >= h.meta_offset + h.meta_size, "the first tensor overlaps the directory");
		test.expect(v3_floats(bytes, entries[0]) == tensors[0].values, "the weights floats are wrong");
		test.expect(v3_floats(bytes, entries[1]) == tensors[1].values, "the biases floats are wrong");

		// The metadata records: input size, layer table, name
		std::vector<uint8_t> payload;
		test.expect(find_v3_metadata(bytes, h, 1, payload) && payload.size() == 4 && le32(payload, 0) == 3, "the input size record is wrong");
		test.expect(find_v3_metadata(bytes, h, 2, payload) && payload.size() == 16, "the layer table record is the wrong size");
		if (payload.size() == 16)
		{
			test.expect(le32(payload, 0) == 1, "the layer count is wrong");
			test.expect(le32(payload, 4) == 3 && le32(payload, 8) == 2 && le32(payload, 12) == 0, "the layer dimensions or activation are wrong");
		}
		test.expect(find_v3_metadata(bytes, h, 3, payload) && std::string(payload.begin(), payload.end()) == "layout", "the name record is wrong");
		test.expect(!find_v3_metadata(bytes, h, 4, payload), "a description record exists when none was set");

		return test.passed();
	}

	inline bool v3_roundtrip()
	{
		context test("binary: v3_roundtrip");
		using neutron::binary::dtype;

		const std::vector<float> values = {1.5f, -0.5f, 0.25f, -1.25f, 0.0f};
		const struct
		{
			dtype type;
			float tolerance;
		} cases[] = {
			{dtype::fp32, 0.0f},
			{dtype::fp16, 0.001f},
			{dtype::bf16, 0.02f},
			{dtype::int8, 0.02f},
			{dtype::uint8, 0.02f},
			{dtype::int4, 0.2f},
			{dtype::uint4, 0.2f},
			{dtype::int16, 0.0002f},
		};

		for (const auto &test_case : cases)
		{
			temp_file file("v3_roundtrip");
			std::vector<neutron::binary::tensor_data> tensors(1);
			tensors[0].layer = 0;
			tensors[0].role = 0;
			tensors[0].type = test_case.type;
			tensors[0].values = values;

			neutron::binary::save_options options;
			if (!test.expect(neutron::binary::write_image(file.name(), tensors, {}, options), "write_image failed"))
			{
				continue;
			}

			neutron::binary::image view;
			bool loaded = view.load(file.name());
			if (!test.expect(loaded && view.verify(), "the written image did not load and verify"))
			{
				continue;
			}
			test.expect(view.head.meta_size == 0 && view.head.meta_offset == 0, "a file without metadata claims some");

			neutron::binary::tensor_entry entry;
			if (!test.expect(view.find(0, 0, entry) && entry.type == static_cast<uint8_t>(test_case.type), "the tensor does not have the requested dtype"))
			{
				continue;
			}

			std::vector<float> back;
			if (!test.expect(view.tensor_to_floats(entry, back), "the tensor failed to decode"))
			{
				continue;
			}

			bool ok = back.size() == values.size();
			for (size_t i = 0; i < values.size() && ok; i++)
			{
				ok = std::abs(back[i] - values[i]) <= test_case.tolerance;
			}
			test.expect(ok, "a tensor did not survive the roundtrip within tolerance");
		}

		return test.passed();
	}

	inline bool v3_alignment()
	{
		context test("binary: v3_alignment");
		temp_file file("v3_alignment");

		// Five int4 values are three bytes of payload, padded out to the next 4 byte boundary
		std::vector<neutron::binary::tensor_data> tensors(2);
		tensors[0].layer = 0;
		tensors[0].role = 0;
		tensors[0].type = neutron::binary::dtype::int4;
		tensors[0].values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
		tensors[1].layer = 0;
		tensors[1].role = 1;
		tensors[1].type = neutron::binary::dtype::fp32;
		tensors[1].values = {1.0f};

		neutron::binary::save_options options;
		test.expect(neutron::binary::write_image(file.name(), tensors, {}, options), "write_image failed for the padded tensors");

		const std::vector<uint8_t> bytes = read_file(file.name());
		const std::vector<v3_entry> entries = read_v3_map(bytes);
		if (!test.expect(entries.size() == 2, "the map did not parse two entries"))
		{
			return test.passed();
		}

		test.expect(entries[0].elements == 5, "the int4 tensor lost elements");
		test.expect(entries[0].size == 4, "five int4 values were not padded to 4 bytes");
		test.expect(entries[1].offset % 4 == 0, "the second tensor is not aligned after the padded one");
		test.expect(entries[1].offset == entries[0].offset + entries[0].size, "the second tensor does not start right after the first");

		// Padding bytes must be zero so the file is deterministic
		for (uint64_t i = entries[0].offset + 3; i < entries[0].offset + entries[0].size; i++)
		{
			test.expect(bytes[static_cast<size_t>(i)] == 0, "alignment padding is not zero");
		}

		return test.passed();
	}

	// Builds a small but complete image with metadata, used by the corruption tests
	inline std::vector<uint8_t> make_test_image(const char *path, const neutron::binary::save_options &options)
	{
		std::vector<neutron::binary::tensor_data> tensors(2);
		tensors[0].layer = 0;
		tensors[0].role = 0;
		tensors[0].type = neutron::binary::dtype::fp32;
		tensors[0].values = {1.0f, 2.0f, 3.0f, 4.0f};
		tensors[1].layer = 0;
		tensors[1].role = 1;
		tensors[1].type = neutron::binary::dtype::fp32;
		tensors[1].values = {0.5f, -0.5f};

		neutron::binary::save_options filled = options;
		filled.info.name = "checksums";
		const std::vector<uint8_t> metadata = neutron::binary::build_metadata(4, {{4, 2, 0}}, filled.info);
		neutron::binary::write_image(path, tensors, metadata, filled);
		return read_file(path);
	}

	inline bool v3_checksums()
	{
		context test("binary: v3_checksums");
		temp_file file("v3_checksums");
		neutron::binary::save_options options;

		const std::vector<uint8_t> good = make_test_image(file.name(), options);
		const v3_header h = read_v3_header(good);
		const std::vector<v3_entry> entries = read_v3_map(good);
		if (!test.expect(entries.size() == 2, "the map did not parse two entries"))
		{
			return test.passed();
		}

		{
			neutron::binary::image v;
			bool loaded = v.load(file.name());
			test.expect(loaded && v.verify(), "the clean image does not verify");
		}

		// A flipped byte in the header breaks the header checksum, and the size, map and ecc fields are covered too
		const size_t header_offsets[] = {0, 4, 16, 24, 32, 40, 52, 56};
		for (size_t offset : header_offsets)
		{
			std::vector<uint8_t> bad = good;
			bad[offset] ^= 0x01;
			write_file(file.name(), bad);
			neutron::binary::image v;
			test.expect(!v.load(file.name()), "a flipped header byte was accepted");
		}

		// A flipped byte in the directory leaves the header intact but fails the map checksum
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.meta_offset + h.meta_size - 1)] ^= 0x01; // metadata padding
			write_file(file.name(), bad);
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			test.expect(loaded && !v.verify_directory() && !v.verify(), "a flipped directory byte was not caught");
		}

		// A flipped checksum field in an entry fails the directory checksum
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.map_offset) + 28] ^= 0x01; // entry 0's crc32
			write_file(file.name(), bad);
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			test.expect(loaded && !v.verify_directory(), "a flipped entry checksum was not caught");
		}

		// A flipped byte in a tensor only fails that tensor
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(entries[0].offset) + 1] ^= 0x40;
			write_file(file.name(), bad);
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			test.expect(loaded, "a flipped payload byte stopped the file loading");

			neutron::binary::tensor_entry corrupted;
			neutron::binary::tensor_entry intact;
			test.expect(v.find(0, 0, corrupted) && v.find(0, 1, intact), "the tensors could not be found after corruption");
			test.expect(!v.verify_tensor(corrupted), "the corrupted tensor still passed its checksum");
			test.expect(v.verify_tensor(intact), "the intact tensor failed its checksum");
			test.expect(!v.verify(), "the image verified with a corrupted tensor");
			std::vector<float> out;
			test.expect(!v.tensor_to_floats(corrupted, out), "a corrupted tensor was decoded anyway");
		}

		// Truncation and trailing garbage are caught by the file size
		{
			std::vector<uint8_t> shorter(good.begin(), good.end() - 4);
			write_file(file.name(), shorter);
			neutron::binary::image v;
			test.expect(!v.load(file.name()), "a truncated file was accepted");
		}
		{
			std::vector<uint8_t> longer = good;
			longer.push_back(0);
			write_file(file.name(), longer);
			neutron::binary::image v;
			test.expect(!v.load(file.name()), "a file with a trailing byte was accepted");
		}

		return test.passed();
	}

	inline bool v3_no_checksums()
	{
		context test("binary: v3_no_checksums");
		temp_file file("v3_no_checksums");

		neutron::binary::save_options options;
		options.checksums = false;
		std::vector<uint8_t> bytes = make_test_image(file.name(), options);
		const v3_header h = read_v3_header(bytes);
		const std::vector<v3_entry> entries = read_v3_map(bytes);

		test.expect(h.checksum == 0 && h.header_crc32 == 0 && h.map_crc32 == 0, "the checksum fields are not zero when checksums are off");
		for (const v3_entry &entry : entries)
		{
			test.expect(entry.crc == 0, "a tensor checksum is not zero when checksums are off");
		}

		// With no checksum a flipped payload byte is not detected, by design
		std::vector<uint8_t> bad = bytes;
		bad[static_cast<size_t>(entries[0].offset) + 1] ^= 0x40;
		write_file(file.name(), bad);
		neutron::binary::image v;
		const bool loaded = v.load(file.name());
		test.expect(loaded && v.verify(), "a checksum free image was refused");

		// The structure is still validated
		std::vector<uint8_t> broken = bytes;
		broken[0] ^= 0xFF;
		write_file(file.name(), broken);
		neutron::binary::image w;
		test.expect(!w.load(file.name()), "a bad magic was accepted with checksums off");

		return test.passed();
	}

	inline bool v3_ecc()
	{
		context test("binary: v3_ecc");
		using neutron::binary::dtype;
		temp_file file("v3_ecc");

		// Large enough that the parity is spread over several interleaved codewords
		neutron::binary::save_options options;
		options.ecc_strength = 16;
		std::vector<neutron::binary::tensor_data> tensors(1);
		tensors[0].layer = 0;
		tensors[0].role = 0;
		tensors[0].type = dtype::fp32;
		for (int i = 0; i < 2048; i++)
		{
			tensors[0].values.push_back(static_cast<float>(i) * 0.5f - 100.0f);
		}
		const std::vector<uint8_t> metadata = neutron::binary::build_metadata(2048, {{2048, 1, 0}}, neutron::binary::model_info{});
		test.expect(neutron::binary::write_image(file.name(), tensors, metadata, options), "write_image with ecc failed");

		const std::vector<uint8_t> good = read_file(file.name());
		const v3_header h = read_v3_header(good);
		const v3_entry entry = read_v3_map(good)[0];
		const uint64_t k = 255 - 16;
		const uint64_t codewords = (h.ecc_offset + k - 1) / k;

		test.expect(h.ecc_scheme == 1 && h.ecc_strength == 16, "the ecc header fields are wrong");
		test.expect(h.ecc_offset > 0 && h.ecc_offset < good.size(), "ecc_offset is out of range");
		test.expect(good.size() - h.ecc_offset == codewords * 16, "the parity section is the wrong size");
		test.expect(codewords > 1, "the test image is too small to interleave");

		{
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			test.expect(loaded && v.verify(), "the ecc image does not verify");
		}

		// A corrupted parity byte leaves the checksums intact but must fail verification and repair
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.ecc_offset)] ^= 0xA5;
			write_file(file.name(), bad);
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			test.expect(loaded && !v.verify(), "a corrupted parity byte still verified");
			neutron::binary::tensor_entry tensor;
			test.expect(v.verify_directory() && v.entry_at(0, tensor) && v.verify_tensor(tensor), "a parity-only error broke the data checksums");
			std::vector<uint8_t> fixed;
			uint32_t corrected = 0;
			const bool repaired = v.repair(fixed, corrected);
			test.expect(repaired && corrected == 1, "repair did not correct one parity byte");
			test.expect(fixed == good, "repair did not restore the parity byte");

			uint32_t again = 0;
			test.expect(neutron::binary::repair_bytes(fixed, again) && again == 0, "repairing a repaired image changed bytes");
			test.expect(fixed == good, "the second repair changed the image");

			neutron::binary::image check;
			test.expect(check.parse(fixed.data(), fixed.size()) && check.verify(), "the repaired image does not verify");
		}

		// Strength 16 repairs up to eight parity bytes in one codeword too
		{
			std::vector<uint8_t> bad = good;
			for (uint64_t i = 0; i < 8; i++)
			{
				bad[static_cast<size_t>(h.ecc_offset + i)] ^= 0x5A;
			}
			write_file(file.name(), bad);
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			test.expect(loaded && !v.verify(), "eight corrupted parity bytes still verified");
			std::vector<uint8_t> fixed;
			uint32_t corrected = 0;
			const bool repaired = v.repair(fixed, corrected);
			test.expect(repaired && corrected == 8, "repair did not correct eight parity bytes in one codeword");
			test.expect(fixed == good, "repair did not restore the corrupted parity bytes");
		}

		// Eight errors inside one codeword is exactly what strength 16 can repair
		{
			std::vector<uint8_t> bad = good;
			for (uint64_t i = 0; i < 8; i++)
			{
				bad[static_cast<size_t>(entry.offset + i * codewords)] ^= 0xA5;
			}
			write_file(file.name(), bad);
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			test.expect(loaded && !v.verify(), "the corrupted image still verified");
			std::vector<uint8_t> fixed;
			uint32_t corrected = 0;
			const bool repaired = v.repair(fixed, corrected);
			test.expect(repaired && corrected == 8, "repair did not correct eight bytes in one codeword");
			test.expect(fixed == good, "repair did not restore the original bytes");
		}

		// A contiguous burst as long as the amount of codewords hits each codeword once
		{
			std::vector<uint8_t> bad = good;
			for (uint64_t i = 0; i < codewords; i++)
			{
				bad[static_cast<size_t>(entry.offset + i)] ^= 0x3C;
			}
			write_file(file.name(), bad);
			neutron::binary::image v;
			const bool loaded = v.load(file.name());
			std::vector<uint8_t> fixed;
			uint32_t corrected = 0;
			test.expect(loaded && v.repair(fixed, corrected), "repair refused a burst of one error per codeword");
			test.expect(fixed == good, "the burst was not restored");
		}

		// Nine errors in one codeword is past the limit and must be refused
		{
			std::vector<uint8_t> bad = good;
			for (uint64_t i = 0; i < 9; i++)
			{
				bad[static_cast<size_t>(entry.offset + i * codewords)] ^= 0xA5;
			}
			uint32_t corrected = 0;
			test.expect(!neutron::binary::repair_bytes(bad, corrected), "repair accepted nine errors in one codeword");
		}

		// A corrupted header byte is repairable even though the header no longer parses
		{
			std::vector<uint8_t> bad = good;
			bad[20] ^= 0xFF; // inside file_size
			write_file(file.name(), bad);
			neutron::binary::image v;
			test.expect(!v.load(file.name()), "a corrupted header byte still parsed");
			uint32_t corrected = 0;
			test.expect(neutron::binary::repair_bytes(bad, corrected) && bad == good && corrected == 1, "the corrupted header was not restored");
		}

		// Without ecc there is nothing to repair with
		{
			temp_file plain("v3_ecc_none");
			neutron::binary::save_options no_ecc;
			std::vector<uint8_t> bytes = make_test_image(plain.name(), no_ecc);
			uint32_t corrected = 0;
			test.expect(!neutron::binary::repair_bytes(bytes, corrected), "repair worked on a file without ecc");
		}

		return test.passed();
	}

	inline bool v3_validation()
	{
		context test("binary: v3_validation");
		temp_file file("v3_validation");

		// Checksums off so the structural checks are what is being tested
		neutron::binary::save_options options;
		options.checksums = false;
		const std::vector<uint8_t> good = make_test_image(file.name(), options);
		const v3_header h = read_v3_header(good);

		auto rejects = [&](const std::vector<uint8_t> &bytes, const char *what)
		{
			write_file(file.name(), bytes);
			neutron::binary::image v;
			test.expect(!v.load(file.name()), what);
		};

		rejects({}, "an empty file was accepted");
		rejects(std::vector<uint8_t>(good.begin(), good.begin() + 32), "a truncated header was accepted");
		rejects(std::vector<uint8_t>(good.begin(), good.end() - 4), "a truncated file was accepted");

		{
			std::vector<uint8_t> bad = good;
			bad[0] = 'X';
			rejects(bad, "a bad magic was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[4] = 200; // version 200, a v2 file
			rejects(bad, "an unsupported version was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[8] = 32; // header_size smaller than the fixed header
			bad[9] = 0;
			rejects(bad, "a too small header_size was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[10] = 2; // a flag other than little endian
			rejects(bad, "an unknown flag was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[12] = 9; // unknown checksum algorithm
			rejects(bad, "an unknown checksum algorithm was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[13] = 7; // unknown ecc scheme
			rejects(bad, "an unknown ecc scheme was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[15] = 1; // reserved header byte
			rejects(bad, "a nonzero reserved header byte was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[32] = 0xFF; // map_count far past the file
			bad[33] = 0xFF;
			rejects(bad, "an oversized map_count was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[24] = 32; // map_offset inside the header
			rejects(bad, "a map_offset inside the header was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[40] = static_cast<uint8_t>(h.meta_offset + 8); // metadata detached from the map
			rejects(bad, "a detached metadata offset was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			for (size_t i = 0; i < 8; i++)
			{
				bad[static_cast<size_t>(h.map_offset) + 12 + i] = 0xFF; // entry 0 offset beyond the file
			}
			rejects(bad, "a tensor offset past the end of the file was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.map_offset) + 20] = 2; // 2 bytes for 4 fp32 values
			rejects(bad, "a tensor smaller than its elements was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.map_offset) + 3] = 99; // unknown dtype
			rejects(bad, "an unknown dtype was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.map_offset) + 2] = 9; // unknown role
			rejects(bad, "an unknown tensor role was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.map_offset) + 40] = 1; // quant_group
			rejects(bad, "a nonzero quant group was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[static_cast<size_t>(h.map_offset) + 44] = 1; // entry reserved
			rejects(bad, "a nonzero entry reserved field was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[14] = 16; // ecc strength with no ecc scheme
			rejects(bad, "an ecc strength without an ecc scheme was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[13] = 1; // ecc scheme with an odd strength
			bad[14] = 15;
			rejects(bad, "an odd ecc strength was accepted");
		}
		{
			std::vector<uint8_t> bad = good;
			bad[13] = 1; // ecc scheme with no parity section
			bad[14] = 16;
			rejects(bad, "an ecc scheme without a parity section was accepted");
		}

		return test.passed();
	}

	inline bool v3_fuzz()
	{
		context test("binary: v3_fuzz");
		temp_file file("v3_fuzz");

		neutron::binary::save_options options;
		const std::vector<uint8_t> good = make_test_image(file.name(), options);
		neutron::binary::image original;
		test.expect(original.parse(good.data(), good.size()) && original.verify(), "the base image is not valid");

		uint32_t rng = 0x12345678u;
		auto next = [&rng]()
		{
			rng = rng * 1664525u + 1013904223u;
			return rng;
		};

		// Every byte of the file is covered by a checksum, so a mutated image must never verify.
		// The real point of the loop is that none of these mutations may crash.
		int wrongly_accepted = 0;
		for (int round = 0; round < 300; round++)
		{
			std::vector<uint8_t> bad = good;
			const int flips = 1 + static_cast<int>(next() % 4u);
			for (int f = 0; f < flips; f++)
			{
				bad[next() % bad.size()] ^= static_cast<uint8_t>(1u + (next() % 255u));
			}

			neutron::binary::image v;
			if (v.parse(bad.data(), bad.size()))
			{
				if (v.verify())
				{
					wrongly_accepted++;
				}
				uint32_t corrected = 0;
				neutron::binary::repair_bytes(bad, corrected);
			}
		}
		test.expect(wrongly_accepted == 0, "a mutated image still passed its checksums");

		return test.passed();
	}

	inline bool v3_metadata()
	{
		context test("binary: v3_metadata");

		neutron::binary::model_info info;
		info.name = "xor";
		info.description = "two bit xor";
		info.license = "GPL-3.0";
		info.producer = "neutroncli 1.0.0.0";
		info.created = 1700000000ull;
		info.has_training = true;
		info.training.seed = 36;
		info.training.epochs = 1000;
		info.training.learning_rate = 0.05f;
		info.training.final_loss = 0.0001f;
		info.training.samples = 4;

		const std::vector<uint8_t> meta = neutron::binary::build_metadata(2, {{2, 4, 0}, {4, 1, 1}}, info);

		std::vector<neutron::binary::metadata_record> records;
		if (!test.expect(neutron::binary::metadata_parse(meta.data(), meta.size(), records), "the metadata did not parse"))
		{
			return test.passed();
		}

		auto text_of = [](const neutron::binary::metadata_record &record)
		{
			return std::string(reinterpret_cast<const char *>(record.payload), record.length);
		};

		neutron::binary::metadata_record record;
		test.expect(neutron::binary::metadata_find(records, 3, record) && text_of(record) == "xor", "the name record is wrong");
		test.expect(neutron::binary::metadata_find(records, 4, record) && text_of(record) == "two bit xor", "the description record is wrong");
		test.expect(neutron::binary::metadata_find(records, 5, record) && text_of(record) == "GPL-3.0", "the license record is wrong");
		test.expect(neutron::binary::metadata_find(records, 6, record) && text_of(record) == "neutroncli 1.0.0.0", "the producer record is wrong");
		test.expect(neutron::binary::metadata_find(records, 7, record) && record.length == 8 && neutron::binary::get_u64(record.payload) == 1700000000ull, "the created record is wrong");
		test.expect(neutron::binary::metadata_find(records, 8, record) && record.length == 20, "the training record is wrong");
		if (record.length == 20)
		{
			test.expect(neutron::binary::get_u32(record.payload) == 36 && neutron::binary::get_u32(record.payload + 4) == 1000, "the training seed or epochs are wrong");
			test.expect_near(neutron::binary::get_f32(record.payload + 8), 0.05f, 1e-6f, "the training learning rate is wrong");
			test.expect_near(neutron::binary::get_f32(record.payload + 12), 0.0001f, 1e-6f, "the training final loss is wrong");
			test.expect(neutron::binary::get_u32(record.payload + 16) == 4, "the training sample count is wrong");
		}

		// The architecture records every network file carries
		uint32_t input_size = 0;
		std::vector<neutron::binary::layer_info> layers;
		test.expect(neutron::binary::read_architecture(meta.data(), meta.size(), input_size, layers), "the architecture did not parse");
		test.expect(input_size == 2 && layers.size() == 2, "the architecture is wrong");
		if (layers.size() == 2)
		{
			test.expect(layers[0].input_size == 2 && layers[0].output_size == 4 && layers[0].activation == 0, "layer 0 in the metadata is wrong");
			test.expect(layers[1].input_size == 4 && layers[1].output_size == 1 && layers[1].activation == 1, "layer 1 in the metadata is wrong");
		}

		// Unknown tags are skipped; duplicate and ragged records are refused
		std::vector<uint8_t> extra;
		const uint8_t unknown[3] = {1, 2, 3};
		neutron::binary::metadata_add(extra, 99, unknown, 3);
		neutron::binary::metadata_add(extra, 3, "x", 1);
		test.expect(neutron::binary::metadata_parse(extra.data(), extra.size(), records) && records.size() == 2, "an unknown tag was not skipped");

		std::vector<uint8_t> duplicate = extra;
		neutron::binary::metadata_add(duplicate, 3, "y", 1);
		test.expect(!neutron::binary::metadata_parse(duplicate.data(), duplicate.size(), records), "a duplicate tag was accepted");

		std::vector<uint8_t> ragged(extra.begin(), extra.end() - 2);
		test.expect(!neutron::binary::metadata_parse(ragged.data(), ragged.size(), records), "a truncated record was accepted");

		return test.passed();
	}

	inline bool v3_metadata_extended()
	{
		context test("binary: v3_metadata_extended");

		neutron::binary::model_info info;
		info.name = "classifier";
		info.labels = {"cat", "dog", "bird"};
		info.preprocessing = "x / 255";
		info.has_dataset = true;
		info.dataset_crc32 = 0xDEADBEEFu;
		info.dataset_bytes = 123456789ull;
		info.has_calibration = true;
		info.temperature = 1.75f;
		info.bias = {0.0f, -0.25f, 1.5f};

		const std::vector<uint8_t> meta = neutron::binary::build_metadata(3, {{3, 4, 0}, {4, 3, 2}}, info);
		std::vector<neutron::binary::metadata_record> records;
		if (!test.expect(neutron::binary::metadata_parse(meta.data(), meta.size(), records), "the extended metadata did not parse"))
		{
			return test.passed();
		}
		neutron::binary::metadata_record record;
		if (test.expect(neutron::binary::metadata_find(records, 9, record), "the labels record is missing"))
		{
			test.expect(record.length >= 4 && neutron::binary::get_u32(record.payload) == 3, "the labels count is wrong");
			size_t offset = 4;
			const char *expected[] = {"cat", "dog", "bird"};
			for (size_t i = 0; i < 3 && offset + 4 <= record.length; i++)
			{
				const uint32_t length = neutron::binary::get_u32(record.payload + offset);
				offset += 4;
				if (offset + length <= record.length)
				{
					test.expect(std::string(reinterpret_cast<const char *>(record.payload + offset), length) == expected[i], "a label is wrong");
				}
				offset += length;
			}
			test.expect(offset == record.length, "the labels record has trailing bytes");
		}
		if (test.expect(neutron::binary::metadata_find(records, 10, record) && record.length == 8 + 3 * 4, "the calibration record is the wrong size"))
		{
			test.expect_near(neutron::binary::get_f32(record.payload), 1.75f, 1e-6f, "the calibration temperature is wrong");
			test.expect(neutron::binary::get_u32(record.payload + 4) == 3, "the calibration bias count is wrong");
			test.expect_near(neutron::binary::get_f32(record.payload + 8), 0.0f, 0.0f, "bias 0 is wrong");
			test.expect_near(neutron::binary::get_f32(record.payload + 12), -0.25f, 1e-6f, "bias 1 is wrong");
			test.expect_near(neutron::binary::get_f32(record.payload + 16), 1.5f, 1e-6f, "bias 2 is wrong");
		}
		test.expect(neutron::binary::metadata_find(records, 11, record) &&
						std::string(reinterpret_cast<const char *>(record.payload), record.length) == "x / 255",
					"the preprocessing record is wrong");
		test.expect(neutron::binary::metadata_find(records, 12, record) && record.length == 12 &&
						neutron::binary::get_u32(record.payload) == 0xDEADBEEFu && neutron::binary::get_u64(record.payload + 4) == 123456789ull,
					"the dataset record is wrong");

		// A plain model_info does not write any of the optional extended tags
		const std::vector<uint8_t> plain = neutron::binary::build_metadata(2, {{2, 1, 0}}, neutron::binary::model_info{});
		std::vector<neutron::binary::metadata_record> plain_records;
		test.expect(neutron::binary::metadata_parse(plain.data(), plain.size(), plain_records), "the plain metadata did not parse");
		for (const neutron::binary::metadata_record &entry : plain_records)
		{
			test.expect(entry.tag < 9, "a plain model wrote an optional metadata tag");
		}

		// Through a real file: save, read_model_info roundtrip
		{
			temp_file file("metadata_extended");
			neutron::network net({3, 4, 3}, 5u);
			net.layers.back().activation = neutron::helper::activation_type::softmax;
			neutron::binary::save_options options;
			options.info = info;
			net.save_network(file.name(), options);

			neutron::binary::model_info loaded;
			if (test.expect(neutron::binary::read_model_info(file.name(), loaded), "read_model_info failed on the extended file"))
			{
				test.expect(loaded.labels == info.labels, "the labels did not survive the roundtrip");
				test.expect(loaded.preprocessing == info.preprocessing, "the preprocessing did not survive the roundtrip");
				test.expect(loaded.has_dataset && loaded.dataset_crc32 == info.dataset_crc32 && loaded.dataset_bytes == info.dataset_bytes, "the dataset fingerprint did not survive the roundtrip");
				test.expect(loaded.has_calibration && std::fabs(loaded.temperature - info.temperature) < 1e-6f && loaded.bias.size() == 3, "the calibration did not survive the roundtrip");
			}
		}

		// Temperature without biases is valid too; invalid calibration is not written
		{
			temp_file file("metadata_temperature");
			neutron::network net({2, 1});
			neutron::binary::save_options options;
			options.info.has_training = true;
			options.info.training.epochs = 5;
			options.info.has_calibration = true;
			options.info.temperature = 2.5f;
			net.save_network(file.name(), options);
			neutron::binary::model_info loaded;
			test.expect(neutron::binary::read_model_info(file.name(), loaded) && loaded.has_calibration &&
							std::fabs(loaded.temperature - 2.5f) < 1e-6f && loaded.bias.empty(),
						"a temperature only calibration did not survive the roundtrip");

			// A reused model_info must not keep metadata from the previous file
			loaded.labels = {"stale"};
			loaded.preprocessing = "stale";
			temp_file plain_file("metadata_plain");
			neutron::network plain_net({2, 1});
			plain_net.save_network(plain_file.name());
			test.expect(neutron::binary::read_model_info(plain_file.name(), loaded) && loaded.labels.empty() &&
							loaded.preprocessing.empty() && !loaded.has_calibration && !loaded.has_training,
						"read_model_info did not clear fields from a reused struct");
		}
		{
			neutron::binary::model_info invalid;
			invalid.has_calibration = true;
			invalid.temperature = 0.0f;
			const std::vector<uint8_t> invalid_meta = neutron::binary::build_metadata(2, {{2, 1, 0}}, invalid);
			std::vector<neutron::binary::metadata_record> invalid_records;
			test.expect(neutron::binary::metadata_parse(invalid_meta.data(), invalid_meta.size(), invalid_records), "the invalid temperature metadata did not parse");
			neutron::binary::metadata_record missing;
			test.expect(!neutron::binary::metadata_find(invalid_records, 10, missing), "a zero calibration temperature was written");

			invalid.temperature = 1.5f;
			invalid.bias = {std::numeric_limits<float>::quiet_NaN()};
			const std::vector<uint8_t> nan_meta = neutron::binary::build_metadata(2, {{2, 1, 0}}, invalid);
			neutron::binary::metadata_parse(nan_meta.data(), nan_meta.size(), invalid_records);
			test.expect(!neutron::binary::metadata_find(invalid_records, 10, missing), "a NaN calibration bias was written");
		}

		return test.passed();
	}

	inline bool binary()
	{
		return testman::run_suite("binary", {
			{"crc32_known", crc32_known},
			{"dtypes", dtypes},
			{"v3_layout", v3_layout},
			{"v3_roundtrip", v3_roundtrip},
			{"v3_alignment", v3_alignment},
			{"v3_checksums", v3_checksums},
			{"v3_no_checksums", v3_no_checksums},
			{"v3_ecc", v3_ecc},
			{"v3_validation", v3_validation},
			{"v3_fuzz", v3_fuzz},
			{"v3_metadata", v3_metadata},
			{"v3_metadata_extended", v3_metadata_extended},
		});
	}
}

#endif
