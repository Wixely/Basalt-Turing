#include "basalt/kernels/nvfp4_repack.hpp"
// Experimental storage for the scale plane only. The E2M1 codes and tensor scale stay in place.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace basalt::kernels::nvfp4p;
// Return the original length for a plane outside this experiment's unsigned E4M3 range.
size_t pack(std::span<Byte> plane) {
    if (plane.size() % group || std::any_of(plane.begin(), plane.end(), [](Byte x) { return x >= wide; }))
        return plane.size();
    size_t end = 0;
    for (size_t pos = 0; pos < plane.size(); pos += group) {
        std::array<Byte, group> row;
        std::memcpy(row.data(), plane.data() + pos, group);
        auto [lo, hi] = std::minmax_element(row.begin(), row.end());
        const Byte tag = *hi - *lo <= 63 ? *lo : wide;
        if (tag == wide) pack_group<7>(row.data(), plane.data() + end, 0);
        else pack_group<6>(row.data(), plane.data() + end, tag);
        end += tag == wide ? 112 : 96;
        plane[end++] = tag;
    }
    return end;
}

// A trailing tag lets expansion walk backwards without an offset table.
bool unpack(std::span<Byte> plane, size_t end) {
    if (end == plane.size()) return true;
    if (end > plane.size() || plane.size() % group) return false;
    for (size_t pos = plane.size(); pos; pos -= group) {
        if (!end || end > pos) return false;
        const Byte tag = plane[--end];
        const size_t n = tag == wide ? 112 : 96;
        if (tag > wide || end < n) return false;
        end -= n;
        std::array<Byte, group> row;
        if (tag == wide) unpack_group<7>(plane.data() + end, row.data(), 0);
        else unpack_group<6>(plane.data() + end, row.data(), tag);
        std::memcpy(plane.data() + pos - group, row.data(), group);
    }
    return end == 0;
}

// Keep the capacity of the original plane. Each 128-row tile band is independent.
bool check_matrix(const std::vector<Byte>& input, size_t cols) {
    if (!cols || cols % 64 || cols > input.size() / 8 || input.size() % (8 * cols)) return false;
    const size_t band = 8 * cols;
    const auto reference = compact(input.data(), input.size() / band * 128, cols);
    if (reference.base < 0) return *std::max_element(input.begin(), input.end()) >= wide;
    const bool seven = reference.base == wide;
    const size_t stride = seven ? 112 : 96;
    auto plane = input;
    std::vector<Byte> scratch(band);
    auto tiled = [cols](size_t i) { return scale_index(i / (cols / 16), i % (cols / 16), cols); };
    size_t end = 0;
    for (size_t pos = 0; pos < input.size(); pos += band) {
        for (size_t i = 0; i < band; ++i) scratch[i] = plane[pos + tiled(i)];
        for (size_t i = 0; i < band; i += group) {
            if (seven) pack_group<7>(&scratch[i], &plane[end], 0);
            else pack_group<6>(&scratch[i], &plane[end], reference.base);
            end += stride;
        }
    }
    if (end != reference.bytes.size() || !std::equal(reference.bytes.begin(), reference.bytes.end(), plane.begin()))
        return false;
    std::fill(plane.begin() + end, plane.end(), 0xa5);
    for (size_t pos = plane.size(); pos; pos -= band) {
        for (size_t i = band; i; i -= group) {
            end -= stride;
            if (seven) unpack_group<7>(&plane[end], &scratch[i - group], 0);
            else unpack_group<6>(&plane[end], &scratch[i - group], reference.base);
        }
        for (size_t i = 0; i < band; ++i) plane[pos - band + tiled(i)] = scratch[i];
    }
    return !end && plane == input;
}

bool check(const std::vector<Byte>& input, size_t& stored) {
    auto buf = input;
    stored = pack(buf);
    std::fill(buf.begin() + stored, buf.end(), 0xa5);
    return unpack(buf, stored) && buf == input;
}
}

int main(int argc, char** argv) {
    std::mt19937 rng(173);
    size_t stored = 0;
    for (int limit : {1, 64, 128}) {
        std::vector<Byte> bytes(group * 512);
        for (auto& x : bytes) x = Byte(rng() % limit);
        if (!check_matrix(bytes, 512) || !check(bytes, stored) || stored != 512 * (limit <= 64 ? 97u : 113u)) return 1;
    }
    std::vector<Byte> mixed(group * 3, 127);
    mixed[group] = 0;
    if (!check(mixed, stored) || stored != 307) return 1;
    mixed.back() = 255;
    if (!check(mixed, stored) || stored != mixed.size()) return 1;
    mixed.pop_back();
    if (!check(mixed, stored) || stored != mixed.size()) return 1;
    std::puts("Scale round trips passed");
    if (argc == 1) return 0;
    if (argc != 2) return 2;

    // Read a model without write access. Each input record gives the scale offset, byte count and tensor name.
    std::ifstream pack_file(argv[1], std::ios::binary);
    if (!pack_file) return 2;
    uint64_t before = 0, after = 0, offset;
    size_t count = 0, bytes;
    std::string name;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream record(line);
        if (!(record >> offset >> bytes >> name)) return 2;
        size_t cols = 0;
        record >> std::ws;
        if (!record.eof() && (!(record >> cols) || !cols)) return 2;
        if (!bytes || bytes > (1u << 29)) return 2;
        std::vector<Byte> scales(bytes);
        if (!pack_file.seekg(offset).read(reinterpret_cast<char*>(scales.data()), bytes)) return 2;
        if (!check(scales, stored) || (cols && !check_matrix(scales, cols))) return 1;
        std::cout << name << ' ' << bytes << ' ' << stored << '\n';
        before += bytes;
        after += stored;
        ++count;
    }
    std::cout << "Tensors " << count << " scales " << before << " packed " << after << '\n';
    return count && std::cin.eof() ? 0 : 2;
}
