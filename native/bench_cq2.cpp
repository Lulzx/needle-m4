#include "cactus_kernels.h"
#include "cq_preexpand.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kNeedleTag = 0x05E12A83;
constexpr size_t kHeaderBytes = 120;
constexpr size_t kRecordBytes = 44;

uint32_t u32(const uint8_t* p) {
    uint32_t value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

uint64_t u64(const uint8_t* p) {
    uint64_t value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

float f32(const uint8_t* p) {
    float value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("cannot open " + path);
    const auto size = stream.tellg();
    stream.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), size)) {
        throw std::runtime_error("cannot read " + path);
    }
    return bytes;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: bench_cq2 <needle.cact>\n";
        return 2;
    }
    try {
        const auto blob = read_file(argv[1]);
        if (blob.size() < kHeaderBytes || u32(blob.data()) != kNeedleTag) {
            throw std::runtime_error("not a Needle .cact file");
        }
        const uint32_t codebook_len = u32(blob.data() + 8);
        const uint8_t* record = blob.data() + kHeaderBytes + 4 * codebook_len;
        if (record + kRecordBytes > blob.data() + blob.size()) {
            throw std::runtime_error("truncated tensor directory");
        }
        const uint32_t rows = u32(record + 4);
        const uint32_t columns = u32(record + 8);
        const uint64_t offset = u64(record + 20);
        const uint64_t nbytes = u64(record + 28);
        const uint32_t group = u32(record + 36);
        const uint32_t bits = u32(record + 40);
        if (bits != 2 || columns % group != 0 || offset + nbytes > blob.size()) {
            throw std::runtime_error("embedding is not a valid CQ2 matrix");
        }

        std::vector<__fp16> codebook(1u << bits);
        for (size_t i = 0; i < codebook.size(); ++i) {
            codebook[i] = static_cast<__fp16>(f32(blob.data() + kHeaderBytes + 4 * i));
        }
        const size_t packed_bytes =
            static_cast<size_t>(rows) * columns * bits / 8;
        const uint8_t* packed = blob.data() + offset;
        const __fp16* norms = reinterpret_cast<const __fp16*>(packed + packed_bytes);
        CactusQuantMatrix matrix{
            .bits = bits,
            .K = columns,
            .N = rows,
            .group_size = group,
            .num_groups = columns / group,
            .flags = 0,
            .codebook = codebook.data(),
            .input_scale = nullptr,
            .input_scale_recip = nullptr,
            .norms = norms,
            .packed_indices = packed,
            .left_signs = nullptr,
            .right_signs = nullptr,
            .permutation = nullptr,
            .rotation = nullptr,
            .expanded = nullptr,
            .norm_f32 = nullptr,
        };

        auto matrix_at = [&](size_t index) {
            const uint8_t* rec = record + index * kRecordBytes;
            const uint32_t n = u32(rec + 4);
            const uint32_t k = u32(rec + 8);
            const uint64_t data_offset = u64(rec + 20);
            const uint32_t g = u32(rec + 36);
            const uint32_t b = u32(rec + 40);
            const size_t packed_size = static_cast<size_t>(n) * k * b / 8;
            const uint8_t* indices = blob.data() + data_offset;
            return CactusQuantMatrix{
                .bits = b, .K = k, .N = n, .group_size = g,
                .num_groups = k / g, .flags = 0,
                .codebook = codebook.data(), .input_scale = nullptr,
                .input_scale_recip = nullptr,
                .norms = reinterpret_cast<const __fp16*>(indices + packed_size),
                .packed_indices = indices, .left_signs = nullptr,
                .right_signs = nullptr, .permutation = nullptr,
                .rotation = nullptr, .expanded = nullptr, .norm_f32 = nullptr,
            };
        };
        const CactusQuantMatrix q = matrix_at(2);
        const CactusQuantMatrix k = matrix_at(3);
        const CactusQuantMatrix v = matrix_at(4);
        const CactusQuantMatrix gate = matrix_at(7);
        const CactusQuantMatrix out = matrix_at(8);
        NeedleExpandedCQ q_fast(q), k_fast(k), v_fast(v), gate_fast(gate), out_fast(out);

        std::mt19937 random(7);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        std::vector<__fp16> input(columns), output(rows);
        for (auto& value : input) value = static_cast<__fp16>(distribution(random));
        for (int i = 0; i < 10; ++i) {
            cactus_quant_matmul(&matrix, input.data(), 1, output.data());
        }
        constexpr int iterations = 200;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            cactus_quant_matmul(&matrix, input.data(), 1, output.data());
        }
        const auto end = std::chrono::steady_clock::now();
        const double microseconds = std::chrono::duration<double, std::micro>(
            end - start).count() / iterations;
        double checksum = 0.0;
        for (const auto value : output) checksum += static_cast<float>(value);
        std::cout << "CQ2 " << rows << "x" << columns << ": "
                  << microseconds << " us/GEMV, "
                  << (1e6 / microseconds) << " GEMV/s, checksum "
                  << checksum << "\n";

        std::vector<__fp16> q_out(q.N), k_out(k.N), v_out(v.N);
        std::vector<__fp16> gate_out(gate.N), projection_out(out.N);
        const auto layer_start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            cactus_quant_matmul(&q, input.data(), 1, q_out.data());
            cactus_quant_matmul(&k, input.data(), 1, k_out.data());
            cactus_quant_matmul(&v, input.data(), 1, v_out.data());
            cactus_quant_matmul(&gate, input.data(), 1, gate_out.data());
            cactus_quant_matmul(&out, input.data(), 1, projection_out.data());
        }
        const auto layer_end = std::chrono::steady_clock::now();
        const double layer_us = std::chrono::duration<double, std::micro>(
            layer_end - layer_start).count() / iterations;
        std::cout << "five layer projections: " << layer_us << " us/layer, "
                  << (1e6 / (27.0 * layer_us))
                  << " projected model-steps/s\n";

        const auto fast_start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            cactus_quant_matmul(&q_fast.matrix, input.data(), 1, q_out.data());
            cactus_quant_matmul(&k_fast.matrix, input.data(), 1, k_out.data());
            cactus_quant_matmul(&v_fast.matrix, input.data(), 1, v_out.data());
            cactus_quant_matmul(&gate_fast.matrix, input.data(), 1, gate_out.data());
            cactus_quant_matmul(&out_fast.matrix, input.data(), 1, projection_out.data());
        }
        const auto fast_end = std::chrono::steady_clock::now();
        const double fast_us = std::chrono::duration<double, std::micro>(
            fast_end - fast_start).count() / iterations;
        std::cout << "preexpanded projections: " << fast_us << " us/layer, "
                  << (1e6 / (27.0 * fast_us))
                  << " projected model-steps/s\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
