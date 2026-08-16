// Adapted from Cactus cactus-kernels/tests/test_matmul.cpp at commit 22b86a6.
// Copyright (c) 2025 Cactus Compute, Inc. See third_party/cactus/LICENSE.
#pragma once

#include "cactus_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct NeedleExpandedCQ {
    CactusQuantMatrix matrix{};
    std::vector<int8_t> weights;
    std::vector<float> norms;

    explicit NeedleExpandedCQ(CactusQuantMatrix source) : matrix(source) {
        const uint32_t bits = source.bits;
        const uint32_t group = source.group_size;
        const uint32_t groups = source.num_groups;
        const uint32_t codebook_size = 1u << bits;
        int8_t cb_i8[16] = {};
        float cb_max = 0.0f;
        for (uint32_t i = 0; i < codebook_size; ++i) {
            cb_max = std::max(cb_max, std::abs(static_cast<float>(source.codebook[i])));
        }
        const float cb_scale = std::max(cb_max / 127.0f, 1e-10f);
        for (uint32_t i = 0; i < codebook_size; ++i) {
            cb_i8[i] = static_cast<int8_t>(std::round(
                static_cast<float>(source.codebook[i]) / cb_scale));
        }
        const int8x16_t cb_lut = vld1q_s8(cb_i8);
        const size_t row_blocks = (source.N + 3) / 4;
        const uint32_t packed_group =
            cactus_quant_packed_group_bytes(bits, group);
        weights.resize(row_blocks * groups * group * 4);
        norms.resize(row_blocks * groups * 4);

        auto expand16 = [&](const uint8_t* packed) {
            if (bits == 2) {
                const uint8_t b0 = packed[0], b1 = packed[1];
                const uint8_t b2 = packed[2], b3 = packed[3];
                const uint64_t lo =
                    uint64_t(b0 & 3) | (uint64_t((b0 >> 2) & 3) << 8) |
                    (uint64_t((b0 >> 4) & 3) << 16) |
                    (uint64_t((b0 >> 6) & 3) << 24) |
                    (uint64_t(b1 & 3) << 32) |
                    (uint64_t((b1 >> 2) & 3) << 40) |
                    (uint64_t((b1 >> 4) & 3) << 48) |
                    (uint64_t((b1 >> 6) & 3) << 56);
                const uint64_t hi =
                    uint64_t(b2 & 3) | (uint64_t((b2 >> 2) & 3) << 8) |
                    (uint64_t((b2 >> 4) & 3) << 16) |
                    (uint64_t((b2 >> 6) & 3) << 24) |
                    (uint64_t(b3 & 3) << 32) |
                    (uint64_t((b3 >> 2) & 3) << 40) |
                    (uint64_t((b3 >> 4) & 3) << 48) |
                    (uint64_t((b3 >> 6) & 3) << 56);
                return vqtbl1q_s8(
                    cb_lut, vcombine_u8(vcreate_u8(lo), vcreate_u8(hi)));
            }
            uint8x8_t bytes = vld1_u8(packed);
            const uint8x8_t low = vand_u8(bytes, vdup_n_u8(0x0f));
            const uint8x8_t high = vshr_n_u8(bytes, 4);
            return vqtbl1q_s8(
                cb_lut, vcombine_u8(vzip1_u8(low, high), vzip2_u8(low, high)));
        };

        for (size_t block = 0; block < row_blocks; ++block) {
            const size_t row = block * 4;
            const size_t valid = std::min<size_t>(4, source.N - row);
            for (uint32_t g = 0; g < groups; ++g) {
                int8x16_t expanded[4][16];
                const uint32_t vectors = group / 16;
                for (size_t lane = 0; lane < valid; ++lane) {
                    const uint8_t* packed = source.packed_indices +
                        ((row + lane) * groups + g) * packed_group;
                    for (uint32_t v = 0; v < vectors; ++v) {
                        expanded[lane][v] = expand16(
                            packed + (v * 16 * bits) / 8);
                    }
                }
                for (size_t lane = valid; lane < 4; ++lane) {
                    for (uint32_t v = 0; v < vectors; ++v) {
                        expanded[lane][v] = vdupq_n_s8(0);
                    }
                }
                int8_t* destination = weights.data() +
                    (block * groups + g) * group * 4;
                for (uint32_t v = 0; v < vectors; ++v) {
                    const int32x4_t r0 = vreinterpretq_s32_s8(expanded[0][v]);
                    const int32x4_t r1 = vreinterpretq_s32_s8(expanded[1][v]);
                    const int32x4_t r2 = vreinterpretq_s32_s8(expanded[2][v]);
                    const int32x4_t r3 = vreinterpretq_s32_s8(expanded[3][v]);
                    const int32x4_t a = vzip1q_s32(r0, r1);
                    const int32x4_t b = vzip2q_s32(r0, r1);
                    const int32x4_t c = vzip1q_s32(r2, r3);
                    const int32x4_t d = vzip2q_s32(r2, r3);
                    vst1q_s8(destination + v * 64,
                             vreinterpretq_s8_s64(vzip1q_s64(
                                 vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(c))));
                    vst1q_s8(destination + v * 64 + 16,
                             vreinterpretq_s8_s64(vzip2q_s64(
                                 vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(c))));
                    vst1q_s8(destination + v * 64 + 32,
                             vreinterpretq_s8_s64(vzip1q_s64(
                                 vreinterpretq_s64_s32(b), vreinterpretq_s64_s32(d))));
                    vst1q_s8(destination + v * 64 + 48,
                             vreinterpretq_s8_s64(vzip2q_s64(
                                 vreinterpretq_s64_s32(b), vreinterpretq_s64_s32(d))));
                }
                float* scales = norms.data() + (block * groups + g) * 4;
                for (size_t lane = 0; lane < 4; ++lane) {
                    scales[lane] = row + lane < source.N
                        ? static_cast<float>(source.norms[(row + lane) * groups + g])
                            * cb_scale
                        : 0.0f;
                }
            }
        }
        matrix.expanded = weights.data();
        matrix.norm_f32 = norms.data();
    }
};
