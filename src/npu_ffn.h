#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;

// W: immutable, host-mapped GGML FFN weights. X/Y: contiguous row-major F32.
// M is the populated prefix, in [1, 128]. INT8 can select a smaller hardware batch.
// Call serially and reset before unloading or mutating cached weights.
// False leaves Y untouched so the caller can fall back to CPU.
bool npu_ffn(const ggml_tensor *w, const float *x, float *y, int m) noexcept;
bool npu_ffn_supports_shape(std::int64_t k, std::int64_t n) noexcept;
bool npu_ffn_prepare(const ggml_tensor *w) noexcept;
void npu_ffn_reset() noexcept;

struct NpuFfnStats {
    int status;
    const char *stage;
    bool cache_hit;
    int rows;
    int hardware_rows;
    int tiles;
    std::size_t reserved_bytes;
    std::size_t budget_bytes;
    double setup_ms;
    double create_ms;
    double shape_ms;
    double activation_ms;
    double sync_ms;
    double run_ms;
    double dequant_ms;
};

NpuFfnStats npu_ffn_last_stats() noexcept;
