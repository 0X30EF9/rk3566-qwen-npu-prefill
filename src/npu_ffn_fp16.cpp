// Alternative implementation: link this instead of npu_ffn.cpp.
#include "npu_ffn.h"
#include "ggml.h"
#include "rknn_matmul_api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int kRows = 128;
constexpr int kHidden = 896;
constexpr int kFfn = 4864;
constexpr int kMaxN = 4096;
constexpr int kTileN = 8;
constexpr int kTileK = 16;
constexpr std::size_t kMiB = 1024 * 1024;
static_assert(sizeof(ggml_fp16_t) == 2);

struct Tile {
    rknn_matmul_ctx ctx{};
    bool created = false;
    int n = 0, first_out = 0;
    std::array<rknn_tensor_mem *, 3> mem{};

    Tile() = default;
    Tile(const Tile &) = delete;
    Tile &operator=(const Tile &) = delete;
    ~Tile() {
        if (!created) return;
        for (auto *item : mem) if (item) rknn_destroy_mem(ctx, item);
        rknn_matmul_destroy(ctx);
    }
};

struct Projection {
    int k = 0, n = 0, count = 0, populated = kRows;
    ggml_type type{};
    std::size_t bytes = sizeof(Projection);
    std::array<Tile, 2> tiles;
};

std::unordered_map<const void *, std::unique_ptr<Projection>> cache;
std::size_t reserved = 0;
NpuFfnStats stats{};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void begin(int rows) {
    stats = {};
    stats.rows = rows;
    stats.hardware_rows = kRows;
    stats.reserved_bytes = reserved;
    const char *env = std::getenv("QWEN_RKNN_FFN_BUDGET_MB");
    char *tail = nullptr;
    const unsigned long amount = env ? std::strtoul(env, &tail, 10) : 0;
    stats.budget_bytes = env && tail != env && !*tail && amount >= 1 && amount <= 768
        ? amount * kMiB : 192 * kMiB;
}

bool result(const char *stage, int status) {
    stats.stage = stage;
    stats.status = status;
    return status == 0;
}

std::size_t rounded(std::size_t bytes) { return (bytes + 4095) & ~std::size_t(4095); }

bool init(Tile &tile, Projection &p, const ggml_tensor *w, ggml_to_float_t to_float,
          float *scratch_f32, ggml_fp16_t *scratch_f16) {
    const int k = p.k, n = tile.n;
    rknn_matmul_info info{};
    rknn_matmul_io_attr attr{};
    info.M = kRows;
    info.K = k;
    info.N = n;
    info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    info.AC_layout = RKNN_MM_LAYOUT_NORM;
    if (!result("create FP16 matmul", rknn_matmul_create(&tile.ctx, &info, &attr))) return false;
    tile.created = true;

    const std::size_t a_bytes = std::size_t(kRows) * k * sizeof(ggml_fp16_t);
    const std::size_t b_bytes = std::size_t(n) * k * sizeof(ggml_fp16_t);
    const std::size_t c_bytes = std::size_t(kRows) * n * sizeof(float);
    if (attr.A.type != RKNN_TENSOR_FLOAT16 || attr.B.type != RKNN_TENSOR_FLOAT16 ||
        attr.C.type != RKNN_TENSOR_FLOAT32 || attr.A.size < a_bytes ||
        attr.B.size < b_bytes || attr.C.size < c_bytes || attr.B.n_dims != 4 ||
        attr.B.dims[0] != uint32_t(n / kTileN) || attr.B.dims[1] != uint32_t(k / kTileK) ||
        attr.B.dims[2] != kTileN || attr.B.dims[3] != kTileK)
        return result("unexpected RK3566 FP16 tensor geometry", -2102);

    rknn_matmul_tensor_attr *attrs[] = {&attr.A, &attr.B, &attr.C};
    for (int i = 0; i < 3; ++i) {
        const auto bytes = rounded(attrs[i]->size);
        if (reserved + p.bytes + bytes > stats.budget_bytes) return result("DMA budget reached", -2103);
        auto *mem = rknn_create_mem(tile.ctx, attrs[i]->size);
        tile.mem[i] = mem;
        if (!mem || !mem->virt_addr) return result("allocate FP16 DMA", -2104);
        p.bytes += std::max(bytes, rounded(mem->size));
        if (reserved + p.bytes > stats.budget_bytes) return result("DMA budget reached", -2103);
    }

    auto *packed = static_cast<ggml_fp16_t *>(tile.mem[1]->virt_addr);
    if (attr.B.size > b_bytes) {
        auto *tail = reinterpret_cast<uint8_t *>(packed) + b_bytes;
        std::memset(tail, 0, attr.B.size - b_bytes);
    }
    const auto *weights = static_cast<const uint8_t *>(w->data);
    for (int out = 0; out < n; ++out) {
        const auto *raw = weights + std::size_t(tile.first_out + out) * w->nb[1];
        auto *row = reinterpret_cast<const ggml_fp16_t *>(raw);
        if (w->type != GGML_TYPE_F16) {
            auto *floats = reinterpret_cast<const float *>(raw);
            if (w->type != GGML_TYPE_F32) {
                to_float(raw, scratch_f32, k);
                floats = scratch_f32;
            }
            ggml_fp32_to_fp16_row(floats, scratch_f16, k);
            row = scratch_f16;
        }
        // RK3566/68 FP16 B native layout: [N/8,K/16,8,16].
        const auto base = std::size_t(out / kTileN) * k * kTileN + (out % kTileN) * kTileK;
        for (int col = 0; col < k; col += kTileK) {
            std::memcpy(packed + base + std::size_t(col) * kTileN,
                        row + col, kTileK * sizeof(ggml_fp16_t));
        }
    }
    std::memset(tile.mem[0]->virt_addr, 0, attr.A.size);
    if (!result("weight sync TO", rknn_mem_sync(tile.ctx, tile.mem[1], RKNN_MEMORY_SYNC_TO_DEVICE))) return false;
    for (int i = 0; i < 3; ++i) {
        if (!result("bind FP16 DMA", rknn_matmul_set_io_mem(tile.ctx, tile.mem[i], attrs[i]))) return false;
    }
    return true;
}

Projection *prepare(const ggml_tensor *w) {
    if (!w || !w->data || !npu_ffn_supports_shape(w->ne[0], w->ne[1]) ||
        w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) {
        result("unsupported or noncontiguous FFN tensor", -2100);
        return nullptr;
    }
    const int k = int(w->ne[0]), n = int(w->ne[1]);
    const auto it = cache.find(w->data);
    stats.cache_hit = it != cache.end();
    if (stats.cache_hit) {
        auto *p = it->second.get();
        if (p->k != k || p->n != n || p->type != w->type) {
            result("weight address reused without reset", -2100);
            return nullptr;
        }
        stats.tiles = p->count;
        return p;
    }
    const auto *traits = ggml_get_type_traits(w->type);
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
        result("GGML weight format cannot be decoded", -2101);
        return nullptr;
    }
    auto fresh = std::make_unique<Projection>();
    fresh->k = k;
    fresh->n = n;
    fresh->type = w->type;
    fresh->count = n > kMaxN ? 2 : 1;
    std::vector<float> scratch_f32(k);
    std::vector<ggml_fp16_t> scratch_f16(k);
    for (int i = 0; i < fresh->count; ++i) {
        auto &tile = fresh->tiles[i];
        tile.n = n / fresh->count;
        tile.first_out = i * tile.n;
        if (!init(tile, *fresh, w, traits ? traits->to_float : nullptr,
                  scratch_f32.data(), scratch_f16.data())) return nullptr;
    }
    auto *stored = cache.emplace(w->data, std::move(fresh)).first->second.get();
    reserved += stored->bytes;
    stats.reserved_bytes = reserved;
    stats.tiles = stored->count;
    return stored;
}
} // namespace

bool npu_ffn_supports_shape(std::int64_t k, std::int64_t n) noexcept {
    return (k == kHidden && n == kFfn) || (k == kFfn && n == kHidden);
}

bool npu_ffn_prepare(const ggml_tensor *w) noexcept {
    begin(0);
    const auto t = Clock::now();
    try {
        const bool ok = prepare(w) != nullptr;
        stats.setup_ms = elapsed(t);
        return ok ? result("ok", 0) : false;
    } catch (...) {
        return result("allocate FP16 projection state", -2106);
    }
}

bool npu_ffn(const ggml_tensor *w, const float *x, float *y, int m) noexcept {
    begin(m);
    try {
        if (!x || !y || m < 1 || m > kRows) return result("invalid input or row count", -2100);
        auto t = Clock::now();
        auto *p = prepare(w);
        stats.setup_ms = elapsed(t);
        if (!p) return false;
        t = Clock::now();
        const int k = p->k;
        auto *input = static_cast<ggml_fp16_t *>(p->tiles[0].mem[0]->virt_addr);
        if (m < p->populated) {
            const auto zero = std::size_t(p->populated - m) * k * sizeof(ggml_fp16_t);
            std::memset(input + std::size_t(m) * k, 0, zero);
        }
        // Convert the contiguous prefix at once; the padded rows were already zeroed.
        ggml_fp32_to_fp16_row(x, input, int64_t(m) * k);
        if (p->count == 2) {
            const auto changed = std::size_t(std::max(m, p->populated)) * k * sizeof(ggml_fp16_t);
            std::memcpy(p->tiles[1].mem[0]->virt_addr, input, changed);
        }
        p->populated = m;
        stats.activation_ms = elapsed(t);

        for (int i = 0; i < p->count; ++i) {
            auto &tile = p->tiles[i];
            t = Clock::now();
            if (!result("activation sync TO", rknn_mem_sync(tile.ctx, tile.mem[0], RKNN_MEMORY_SYNC_TO_DEVICE))) return false;
            stats.sync_ms += elapsed(t);
            t = Clock::now();
            if (!result("run FP16 matmul", rknn_matmul_run(tile.ctx))) return false;
            stats.run_ms += elapsed(t);
            t = Clock::now();
            if (!result("output sync FROM", rknn_mem_sync(tile.ctx, tile.mem[2], RKNN_MEMORY_SYNC_FROM_DEVICE))) return false;
            stats.sync_ms += elapsed(t);
        }

        // Copy to caller only when all RKNN jobs succeeded. No dequant needed.
        t = Clock::now();
        if (p->count == 1) {
            std::memcpy(y, p->tiles[0].mem[2]->virt_addr, std::size_t(m) * p->n * sizeof(float));
        } else {
            for (int i = 0; i < p->count; ++i) {
                const auto &tile = p->tiles[i];
                const auto *output = static_cast<const float *>(tile.mem[2]->virt_addr);
                for (int row = 0; row < m; ++row) {
                    std::memcpy(y + std::size_t(row) * p->n + tile.first_out,
                                output + std::size_t(row) * tile.n, std::size_t(tile.n) * sizeof(float));
                }
            }
        }
        stats.dequant_ms = elapsed(t); // FP32 output copy for API/timing compatibility.
        return result("ok", 0);
    } catch (...) {
        return result("allocate FP16 projection state", -2106);
    }
}

void npu_ffn_reset() noexcept {
    cache.clear();
    reserved = 0;
    begin(0);
}

NpuFfnStats npu_ffn_last_stats() noexcept { return stats; }
