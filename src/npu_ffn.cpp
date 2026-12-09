#include "npu_ffn.h"
#include "ggml.h"
#include "rknn_matmul_api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
constexpr int kBatch = 128;
constexpr int kTailBatch = 72;
constexpr std::array<int, 2> kShapeRows{kBatch, kTailBatch};
constexpr int kHidden = 896;
constexpr int kFfn = 4864;
constexpr int kHidden1_5B = 1536;
constexpr int kFfn1_5B = 8960;
constexpr int kMaxN = 4096;
constexpr int kMaxTiles = (kFfn1_5B + kMaxN - 1) / kMaxN;
constexpr int kTileN = 16;
constexpr int kTileK = 32;
constexpr std::size_t kMiB = 1024 * 1024;

struct Tile {
    rknn_matmul_ctx ctx{};
    bool created = false;
    int n = 0;
    int first_out = 0;
    int active_shape = -1;
    std::array<rknn_matmul_io_attr, kShapeRows.size()> attrs{};
    rknn_tensor_mem *a = nullptr, *b = nullptr, *c = nullptr;

    Tile() = default;
    Tile(const Tile &) = delete;
    Tile &operator=(const Tile &) = delete;
    ~Tile() {
        if (!created) return;
        for (auto *mem : {a, b, c}) if (mem) rknn_destroy_mem(ctx, mem);
        rknn_matmul_destroy(ctx);
    }
};

struct Projection {
    int k = 0, n = 0, count = 0, populated = kBatch;
    bool dynamic_rows = false;
    std::size_t bytes = 0;
    std::array<Tile, kMaxTiles> tiles;
    std::vector<float> wscale;
    std::array<float, kBatch> xscale{};
};

std::unordered_map<const void *, std::unique_ptr<Projection>> cache;
std::size_t reserved = 0;
NpuFfnStats stats{};

double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::size_t budget() {
    const char *env = std::getenv("QWEN_RKNN_FFN_BUDGET_MB");
    if (!env || !*env) return 192 * kMiB;
    char *tail = nullptr;
    const unsigned long amount = std::strtoul(env, &tail, 10);
    return *tail || amount < 1 || amount > 768 ? 192 * kMiB : amount * kMiB;
}

void begin(int rows) {
    stats = {};
    stats.rows = rows;
    stats.reserved_bytes = reserved;
    stats.budget_bytes = budget();
}

bool status(const char *stage, int code) {
    stats.stage = stage;
    stats.status = code;
    return code == 0;
}

bool row_scale(const float *src, int k, float &scale) {
    float peak = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(0);
    float32x4_t vmax1 = vdupq_n_f32(0);
    for (; i + 8 <= k; i += 8) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src + i)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src + i + 4)));
    }
    peak = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; i < k; ++i) {
        if (!std::isfinite(src[i])) return false;
        peak = std::max(peak, std::abs(src[i]));
    }
    if (!std::isfinite(peak)) return false;
    // Floor prevents inverse-scale overflow for denormals, which round to zero.
    scale = peak == 0.0f ? 1.0f : std::max(peak / 127.0f, 1.e-30f);
    return true;
}

void q8(const float *src, int8_t *dst, int k, float inv) {
    int i = 0;
#if defined(__aarch64__)
    const int8x16_t lo = vdupq_n_s8(-127);
    for (; i + 16 <= k; i += 16) {
        const auto q0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src + i), inv));
        const auto q1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src + i + 4), inv));
        const auto q2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src + i + 8), inv));
        const auto q3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src + i + 12), inv));
        const auto a = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        const auto b = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + i, vmaxq_s8(lo, vcombine_s8(vqmovn_s16(a), vqmovn_s16(b))));
    }
#endif
    for (; i < k; ++i) dst[i] = static_cast<int8_t>(std::clamp(int(std::nearbyint(src[i] * inv)), -127, 127));
}

std::size_t rounded(std::size_t len) {
    return (len + 4095) & ~std::size_t(4095);
}

int shape_index(const Projection &p, int m) {
    return p.dynamic_rows && m <= kTailBatch ? 1 : 0;
}

bool set_shape(Tile &tile, int k, int index) {
    rknn_matmul_shape shape{kShapeRows[index], k, tile.n};
    return status("set dynamic matmul rows", rknn_matmul_set_dynamic_shape(tile.ctx, &shape));
}

bool bind_activations(Tile &tile, int index) {
    auto &attr = tile.attrs[index];
    return status("bind input DMA", rknn_matmul_set_io_mem(tile.ctx, tile.a, &attr.A)) &&
           status("bind output DMA", rknn_matmul_set_io_mem(tile.ctx, tile.c, &attr.C));
}

bool init_tile(Tile &tile, Projection &p, const ggml_tensor *w, ggml_to_float_t to_float,
               float *temp_f32, int8_t *temp_q8, int initial_shape) {
    const int k = p.k, n = tile.n;
    rknn_matmul_info info{};
    info.M = kBatch;
    info.K = k;
    info.N = n;
    info.type = RKNN_INT8_MM_INT8_TO_INT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    info.AC_layout = RKNN_MM_LAYOUT_NORM;
    const auto create_start = Clock::now();
    int result;
    if (p.dynamic_rows) {
        std::array<rknn_matmul_shape, kShapeRows.size()> shapes{};
        for (std::size_t i = 0; i < shapes.size(); ++i) {
            shapes[i] = {kShapeRows[i], k, n};
        }
        result = rknn_matmul_create_dynamic_shape(&tile.ctx, &info, static_cast<int>(shapes.size()),
                                                  shapes.data(), tile.attrs.data());
    } else {
        result = rknn_matmul_create(&tile.ctx, &info, &tile.attrs[0]);
    }
    stats.create_ms += elapsed(create_start);
    if (!status(p.dynamic_rows ? "create dynamic matmul" : "create matmul", result)) return false;
    tile.created = true;

    const std::size_t count_b = std::size_t(n) * k;
    const int shape_count = p.dynamic_rows ? static_cast<int>(kShapeRows.size()) : 1;
    uint32_t sizes[3]{};
    for (int index = 0; index < shape_count; ++index) {
        const auto &attr = tile.attrs[index];
        const auto rows = std::size_t(kShapeRows[index]);
        if (attr.A.type != RKNN_TENSOR_INT8 || attr.B.type != RKNN_TENSOR_INT8 ||
            attr.C.type != RKNN_TENSOR_INT32 || attr.A.size < rows * k ||
            attr.B.size < count_b || attr.B.size != tile.attrs[0].B.size ||
            attr.C.size < rows * n * sizeof(int32_t) || attr.B.n_dims != 4 ||
            attr.B.dims[0] != uint32_t(n / kTileN) || attr.B.dims[1] != uint32_t(k / kTileK) ||
            attr.B.dims[2] != kTileN || attr.B.dims[3] != kTileK) {
            return status("unexpected RK3566 tensor geometry", -2002);
        }
        sizes[0] = std::max(sizes[0], attr.A.size);
        sizes[1] = std::max(sizes[1], attr.B.size);
        sizes[2] = std::max(sizes[2], attr.C.size);
    }

    rknn_tensor_mem **mem[] = {&tile.a, &tile.b, &tile.c};
    for (int i = 0; i < 3; ++i) {
        const auto need = rounded(sizes[i]);
        if (reserved + p.bytes + need > stats.budget_bytes) return status("DMA budget reached", -2003);
        *mem[i] = rknn_create_mem(tile.ctx, sizes[i]);
        if (!*mem[i] || !(*mem[i])->virt_addr || (*mem[i])->size < sizes[i]) return status("allocate DMA", -2004);
        p.bytes += std::max(need, std::size_t((*mem[i])->size));
        if (reserved + p.bytes > stats.budget_bytes) return status("DMA budget reached", -2003);
    }
    auto *packed = static_cast<int8_t *>(tile.b->virt_addr);
    if (sizes[1] > count_b) std::memset(packed + count_b, 0, sizes[1] - count_b);
    const auto *weights = static_cast<const uint8_t *>(w->data);
    for (int out = 0; out < n; ++out) {
        const auto nn = tile.first_out + out;
        const auto *src = weights + std::size_t(nn) * w->nb[1];
        const float *row = reinterpret_cast<const float *>(src);
        if (w->type != GGML_TYPE_F32) {
            to_float(src, temp_f32, k);
            row = temp_f32;
        }
        if (!row_scale(row, k, p.wscale[nn])) return status("nonfinite model weight", -2005);
        q8(row, temp_q8, k, 1.0f / p.wscale[nn]);
        const auto base = std::size_t(out / kTileN) * k * kTileN + (out % kTileN) * kTileK;
        for (int col = 0; col < k; col += kTileK) {
            std::memcpy(packed + base + std::size_t(col) * kTileN, temp_q8 + col, kTileK);
        }
    }
    std::memset(tile.a->virt_addr, 0, sizes[0]);
    if (p.dynamic_rows && !set_shape(tile, k, initial_shape)) return false;
    if (!status("weight sync TO", rknn_mem_sync(tile.ctx, tile.b, RKNN_MEMORY_SYNC_TO_DEVICE))) return false;
    if (!status("bind weight DMA", rknn_matmul_set_io_mem(tile.ctx, tile.b, &tile.attrs[initial_shape].B)) ||
        !bind_activations(tile, initial_shape)) return false;
    tile.active_shape = initial_shape;
    return true;
}

Projection *prepare(const ggml_tensor *w, int m) {
    if (!w || !w->data || !npu_ffn_supports_shape(w->ne[0], w->ne[1]) ||
        w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) {
        status("unsupported or noncontiguous FFN tensor", -2000);
        return nullptr;
    }
    const int k = int(w->ne[0]), n = int(w->ne[1]);
    auto found = cache.find(w->data);
    stats.cache_hit = found != cache.end();
    if (stats.cache_hit) {
        auto *p = found->second.get();
        if (p->k != k || p->n != n) {
            status("weight address reused without reset", -2000);
            return nullptr;
        }
        stats.tiles = p->count;
        return p;
    }
    const auto *traits = ggml_get_type_traits(w->type);
    if (w->type != GGML_TYPE_F32 &&
        (!traits || !traits->to_float || traits->blck_size <= 0 || k % traits->blck_size != 0)) {
        status("GGML weight format cannot be decoded", -2001);
        return nullptr;
    }
    auto p = std::make_unique<Projection>();
    p->k = k;
    p->n = n;
    const char * dynamic_rows = std::getenv("TSPI_FFN_DYNAMIC_ROWS");
    p->dynamic_rows = dynamic_rows && std::strcmp(dynamic_rows, "1") == 0 &&
                      (k == kHidden1_5B || k == kFfn1_5B);
    // Keep the measured Qwen 0.5B up/gate split at 2432 columns per tile.
    const int tile_width = k == kHidden && n == kFfn ? kFfn / 2 : kMaxN;
    p->count = (n + tile_width - 1) / tile_width;
    p->wscale.resize(n);
    p->bytes = sizeof(Projection) + std::size_t(n) * sizeof(float);
    std::vector<float> temp_f32(k);
    std::vector<int8_t> temp_q8(k);
    for (int i = 0; i < p->count; ++i) {
        auto &tile = p->tiles[i];
        tile.first_out = i * tile_width;
        tile.n = std::min(tile_width, n - tile.first_out);
        if (!init_tile(tile, *p, w, traits ? traits->to_float : nullptr,
                       temp_f32.data(), temp_q8.data(), shape_index(*p, m))) return nullptr;
    }
    auto it = cache.emplace(w->data, std::move(p)).first;
    reserved += it->second->bytes;
    stats.reserved_bytes = reserved;
    stats.tiles = it->second->count;
    return it->second.get();
}

void dequant(float *y, const int32_t *c, const float *s, float xs, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        const auto c0 = vcvtq_f32_s32(vld1q_s32(c + i));
        const auto c1 = vcvtq_f32_s32(vld1q_s32(c + i + 4));
        vst1q_f32(y + i, vmulq_f32(c0, vmulq_n_f32(vld1q_f32(s + i), xs)));
        vst1q_f32(y + i + 4, vmulq_f32(c1, vmulq_n_f32(vld1q_f32(s + i + 4), xs)));
    }
#endif
    for (; i < n; ++i) y[i] = float(c[i]) * (s[i] * xs);
}
} // namespace

bool npu_ffn_supports_shape(std::int64_t k, std::int64_t n) noexcept {
    return (k == kHidden && n == kFfn) || (k == kFfn && n == kHidden) ||
           (k == kHidden1_5B && n == kFfn1_5B) || (k == kFfn1_5B && n == kHidden1_5B);
}

bool npu_ffn_prepare(const ggml_tensor *w) noexcept {
    begin(0);
    const auto t = Clock::now();
    try {
        const bool ok = prepare(w, kBatch) != nullptr;
        stats.setup_ms = elapsed(t);
        return ok ? status("ok", 0) : false;
    } catch (...) {
        return status("allocate projection state", -2006);
    }
}

bool npu_ffn(const ggml_tensor *w, const float *x, float *y, int m) noexcept {
    begin(m);
    try {
        if (!x || !y || m < 1 || m > kBatch) return status("invalid input or row count", -2000);
        auto t = Clock::now();
        auto *p = prepare(w, m);
        stats.setup_ms = elapsed(t);
        if (!p) return false;
        const int index = shape_index(*p, m);
        stats.hardware_rows = kShapeRows[index];
        t = Clock::now();
        const int k = p->k;
        auto *input = static_cast<int8_t *>(p->tiles[0].a->virt_addr);
        if (m < p->populated) std::memset(input + std::size_t(m) * k, 0, std::size_t(p->populated - m) * k);
        // Record before filling: a rejected nonfinite row must not leave a stale padded row.
        p->populated = m;
        for (int row = 0; row < m; ++row) {
            const auto off = std::size_t(row) * k;
            if (!row_scale(x + off, k, p->xscale[row])) return status("nonfinite activation", -2005);
            q8(x + off, input + off, k, 1.0f / p->xscale[row]);
        }
        for (int i = 1; i < p->count; ++i) {
            std::memcpy(p->tiles[i].a->virt_addr, input, std::size_t(stats.hardware_rows) * k);
        }
        stats.activation_ms = elapsed(t);

        // Do not write Y until all tiles are finished successfully.
        for (int i = 0; i < p->count; ++i) {
            auto &tile = p->tiles[i];
            if (tile.active_shape != index) {
                t = Clock::now();
                tile.active_shape = -1;
                if (!set_shape(tile, k, index) || !bind_activations(tile, index)) return false;
                tile.active_shape = index;
                stats.shape_ms += elapsed(t);
            }
            t = Clock::now();
            if (!status("activation sync TO", rknn_mem_sync(tile.ctx, tile.a, RKNN_MEMORY_SYNC_TO_DEVICE))) return false;
            stats.sync_ms += elapsed(t);
            t = Clock::now();
            if (!status("run matmul", rknn_matmul_run(tile.ctx))) return false;
            stats.run_ms += elapsed(t);
            t = Clock::now();
            if (!status("output sync FROM", rknn_mem_sync(tile.ctx, tile.c, RKNN_MEMORY_SYNC_FROM_DEVICE))) return false;
            stats.sync_ms += elapsed(t);
        }
        t = Clock::now();
        for (int i = 0; i < p->count; ++i) {
            const auto &tile = p->tiles[i];
            const auto *output = static_cast<const int32_t *>(tile.c->virt_addr);
            for (int row = 0; row < m; ++row) {
                dequant(y + std::size_t(row) * p->n + tile.first_out,
                        output + std::size_t(row) * tile.n,
                        p->wscale.data() + tile.first_out, p->xscale[row], tile.n);
            }
        }
        stats.dequant_ms = elapsed(t);
        return status("ok", 0);
    } catch (...) {
        return status("allocate projection state", -2006);
    }
}

void npu_ffn_reset() noexcept {
    cache.clear();
    reserved = 0;
    begin(0);
}

NpuFfnStats npu_ffn_last_stats() noexcept { return stats; }
