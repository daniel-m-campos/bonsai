#pragma once

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <limits>

#include <vector_types.h>

#include "bonsai/monotone.hpp"
#include "bonsai/objective_traits.hpp"
#include "bonsai/row_draw.hpp"
#include "bonsai/split.hpp"

#include "device_buffer.cuh"

namespace bonsai
{
namespace
{

using namespace cuda_detail;

// NOLINTBEGIN(bugprone-easily-swappable-parameters,cppcoreguidelines-avoid-c-arrays,cppcoreguidelines-pro-bounds-pointer-arithmetic,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-non-const-global-variables,cppcoreguidelines-pro-bounds-array-to-pointer-decay,readability-function-cognitive-complexity,readability-identifier-naming)

__global__ void interleave_kernel(float const *grad, float const *hess, uint32_t n,
                                  float2 *gh)
{
    uint32_t const span = gridDim.x * blockDim.x;
    for (uint32_t r = (blockIdx.x * blockDim.x) + threadIdx.x; r < n; r += span)
    {
        gh[r] = {.x = grad[r], .y = hess[r]};
    }
}

inline void interleave(float const *grad, float const *hess, uint32_t n, float2 *gh)
{
    interleave_kernel<<<strided_grid(n, 1024), dim3(k_linear_threads)>>>(grad, hess, n,
                                                                         gh);
    check(cudaGetLastError(), "interleave launch");
}

__global__ void gather_gh_kernel(float2 const *gh, uint32_t const *rows,
                                 uint32_t total_rows, float2 *gh_ordered)
{
    uint32_t const span = gridDim.x * blockDim.x;
    for (uint32_t k = (blockIdx.x * blockDim.x) + threadIdx.x; k < total_rows;
         k += span)
    {
        gh_ordered[k] = gh[rows[k]];
    }
}

inline void gather(float2 const *gh, uint32_t const *rows, uint32_t n,
                   float2 *gh_ordered)
{
    gather_gh_kernel<<<strided_grid(n, 512), dim3(k_linear_threads)>>>(gh, rows, n,
                                                                       gh_ordered);
    check(cudaGetLastError(), "gather launch");
}

inline __device__ hist_int_t quantise(float v, float scale)
{
    return __float2ll_rn(v * scale);
}

inline __device__ void hist_add(hist_int_t *cell, hist_int_t q)
{
    atomicAdd(reinterpret_cast<unsigned long long *>(cell),
              static_cast<unsigned long long>(q));
}

// perf: A 64-bit shared atomicAdd lowers to a compare-and-swap spin
// (ATOMS.CAST.SPIN.64 on sm_89); two native 32-bit ATOMS.ADD with the carry
// taken from the returned low word cut the 16M-row root fill from 1.09 s to
// 0.68 s per 100 trees on an L40S. Whole-word integer sums commute, so the
// split is exact whatever order the halves land in.
inline __device__ void hist_add_words(uint32_t *lo_word, uint32_t *hi_word,
                                      hist_int_t q)
{
    auto const     uq    = static_cast<unsigned long long>(q);
    uint32_t const lo    = static_cast<uint32_t>(uq);
    uint32_t const hi    = static_cast<uint32_t>(uq >> 32);
    uint32_t const old   = atomicAdd(lo_word, lo);
    uint32_t const carry = old > (UINT32_MAX - lo) ? 1U : 0U;
    if (hi + carry != 0)
    {
        atomicAdd(hi_word, hi + carry);
    }
}

inline __device__ void hist_add_shared(hist_int_t *cell, hist_int_t q)
{
    auto *const words = reinterpret_cast<uint32_t *>(cell);
    hist_add_words(words, words + 1, q);
}

inline __device__ uint32_t *plane_words(hist_int_t *sh, uint32_t j, uint32_t stride)
{
    return reinterpret_cast<uint32_t *>(sh +
                                        (static_cast<size_t>(j) * tile_stride(stride)));
}

// perf: Each 32-bin group holds four 32-word planes (g lo, g hi, h lo, h hi),
// so bin b lands in shared bank b mod 32 where the interleaved cell put eight
// bins on one bank. The plane offsets are constants folded into the atomic's
// immediate, which kept hist_tile_kernel<8> at 37 registers where runtime
// plane bases read 94; hist_tile_kernel<16> holds 64 under its launch bound
// with no spills. Same-pod RTX PRO 6000 train time at width 8, 2026-09-06:
// wide depthwise 5.07 s to 4.85 s, tall 3.61 s to 3.32 s over 100 trees.
inline __device__ uint32_t plane_word(uint32_t b)
{
    return ((b & ~k_plane_group_mask) << 2) | (b & k_plane_group_mask);
}

inline __device__ void plane_add(uint32_t *w, uint32_t b, hist_int_t qg, hist_int_t qh)
{
    uint32_t const i = plane_word(b);
    hist_add_words(w + i, w + i + k_plane_group, qg);
    hist_add_words(w + i + (2 * k_plane_group), w + i + (3 * k_plane_group), qh);
}

inline __device__ void plane_add_unit_h(uint32_t *w, uint32_t b, hist_int_t qg)
{
    uint32_t const i = plane_word(b);
    hist_add_words(w + i, w + i + k_plane_group, qg);
    atomicAdd(w + i + (2 * k_plane_group), 1U);
}

inline __device__ hist_int_t plane_cell(uint32_t const *w, uint32_t i)
{
    uint32_t const lo = plane_word(i >> 1) + ((i & 1U) * 2 * k_plane_group);
    return static_cast<hist_int_t>(
        (static_cast<unsigned long long>(w[lo + k_plane_group]) << 32) | w[lo]);
}

template <bool UnitH>
inline __device__ hist_int_t plane_cell_scaled(uint32_t const *w, uint32_t i,
                                               hist_int_t qh)
{
    hist_int_t const v = plane_cell(w, i);
    if constexpr (UnitH)
    {
        return (i & 1U) != 0 ? v * qh : v;
    }
    return v;
}

inline __device__ NodeRows node_rows(uint32_t const *rows, float2 const *gh_ordered,
                                     uint32_t const *row_offsets,
                                     uint32_t const *row_counts, uint32_t node)
{
    uint32_t const offset = row_offsets[node];
    return {rows + offset, gh_ordered + offset, row_counts[node]};
}

inline __device__ void zero_shared(hist_int_t *sh, uint32_t n)
{
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    {
        sh[i] = 0;
    }
    __syncthreads();
}

template <typename RowAt>
__forceinline__ __device__ void fold_gh_absmax(float2 const *gh, uint32_t n,
                                               RowAt row_at, uint2 *absmax)
{
    float          mg   = 0.0F;
    float          mh   = 0.0F;
    uint32_t const span = gridDim.x * blockDim.x;
    for (uint32_t r = (blockIdx.x * blockDim.x) + threadIdx.x; r < n; r += span)
    {
        float2 const row = gh[row_at(r)];
        mg               = fmaxf(mg, fabsf(row.x));
        mh               = fmaxf(mh, fabsf(row.y));
    }
    for (int off = 16; off > 0; off >>= 1)
    {
        mg = fmaxf(mg, __shfl_down_sync(0xffffffffU, mg, off));
        mh = fmaxf(mh, __shfl_down_sync(0xffffffffU, mh, off));
    }
    if ((threadIdx.x & 31U) == 0)
    {
        atomicMax(&absmax->x, __float_as_uint(mg));
        atomicMax(&absmax->y, __float_as_uint(mh));
    }
}

__global__ void gh_absmax_kernel(float2 const *gh, uint32_t n, uint2 *absmax)
{
    fold_gh_absmax(gh, n, [](uint32_t r) { return r; }, absmax);
}

__global__ void gh_absmax_listed_kernel(float2 const *gh, row_id_t const *rows,
                                        uint32_t n, uint2 *absmax)
{
    fold_gh_absmax(gh, n, [rows](uint32_t r) { return rows[r]; }, absmax);
}

inline __device__ float fixed_point_scale(uint32_t absmax_bits, uint32_t n_rows,
                                          double *inv)
{
    double const m = static_cast<double>(__uint_as_float(absmax_bits)) * n_rows;
    if (!(m > 0.0) || !isfinite(m))
    {
        *inv = 0.0;
        return 0.0F;
    }
    int const e = 61 - ilogb(m) < 126 ? 61 - ilogb(m) : 126;
    *inv        = ldexp(1.0, -e);
    return ldexpf(1.0F, e);
}

__global__ void gh_quant_kernel(uint2 const *absmax, uint32_t n_rows, GhQuant *out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
    {
        return;
    }
    GhQuant q{};
    q.scale.x = fixed_point_scale(absmax->x, n_rows, &q.inv.x);
    q.scale.y = fixed_point_scale(absmax->y, n_rows, &q.inv.y);
    q.inv_f   = {static_cast<float>(q.inv.x), static_cast<float>(q.inv.y)};
    *out      = q;
}

inline void launch_gh_quant(float2 const *gh, row_id_t const *listed, uint32_t n,
                            uint2 *absmax, GhQuant *out)
{
    dim3 const grid = strided_grid(n, 1024);
    check(cudaMemset(absmax, 0, sizeof(uint2)), "absmax zero");
    if (listed == nullptr)
    {
        gh_absmax_kernel<<<grid, dim3(k_linear_threads)>>>(gh, n, absmax);
    }
    else
    {
        gh_absmax_listed_kernel<<<grid, dim3(k_linear_threads)>>>(gh, listed, n,
                                                                  absmax);
    }
    check(cudaGetLastError(), "absmax launch");
    gh_quant_kernel<<<dim3(1), dim3(1)>>>(absmax, n, out);
    check(cudaGetLastError(), "quant launch");
}

struct ChunkSpan
{
    uint32_t first, step;
    bool     active;
};

inline __device__ ChunkSpan node_chunks(uint32_t count, uint32_t chunk_rows)
{
    uint32_t const chunks = node_chunk_count(count, chunk_rows, gridDim.z);
    return {.first  = (blockIdx.z * blockDim.x) + threadIdx.x,
            .step   = chunks * blockDim.x,
            .active = blockIdx.z < chunks && blockIdx.z * blockDim.x < count};
}

template <typename BinT>
__global__ void
hist_kernel(BinT const *bins, float2 const *gh_ordered, uint32_t const *rows,
            uint32_t const *row_offsets, uint32_t const *row_counts,
            uint32_t const *features, uint32_t const *n_bins, uint32_t n_rows,
            uint32_t n_feats, uint32_t n_sel, hist_int_t *out, uint32_t stride,
            uint32_t const *out_slot, GhQuant const *quant, uint32_t chunk_rows)
{
    extern __shared__ hist_int_t sh[];
    uint32_t const               f    = features[blockIdx.x];
    uint32_t const               node = blockIdx.y;
    NodeRows const  seg  = node_rows(rows, gh_ordered, row_offsets, row_counts, node);
    ChunkSpan const span = node_chunks(seg.count, chunk_rows);
    if (!span.active)
    {
        return;
    }
    uint32_t const nb = n_bins[f];
    zero_shared(sh, 2 * nb);
    float2 const scale = quant->scale;
    for (uint32_t k = span.first; k < seg.count; k += span.step)
    {
        uint32_t const b = bins[tiled_cell(f, seg.rows[k], n_rows, n_feats)];
        float2 const   v = seg.gh[k];
        hist_add_shared(&sh[pair_off(b)], quantise(v.x, scale.x));
        hist_add_shared(&sh[pair_off(b) + 1], quantise(v.y, scale.y));
    }
    __syncthreads();
    uint32_t const oslot = out_slot != nullptr ? out_slot[node] : node;
    hist_int_t    *o =
        out + (((static_cast<size_t>(oslot) * n_sel) + blockIdx.x) * stride);
    for (uint32_t i = threadIdx.x; i < 2 * nb; i += blockDim.x)
    {
        if (sh[i] != 0)
        {
            hist_add(&o[i], sh[i]);
        }
    }
}

template <size_t Bytes>
inline __device__ void load_words(void const *sp, uint32_t *word)
{
    if constexpr (Bytes == 4)
    {
        word[0] = *static_cast<uint32_t const *>(sp);
    }
    else if constexpr (Bytes == 8)
    {
        uint2 const v = *static_cast<uint2 const *>(sp);
        word[0]       = v.x;
        word[1]       = v.y;
    }
    else
    {
        uint4 const v = *static_cast<uint4 const *>(sp);
        word[0]       = v.x;
        word[1]       = v.y;
        word[2]       = v.z;
        word[3]       = v.w;
    }
}

template <uint32_t W, typename BinT>
inline __device__ void load_strip(BinT const *sp, BinT *strip)
{
    constexpr size_t bytes = W * sizeof(BinT);
    if constexpr (bytes != 4 && bytes != 8 && bytes != 16)
    {
#pragma unroll
        for (uint32_t j = 0; j < W; ++j)
        {
            strip[j] = sp[j];
        }
    }
    else
    {
        constexpr uint32_t per_word = 4 / sizeof(BinT);
        constexpr uint32_t bin_bits = 8 * sizeof(BinT);
        uint32_t           word[bytes / 4];
        load_words<bytes>(sp, word);
#pragma unroll
        for (uint32_t j = 0; j < W; ++j)
        {
            strip[j] =
                static_cast<BinT>(word[j / per_word] >> (bin_bits * (j % per_word)));
        }
    }
}

template <uint32_t W> struct TileBlock
{
    uint32_t t;
    uint32_t node;
    uint32_t f0;
    uint32_t wt;
    uint32_t slot[W];
    bool     any;
};

template <uint32_t W>
inline __device__ TileBlock<W> tile_block(uint32_t const *sel_slot, uint32_t n_feats)
{
    TileBlock<W> tb{};
    tb.t    = blockIdx.x;
    tb.node = blockIdx.y;
    tb.f0   = tb.t * W;
    tb.wt   = tile_strip(tb.t, n_feats);
#pragma unroll
    for (uint32_t j = 0; j < W; ++j)
    {
        tb.slot[j] = j < tb.wt ? sel_slot[tb.f0 + j] : k_not_selected;
        tb.any     = tb.any || tb.slot[j] != k_not_selected;
    }
    return tb;
}

template <uint32_t W> struct TileNode
{
    TileBlock<W> tb;
    NodeRows     seg;
};

template <uint32_t W>
inline __device__ TileNode<W> tile_node(uint32_t const *sel_slot, uint32_t n_feats,
                                        uint32_t const *rows, float2 const *gh_ordered,
                                        uint32_t const *row_offsets,
                                        uint32_t const *row_counts)
{
    TileBlock<W> const tb = tile_block<W>(sel_slot, n_feats);
    return {tb, node_rows(rows, gh_ordered, row_offsets, row_counts, tb.node)};
}

template <uint32_t W, typename BinT>
inline __device__ void load_partial_strip(BinT const *sp, uint32_t wt, BinT *strip)
{
#pragma unroll
    for (uint32_t j = 0; j < W; ++j)
    {
        strip[j] = j < wt ? sp[j] : BinT{};
    }
}

template <uint32_t W, bool Full, typename BinT, typename Visit>
inline __device__ void visit_tile_rows(TileBlock<W> const &tb, BinT const *bins,
                                       uint32_t n_rows, NodeRows const &seg,
                                       float2 scale, uint32_t first, uint32_t step,
                                       Visit visit)
{
    BinT const *tp = bins + (static_cast<size_t>(n_rows) * tb.t * W);
    for (uint32_t k = first; k < seg.count; k += step)
    {
        float2 const     v  = seg.gh[k];
        hist_int_t const qg = quantise(v.x, scale.x);
        hist_int_t const qh = quantise(v.y, scale.y);
        BinT             strip[W];
        if constexpr (Full)
        {
            load_strip<W>(tp + (static_cast<size_t>(seg.rows[k]) * W), strip);
        }
        else
        {
            load_partial_strip<W>(tp + (static_cast<size_t>(seg.rows[k]) * tb.wt),
                                  tb.wt, strip);
        }
#pragma unroll
        for (uint32_t j = 0; j < W; ++j)
        {
            if (tb.slot[j] != k_not_selected)
            {
                visit(j, strip[j], qg, qh);
            }
        }
    }
}

template <uint32_t W, typename BinT, typename Visit>
inline __device__ void visit_tile_rows(TileBlock<W> const &tb, BinT const *bins,
                                       uint32_t n_rows, NodeRows const &seg,
                                       float2 scale, uint32_t first, uint32_t step,
                                       Visit visit)
{
    if (tb.wt == W)
    {
        visit_tile_rows<W, true>(tb, bins, n_rows, seg, scale, first, step, visit);
    }
    else
    {
        visit_tile_rows<W, false>(tb, bins, n_rows, seg, scale, first, step, visit);
    }
}

template <uint32_t W, typename BinT>
inline __device__ void fill_direct(TileBlock<W> const &tb, BinT const *bins,
                                   uint32_t n_rows, NodeRows const &seg, float2 scale,
                                   hist_int_t *o, uint32_t stride)
{
    visit_tile_rows<W>(tb, bins, n_rows, seg, scale, threadIdx.x, blockDim.x,
                       [&](uint32_t j, uint32_t b, hist_int_t qg, hist_int_t qh)
                       {
                           hist_int_t *cell =
                               o + (static_cast<size_t>(tb.slot[j]) * stride) +
                               pair_off(b);
                           hist_add(cell, qg);
                           hist_add(cell + 1, qh);
                       });
}

template <uint32_t W, bool UnitH, typename BinT>
inline __device__ void fill_plane(TileBlock<W> const &tb, BinT const *bins,
                                  uint32_t n_rows, NodeRows const &seg, float2 scale,
                                  uint32_t first, uint32_t step, hist_int_t *sh,
                                  uint32_t stride)
{
    zero_shared(sh, tb.wt * tile_stride(stride));
    visit_tile_rows<W>(tb, bins, n_rows, seg, scale, first, step,
                       [&](uint32_t j, uint32_t b, hist_int_t qg, hist_int_t qh)
                       {
                           if constexpr (UnitH)
                           {
                               plane_add_unit_h(plane_words(sh, j, stride), b, qg);
                           }
                           else
                           {
                               plane_add(plane_words(sh, j, stride), b, qg, qh);
                           }
                       });
    __syncthreads();
}

template <uint32_t W, bool UnitH, typename Cells, typename Emit>
inline __device__ void emit_plane(TileBlock<W> const &tb, hist_int_t *sh,
                                  uint32_t stride, hist_int_t *slot_out, float2 scale,
                                  Cells cells, Emit emit)
{
    hist_int_t const unit_qh = quantise(1.0F, scale.y);
#pragma unroll
    for (uint32_t j = 0; j < W; ++j)
    {
        if (tb.slot[j] != k_not_selected)
        {
            uint32_t const *w = plane_words(sh, j, stride);
            hist_int_t     *o = slot_out + (static_cast<size_t>(tb.slot[j]) * stride);
            uint32_t const  n = cells(j);
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
            {
                emit(&o[i], plane_cell_scaled<UnitH>(w, i, unit_qh));
            }
        }
    }
}

template <uint32_t W, bool UnitH, typename BinT>
__global__ void __launch_bounds__(k_tile_fill_threads)
    hist_tile_kernel(BinT const *bins, float2 const *gh_ordered, uint32_t const *rows,
                     uint32_t const *row_offsets, uint32_t const *row_counts,
                     uint32_t const *sel_slot, uint32_t const *n_bins, uint32_t n_rows,
                     uint32_t n_feats, uint32_t n_sel, hist_int_t *out, uint32_t stride,
                     uint32_t const *out_slot, GhQuant const *quant,
                     uint32_t chunk_rows)
{
    extern __shared__ hist_int_t sh[];
    TileNode<W> const            tn =
        tile_node<W>(sel_slot, n_feats, rows, gh_ordered, row_offsets, row_counts);
    TileBlock<W> const &tb   = tn.tb;
    NodeRows const     &seg  = tn.seg;
    ChunkSpan const     span = node_chunks(seg.count, chunk_rows);
    if (!tb.any || !span.active)
    {
        return;
    }
    float2 const      scale    = quant->scale;
    uint32_t const    oslot    = out_slot != nullptr ? out_slot[tb.node] : tb.node;
    hist_int_t *const slot_out = out + (static_cast<size_t>(oslot) * n_sel * stride);
    if (seg.count < k_min_gpu_rows)
    {
        fill_direct<W>(tb, bins, n_rows, seg, scale, slot_out, stride);
        return;
    }
    fill_plane<W, UnitH>(tb, bins, n_rows, seg, scale, span.first, span.step, sh,
                         stride);
    emit_plane<W, UnitH>(
        tb, sh, stride, slot_out, scale,
        [&](uint32_t j) { return 2 * n_bins[tb.f0 + j]; },
        [](hist_int_t *cell, hist_int_t v)
        {
            if (v != 0)
            {
                hist_add(cell, v);
            }
        });
}

// perf: Small nodes skip the tiled kernel's chunking: below ~512 rows the
// fixed per-(node,feature) zero+merge cost dominates. One block per (tile,
// node) then owns the node's slot, so on the tiled plane it stores every cell
// from shared memory in place of the level memset and the global adds: 0.39 us
// per small row against 0.87 us for the adds at 131k x 16384 on an RTX PRO
// 6000. A single block per node measured 18.8 ms per launch there, 7.6 s of a
// 27.4 s fit, from one SM issuing count x n_sel x 2 atomics.
template <uint32_t W, SmallFill Fill, typename BinT>
__global__ void __launch_bounds__(small_fill_threads(Fill))
    hist_small_kernel(SmallFillArgs<BinT> const a)
{
    extern __shared__ hist_int_t sh[];
    TileNode<W> const   tn = tile_node<W>(a.sel_slot, a.n_feats, a.rows, a.gh_ordered,
                                          a.row_offsets, a.row_counts);
    TileBlock<W> const &tb = tn.tb;
    if (!tb.any)
    {
        return;
    }
    float2 const      scale = a.quant->scale;
    hist_int_t *const slot_out =
        a.out + (static_cast<size_t>(a.out_slot[tb.node]) * a.n_sel * a.stride);
    if constexpr (Fill == SmallFill::direct)
    {
        fill_direct<W>(tb, a.bins, a.n_rows, tn.seg, scale, slot_out, a.stride);
    }
    else
    {
        constexpr bool unit_h = Fill == SmallFill::store_unit_h;
        fill_plane<W, unit_h>(tb, a.bins, a.n_rows, tn.seg, scale, threadIdx.x,
                              blockDim.x, sh, a.stride);
        emit_plane<W, unit_h>(
            tb, sh, a.stride, slot_out, scale, [&](uint32_t) { return a.stride; },
            [](hist_int_t *cell, hist_int_t v) { *cell = v; });
    }
}

constexpr uint32_t k_part_rows_per_thread = 4;
constexpr uint32_t k_part_block           = 256;
constexpr uint32_t k_part_warps           = k_part_block / 32;
constexpr uint32_t k_part_warp_rows       = 32 * k_part_rows_per_thread;
constexpr uint32_t k_part_chunk           = k_part_block * k_part_rows_per_thread;

inline __device__ uint32_t warp_sum_u32(uint32_t v)
{
    for (uint32_t step = 16; step > 0; step /= 2)
    {
        v += __shfl_xor_sync(0xffffffffU, v, step);
    }
    return v;
}

struct PartLane
{
    uint32_t warp;
    uint32_t lane;
    uint32_t first;
};

inline __device__ PartLane part_lane(uint32_t chunk)
{
    uint32_t const warp = threadIdx.x / 32;
    return {warp, threadIdx.x % 32, (chunk * k_part_chunk) + (warp * k_part_warp_rows)};
}

inline __device__ uint32_t part_row(PartLane const &pl, uint32_t j)
{
    return pl.first + (j * 32) + pl.lane;
}

template <typename Fn>
inline __device__ void for_each_lane_row(PartLane const &pl, uint32_t count, Fn fn)
{
#pragma unroll
    for (uint32_t j = 0; j < k_part_rows_per_thread; ++j)
    {
        uint32_t const i = part_row(pl, j);
        if (i < count)
        {
            fn(j, i);
        }
    }
}

struct WarpPrefix
{
    uint32_t before;
    uint32_t total;
};

struct PartShared
{
    uint32_t warp_total[k_part_warps];
    uint32_t tile;
    uint32_t before;
};

inline __device__ WarpPrefix warp_prefix_in_block(PartShared &sh, PartLane const &pl,
                                                  uint32_t v)
{
    v = warp_sum_u32(v);
    if (pl.lane == 0)
    {
        sh.warp_total[pl.warp] = v;
    }
    __syncthreads();
    WarpPrefix p{0, 0};
    for (uint32_t w = 0; w < k_part_warps; ++w)
    {
        uint32_t const c = sh.warp_total[w];
        p.before += w < pl.warp ? c : 0;
        p.total += c;
    }
    return p;
}

inline __device__ bool goes_left_dev(uint32_t b, uint32_t last_bin, uint32_t bin,
                                     uint32_t dl)
{
    if (b == last_bin)
    {
        return dl != 0;
    }
    return b <= bin;
}

enum class PartStatusFlag : uint32_t
{
    aggregate = 1,
    inclusive = 2,
};
constexpr uint32_t k_part_status_flag_bits = 2;

inline __device__ uint32_t part_status_tag(uint32_t epoch, PartStatusFlag flag)
{
    return (epoch << k_part_status_flag_bits) | static_cast<uint32_t>(flag);
}

inline __device__ void part_publish(unsigned long long *word, uint32_t value,
                                    uint32_t epoch, PartStatusFlag flag)
{
    unsigned long long const tag = part_status_tag(epoch, flag);
    atomicExch(word, (tag << 32) | value);
}

struct PartStatus
{
    uint32_t value;
    bool     ready;
    bool     inclusive;
};

inline __device__ PartStatus part_status_read(unsigned long long const *words,
                                              int32_t idx, uint32_t epoch)
{
    if (idx < 0)
    {
        return {0, true, true};
    }
    unsigned long long const w   = __ldcg(words + idx);
    uint32_t const           tag = static_cast<uint32_t>(w >> 32);
    bool const aggregate = tag == part_status_tag(epoch, PartStatusFlag::aggregate);
    bool const inclusive = tag == part_status_tag(epoch, PartStatusFlag::inclusive);
    return {static_cast<uint32_t>(w), aggregate || inclusive, inclusive};
}

inline __device__ uint32_t part_lookback(unsigned long long const *words,
                                         uint32_t epoch, uint32_t chunk, uint32_t lane)
{
    uint32_t prefix = 0;
    int32_t  end    = static_cast<int32_t>(chunk);
    while (true)
    {
        PartStatus const s =
            part_status_read(words, end - 32 + static_cast<int32_t>(lane), epoch);
        uint32_t const inclusive = __ballot_sync(0xffffffffU, s.inclusive);
        uint32_t const ready     = __ballot_sync(0xffffffffU, s.ready);
        uint32_t const from =
            inclusive == 0 ? 0U : static_cast<uint32_t>(31 - __clz(inclusive));
        uint32_t const needed = ~((1U << from) - 1);
        if ((ready & needed) != needed)
        {
            continue;
        }
        prefix += warp_sum_u32(lane >= from ? s.value : 0U);
        if (inclusive != 0)
        {
            return prefix;
        }
        end -= 32;
    }
}

inline __device__ void part_publish_prefix(unsigned long long *words, uint32_t epoch,
                                           uint32_t chunk, uint32_t block_total,
                                           PartLane const &pl, uint32_t *before_out)
{
    if (threadIdx.x == 0 && chunk > 0)
    {
        part_publish(words + chunk, block_total, epoch, PartStatusFlag::aggregate);
    }
    if (pl.warp != 0)
    {
        return;
    }
    uint32_t const before = part_lookback(words, epoch, chunk, pl.lane);
    if (pl.lane != 0)
    {
        return;
    }
    part_publish(words + chunk, before + block_total, epoch, PartStatusFlag::inclusive);
    *before_out = before;
}

inline __device__ void publish_small_child(SmallChildDev const &small,
                                           PartOpDev const &op, uint32_t nl)
{
    if (small.seg == nullptr)
    {
        return;
    }
    uint32_t const nr         = op.count - nl;
    bool const     left_small = nl <= nr;
    *small.seg = BuildSeg{left_small ? op.offset : op.offset + nl, left_small ? nl : nr,
                          small.slot};
}

template <typename BinT, typename Ops>
__global__ void __launch_bounds__(k_part_block)
    partition_kernel(BinT const *bins, uint32_t const *n_bins, uint32_t const *rows_in,
                     float2 const *gh_in, Ops ops, uint32_t n_rows, uint32_t n_feats,
                     uint32_t max_chunks, PartTilesDev tiles, uint32_t *n_left,
                     SmallChildDev small, uint32_t *rows_out, float2 *gh_out)
{
    __shared__ PartShared sh;
    if (threadIdx.x == 0)
    {
        sh.tile = atomicAdd(tiles.counter, 1U) - tiles.base;
    }
    __syncthreads();
    uint32_t const  tile  = sh.tile;
    uint32_t const  chunk = tile % max_chunks;
    uint32_t const  opi   = tile / max_chunks;
    PartOpDev const op    = ops.at(opi);
    uint32_t const  last  = n_bins[op.fid] - 1;
    PartLane const  pl    = part_lane(chunk);
    uint32_t        row[k_part_rows_per_thread];
#pragma unroll
    for (uint32_t j = 0; j < k_part_rows_per_thread; ++j)
    {
        uint32_t const i = part_row(pl, j);
        row[j]           = i < op.count ? rows_in[op.offset + i] : 0;
    }
    BinT bin[k_part_rows_per_thread];
#pragma unroll
    for (uint32_t j = 0; j < k_part_rows_per_thread; ++j)
    {
        bin[j] = part_row(pl, j) < op.count
                     ? bins[tiled_cell(op.fid, row[j], n_rows, n_feats)]
                     : BinT{0};
    }
    uint32_t mask[k_part_rows_per_thread];
    uint32_t mine = 0;
#pragma unroll
    for (uint32_t j = 0; j < k_part_rows_per_thread; ++j)
    {
        bool const l =
            part_row(pl, j) < op.count && goes_left_dev(bin[j], last, op.bin, op.dl);
        mask[j] = __ballot_sync(0xffffffffU, l);
        mine += l ? 1U : 0U;
    }
    WarpPrefix const          wp = warp_prefix_in_block(sh, pl, mine);
    unsigned long long *const words =
        tiles.status + (static_cast<size_t>(opi) * max_chunks);
    part_publish_prefix(words, tiles.epoch, chunk, wp.total, pl, &sh.before);
    __syncthreads();
    if (threadIdx.x == 0 && chunk + 1 == max_chunks)
    {
        uint32_t const nl = sh.before + wp.total;
        n_left[opi]       = nl;
        publish_small_child(small, op, nl);
    }
    uint32_t       lefts   = sh.before + wp.before;
    uint32_t const lane_lt = (1U << pl.lane) - 1;
    uint32_t const end     = op.offset + op.count - 1;
    for_each_lane_row(pl, op.count,
                      [&](uint32_t j, uint32_t i)
                      {
                          uint32_t const here = lefts + __popc(mask[j] & lane_lt);
                          bool const     l    = ((mask[j] >> pl.lane) & 1U) != 0;
                          uint32_t const dst  = l ? op.offset + here : end - (i - here);
                          rows_out[dst]       = row[j];
                          gh_out[dst]         = gh_in[op.offset + i];
                          lefts += __popc(mask[j]);
                      });
}

struct DrawMasks
{
    uint32_t mask[k_part_rows_per_thread];
    uint32_t mine;
};

struct KeptRows
{
    float const *weights;

    constexpr bool has(uint32_t row) const
    {
        return weights[row] != 0.0F;
    }
};

template <typename Draw>
inline __device__ DrawMasks draw_masks(Draw const &draw, PartLane const &pl,
                                       uint32_t n_rows)
{
    DrawMasks m{};
#pragma unroll
    for (uint32_t j = 0; j < k_part_rows_per_thread; ++j)
    {
        uint32_t const row  = part_row(pl, j);
        bool const     keep = row < n_rows && draw.has(row);
        m.mask[j]           = __ballot_sync(0xffffffffU, keep);
        m.mine += keep ? 1U : 0U;
    }
    return m;
}

template <typename Draw>
__global__ void __launch_bounds__(k_part_block)
    draw_count_kernel(Draw draw, uint32_t n_rows, uint32_t *chunk_kept)
{
    __shared__ PartShared sh;
    PartLane const        pl = part_lane(blockIdx.x);
    DrawMasks const       m  = draw_masks(draw, pl, n_rows);
    WarpPrefix const      wp = warp_prefix_in_block(sh, pl, m.mine);
    if (threadIdx.x == 0)
    {
        chunk_kept[blockIdx.x] = wp.total;
    }
}

template <typename Draw>
__global__ void __launch_bounds__(k_part_block)
    draw_write_kernel(Draw draw, uint32_t n_rows, uint32_t const *chunk_before,
                      uint32_t *rows_out)
{
    __shared__ PartShared sh;
    PartLane const        pl      = part_lane(blockIdx.x);
    DrawMasks const       m       = draw_masks(draw, pl, n_rows);
    WarpPrefix const      wp      = warp_prefix_in_block(sh, pl, m.mine);
    uint32_t              kept    = chunk_before[blockIdx.x] + wp.before;
    uint32_t const        lane_lt = (1U << pl.lane) - 1;
    for_each_lane_row(pl, n_rows,
                      [&](uint32_t j, uint32_t row)
                      {
                          if (((m.mask[j] >> pl.lane) & 1U) != 0)
                          {
                              rows_out[kept + __popc(m.mask[j] & lane_lt)] = row;
                          }
                          kept += __popc(m.mask[j]);
                      });
}

template <typename Draw>
inline uint32_t draw_rows(Draw const &draw, uint32_t n_rows,
                          Staged<uint32_t> &chunk_kept, uint32_t *rows_out)
{
    if (n_rows == 0)
    {
        return 0;
    }
    uint32_t const n_chunks = (n_rows + k_part_chunk - 1) / k_part_chunk;
    chunk_kept.reserve(n_chunks);
    draw_count_kernel<Draw>
        <<<dim3(n_chunks), dim3(k_part_block)>>>(draw, n_rows, chunk_kept.device());
    check(cudaGetLastError(), "draw count launch");
    chunk_kept.fetch(n_chunks);
    uint32_t n_kept = 0;
    for (uint32_t &kept : chunk_kept.host)
    {
        uint32_t const before = n_kept;
        n_kept += kept;
        kept = before;
    }
    chunk_kept.sync();
    draw_write_kernel<Draw><<<dim3(n_chunks), dim3(k_part_block)>>>(
        draw, n_rows, chunk_kept.device(), rows_out);
    check(cudaGetLastError(), "draw write launch");
    return n_kept;
}

constexpr uint32_t k_mvs_block = 256;

struct RunRows
{
    uint32_t first, last;
};

inline __device__ RunRows run_rows(uint32_t n_rows)
{
    uint32_t const first = blockIdx.x * MvsDraw::k_run_rows;
    return {.first = first, .last = min(n_rows, first + MvsDraw::k_run_rows)};
}

template <typename T> inline __device__ T block_total(T *shared, T mine)
{
    shared[threadIdx.x] = mine;
    __syncthreads();
    for (uint32_t half = blockDim.x / 2; half > 0; half >>= 1U)
    {
        if (threadIdx.x < half)
        {
            shared[threadIdx.x] += shared[threadIdx.x + half];
        }
        __syncthreads();
    }
    T const total = shared[0];
    __syncthreads();
    return total;
}

__global__ void __launch_bounds__(k_mvs_block)
    mvs_run_sums_kernel(float2 const *gh, uint32_t n_rows, double2 *run_sums)
{
    __shared__ double shared[k_mvs_block];
    RunRows const     run      = run_rows(n_rows);
    double            abs_grad = 0.0;
    double            hess     = 0.0;
    for (uint32_t row = run.first + threadIdx.x; row < run.last; row += blockDim.x)
    {
        abs_grad += fabs(static_cast<double>(gh[row].x));
        hess += static_cast<double>(gh[row].y);
    }
    double const run_abs_grad = block_total(shared, abs_grad);
    double const run_hess     = block_total(shared, hess);
    if (threadIdx.x == 0)
    {
        run_sums[blockIdx.x] = {run_abs_grad, run_hess};
    }
}

__global__ void mvs_reg_kernel(double2 const *run_sums, uint32_t n_runs, double *reg)
{
    double abs_grad = 0.0;
    double hess     = 0.0;
    for (uint32_t run = 0; run < n_runs; ++run)
    {
        abs_grad += run_sums[run].x;
        hess += run_sums[run].y;
    }
    *reg = MvsDraw::hessian_weight_from(abs_grad, hess);
}

__global__ void __launch_bounds__(k_mvs_block)
    mvs_weigh_kernel(MvsDraw draw, double const *derived_reg, uint32_t n_rows,
                     float2 *gh, float *weights)
{
    __shared__ double   below_sums[k_mvs_block];
    __shared__ uint32_t above_counts[k_mvs_block];
    RunRows const       run = run_rows(n_rows);
    double const reg = draw.reg < 0.0F ? *derived_reg : static_cast<double>(draw.reg);
    double const kept_target =
        static_cast<double>(draw.fraction) * static_cast<double>(run.last - run.first);

    double score_sum = 0.0;
    for (uint32_t row = run.first + threadIdx.x; row < run.last; row += blockDim.x)
    {
        weights[row] = MvsDraw::score(gh[row].x, gh[row].y, reg);
        score_sum += static_cast<double>(weights[row]);
    }
    double   threshold = block_total(below_sums, score_sum) / kept_target;
    uint32_t n_above   = 0;
    for (;;)
    {
        double   below_sum = 0.0;
        uint32_t above     = 0;
        for (uint32_t row = run.first + threadIdx.x; row < run.last; row += blockDim.x)
        {
            if (weights[row] > threshold)
            {
                ++above;
            }
            else
            {
                below_sum += static_cast<double>(weights[row]);
            }
        }
        double const   run_below = block_total(below_sums, below_sum);
        uint32_t const run_above = block_total(above_counts, above);
        if (run_above <= n_above || kept_target <= static_cast<double>(run_above))
        {
            break;
        }
        n_above   = run_above;
        threshold = run_below / (kept_target - static_cast<double>(run_above));
    }

    for (uint32_t row = run.first + threadIdx.x; row < run.last; row += blockDim.x)
    {
        float const weight = draw.weight_at(row, weights[row], threshold);
        weights[row]       = weight;
        if (weight != 0.0F)
        {
            gh[row].x *= weight;
            gh[row].y *= weight;
        }
    }
}

inline void weigh_rows(MvsDraw const &draw, uint32_t n_rows, float2 *gh,
                       DeviceBuffer<double2> &run_sums, DeviceBuffer<double> &reg,
                       float *weights)
{
    uint32_t const n_runs = (n_rows + MvsDraw::k_run_rows - 1) / MvsDraw::k_run_rows;
    reg.reserve(1);
    if (draw.reg < 0.0F)
    {
        run_sums.reserve(n_runs);
        mvs_run_sums_kernel<<<dim3(n_runs), dim3(k_mvs_block)>>>(gh, n_rows,
                                                                 run_sums.data());
        check(cudaGetLastError(), "mvs run sums launch");
        mvs_reg_kernel<<<dim3(1), dim3(1)>>>(run_sums.data(), n_runs, reg.data());
        check(cudaGetLastError(), "mvs reg launch");
    }
    mvs_weigh_kernel<<<dim3(n_runs), dim3(k_mvs_block)>>>(draw, reg.data(), n_rows, gh,
                                                          weights);
    check(cudaGetLastError(), "mvs weigh launch");
}

__global__ void stamp_kernel(uint32_t const *rows, PartOpDev const *segs,
                             uint32_t const *node_ids, uint32_t *leaf_by_row)
{
    PartOpDev const seg = segs[blockIdx.x];
    uint32_t const  id  = node_ids[blockIdx.x];
    for (uint32_t i = threadIdx.x; i < seg.count; i += blockDim.x)
    {
        leaf_by_row[rows[seg.offset + i]] = id;
    }
}

__global__ void zero_slots_kernel(hist_int_t *pool, uint32_t const *slot_ids,
                                  uint32_t id_stride, uint32_t slot_cells)
{
    uint32_t const slot = slot_ids[blockIdx.y * id_stride];
    hist_int_t    *out  = pool + (static_cast<size_t>(slot) * slot_cells);
    uint32_t const span = gridDim.x * blockDim.x;
    for (uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < slot_cells;
         i += span)
    {
        out[i] = 0;
    }
}

template <typename CellT>
inline __device__ CellT *strip_at(CellT *hists, uint32_t slot, uint32_t n_sel,
                                  uint32_t sel, uint32_t stride)
{
    return hists + (((static_cast<size_t>(slot) * n_sel) + sel) * stride);
}

struct CutStrip
{
    hist_int_t const *cells;
    hist_int_t const *small;
    hist_int_t       *store;
};

inline __device__ void prefetch_l2(void const *p)
{
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

constexpr uint32_t k_l2_line_cells = 128 / sizeof(hist_int_t);

inline __device__ void prefetch_strip(hist_int_t const *cells, uint32_t stride)
{
    for (uint32_t i = threadIdx.x * k_l2_line_cells; i < stride;
         i += blockDim.x * k_l2_line_cells)
    {
        prefetch_l2(cells + i);
    }
}

inline __device__ void prefetch_strips(CutStrip const &s, uint32_t stride)
{
    prefetch_strip(s.cells, stride);
    if (s.small != nullptr)
    {
        prefetch_strip(s.small, stride);
    }
}

inline __device__ void derive_strip_range(CutStrip const &s, uint32_t from,
                                          uint32_t stride)
{
    for (uint32_t i = from + threadIdx.x; i < stride; i += blockDim.x)
    {
        s.store[i] = s.cells[i] - s.small[i];
    }
}

inline __device__ CutStrip open_strip(hist_int_t *hists, hist_int_t const *parents,
                                      SiblingDerive const &d, uint32_t slot,
                                      uint32_t n_sel, uint32_t sel, uint32_t stride,
                                      bool store_derived)
{
    hist_int_t *own = strip_at(hists, slot, n_sel, sel, stride);
    if (d.parent_slot == k_not_selected)
    {
        return {.cells = own, .small = nullptr, .store = nullptr};
    }
    return {.cells = strip_at(parents, d.parent_slot, n_sel, sel, stride),
            .small = strip_at(hists, d.small_slot, n_sel, sel, stride),
            .store = store_derived ? own : nullptr};
}

inline __device__ void derive_large_strip(hist_int_t *hists, hist_int_t const *parents,
                                          SiblingDerive const &d, uint32_t slot,
                                          uint32_t n_sel, uint32_t sel, uint32_t stride)
{
    if (d.parent_slot == k_not_selected)
    {
        return;
    }
    derive_strip_range(open_strip(hists, parents, d, slot, n_sel, sel, stride, true), 0,
                       stride);
    __syncwarp();
}

inline __device__ void derive_level_strips(hist_int_t *hists, hist_int_t const *parents,
                                           SiblingDerive const *derive,
                                           uint32_t n_nodes, uint32_t n_sel,
                                           uint32_t sel, uint32_t stride)
{
    if (derive == nullptr)
    {
        return;
    }
    for (uint32_t p = 0; p < n_nodes; ++p)
    {
        derive_large_strip(hists, parents, derive[p], p, n_sel, sel, stride);
    }
}

__global__ void derive_strips_kernel(hist_int_t *hists, hist_int_t const *parents,
                                     SiblingDerive const *derive, uint32_t n_sel,
                                     uint32_t stride)
{
    derive_large_strip(hists, parents, derive[blockIdx.y], blockIdx.y, n_sel,
                       blockIdx.x, stride);
}

struct SplitSumsDev
{
    double gL, hL, gR, hR;
};

inline __device__ SplitSumsDev split_sums_dev(double pg, double ph, double miss_g,
                                              double miss_h, double real_g,
                                              double real_h, int dl)
{
    double const rg = real_g - pg;
    double const rh = real_h - ph;
    return {.gL = dl != 0 ? pg + miss_g : pg,
            .hL = dl != 0 ? ph + miss_h : ph,
            .gR = dl != 0 ? rg : rg + miss_g,
            .hR = dl != 0 ? rh : rh + miss_h};
}

inline __device__ double nan_to_zero(double g)
{
    long long const magnitude = __double_as_longlong(g) & 0x7fffffffffffffffLL;
    return magnitude > 0x7ff0000000000000LL ? 0.0 : g;
}

template <bool k_l1>
inline __device__ double cut_score(double g, double h, double l1, double l2)
{
    double const t = k_l1 ? l1_thresholded(g, l1) : nan_to_zero(g);
    double const d = h + l2;
    return d > 0.0 ? (t * t) / d : 0.0;
}

inline __device__ hist_int_t warp_inclusive_scan(hist_int_t v)
{
    uint32_t const lane = threadIdx.x % 32;
    for (uint32_t o = 1; o < 32; o <<= 1)
    {
        hist_int_t const up = __shfl_up_sync(0xffffffffU, v, static_cast<int>(o));
        if (lane >= o)
        {
            v += up;
        }
    }
    return v;
}

inline __device__ uint32_t bit_reverse5(uint32_t i)
{
    return __brev(i) >> 27;
}

struct ShuffleTreeSum
{
    double p0, p1, p2, p3, p4;

    __device__ double push(uint32_t leaf, double v)
    {
        if ((leaf & 1U) == 0U)
        {
            p0 = v;
            return v;
        }
        v = p0 + v;
        if ((leaf & 2U) == 0U)
        {
            p1 = v;
            return v;
        }
        v = p1 + v;
        if ((leaf & 4U) == 0U)
        {
            p2 = v;
            return v;
        }
        v = p2 + v;
        if ((leaf & 8U) == 0U)
        {
            p3 = v;
            return v;
        }
        v = p3 + v;
        if ((leaf & 16U) == 0U)
        {
            p4 = v;
            return v;
        }
        return p4 + v;
    }
};

struct LevelNode
{
    double miss_g, miss_h, real_g, real_h, node_ps;
};

template <bool k_l1>
inline __device__ LevelNode stage_level_node(hist_int_t const *cells,
                                             double const *node_sums, uint32_t p,
                                             uint32_t nb, double2 inv, double l1,
                                             double l2)
{
    double const g      = node_sums[pair_off(p)];
    double const h      = node_sums[pair_off(p) + 1];
    double const miss_g = static_cast<double>(cells[pair_off(nb - 1)]) * inv.x;
    double const miss_h = static_cast<double>(cells[pair_off(nb - 1) + 1]) * inv.y;
    return {.miss_g  = miss_g,
            .miss_h  = miss_h,
            .real_g  = g - miss_g,
            .real_h  = h - miss_h,
            .node_ps = cut_score<k_l1>(g, h, l1, l2)};
}

inline __device__ int level_missing_dirs(hist_int_t const *hists, uint32_t n_nodes,
                                         uint32_t n_sel, uint32_t f, uint32_t stride,
                                         uint32_t nb)
{
    bool all_empty = true;
    for (uint32_t base = 0; base < n_nodes; base += k_level_find_threads)
    {
        uint32_t const p     = base + threadIdx.x;
        bool           empty = true;
        if (p < n_nodes)
        {
            hist_int_t const *cells = strip_at(hists, p, n_sel, f, stride);
            empty = cells[pair_off(nb - 1)] == 0 && cells[pair_off(nb - 1) + 1] == 0;
        }
        all_empty = all_empty && (__syncthreads_and(empty ? 1 : 0) != 0);
    }
    return all_empty ? 1 : 2;
}

struct LevelPrefixTotals
{
    hist_int_t own_g, own_h, pre_g, pre_h;
};

struct CutSums
{
    hist_int_t g, h;
};

inline __device__ CutSums level_cut_sums(hist_int_t const *cells, bool load, uint32_t b,
                                         uint32_t pass,
                                         LevelPrefixTotals (&tot)[k_level_find_warps])
{
    uint32_t const tid   = threadIdx.x;
    uint32_t const warp  = tid / 32;
    uint32_t const lane  = tid % 32;
    hist_int_t     own_g = load ? cells[pair_off(b)] : 0;
    hist_int_t     own_h = load ? cells[pair_off(b) + 1] : 0;
    hist_int_t     pre_g = 0;
    hist_int_t     pre_h = 0;
    for (uint32_t j = 0; cells != nullptr && j < pass; ++j)
    {
        uint32_t const e = (j * k_level_find_threads) + tid;
        pre_g += cells[pair_off(e)];
        pre_h += cells[pair_off(e) + 1];
    }
    own_g = warp_inclusive_scan(own_g);
    own_h = warp_inclusive_scan(own_h);
    if (pass > 0)
    {
        pre_g = warp_inclusive_scan(pre_g);
        pre_h = warp_inclusive_scan(pre_h);
    }
    if (lane == 31)
    {
        tot[warp] = {.own_g = own_g, .own_h = own_h, .pre_g = pre_g, .pre_h = pre_h};
    }
    __syncthreads();
    CutSums sums = {.g = own_g, .h = own_h};
    for (uint32_t w = 0; w < k_level_find_warps; ++w)
    {
        sums.g += tot[w].pre_g + (w < warp ? tot[w].own_g : 0);
        sums.h += tot[w].pre_h + (w < warp ? tot[w].own_h : 0);
    }
    return sums;
}

inline __device__ FeatBest warp_best_cut(FeatBest best)
{
    for (int off = 16; off > 0; off >>= 1)
    {
        double const og = __shfl_down_sync(0xffffffffU, best.gain, off);
        int const    ob = __shfl_down_sync(0xffffffffU, best.bin, off);
        int const    od = __shfl_down_sync(0xffffffffU, best.dl, off);
        int const    ov = __shfl_down_sync(0xffffffffU, best.valid, off);
        if (feat_better(og, ob, od, ov, best.gain, best.bin, best.dl, best.valid))
        {
            best.gain  = og;
            best.bin   = ob;
            best.dl    = od;
            best.valid = ov;
        }
    }
    return best;
}

// perf: An infeasible node contributes its parent score instead of vetoing
// the level candidate; at depth >= 5 some frontier node is always near-empty
// (invariants: infeasible-node-scores-its-parent).
template <bool k_l1>
inline __device__ double level_cut_score(SplitSumsDev const &s, double node_ps,
                                         CutConst const &cc)
{
    bool const ok = s.hL >= cc.min_child_hess && s.hR >= cc.min_child_hess;
    return ok ? cut_score<k_l1>(s.gL, s.hL, cc.l1, cc.l2) +
                    cut_score<k_l1>(s.gR, s.hR, cc.l1, cc.l2)
              : node_ps;
}

struct NodeCut
{
    double miss_g, miss_h, real_g, real_h, node_score, lo, hi;
    int    mc;
};

template <bool k_l1>
inline __device__ void score_cut_exact(double pg, double ph, uint32_t b, int dl,
                                       NodeCut const &nd, CutConst const &cc,
                                       FeatBest &best)
{
    auto const s =
        split_sums_dev(pg, ph, nd.miss_g, nd.miss_h, nd.real_g, nd.real_h, dl);
    if (s.hL < cc.min_child_hess || s.hR < cc.min_child_hess)
    {
        return;
    }
    if (nd.mc != 0)
    {
        double const wL = bounded_leaf_weight(s.gL, s.hL, cc.l1, cc.l2, nd.lo, nd.hi);
        double const wR = bounded_leaf_weight(s.gR, s.hR, cc.l1, cc.l2, nd.lo, nd.hi);
        if (static_cast<double>(nd.mc) * (wR - wL) < 0.0)
        {
            return;
        }
    }
    double const gain = cut_score<k_l1>(s.gL, s.hL, cc.l1, cc.l2) +
                        cut_score<k_l1>(s.gR, s.hR, cc.l1, cc.l2) - nd.node_score;
    if (!(gain > 0.0 && gain >= cc.min_gain))
    {
        return;
    }
    FeatBest const cand = {.gain  = gain,
                           .gL    = s.gL,
                           .hL    = s.hL,
                           .gR    = s.gR,
                           .hR    = s.hR,
                           .bin   = static_cast<int32_t>(b),
                           .dl    = dl,
                           .valid = 1,
                           .sel   = best.sel};
    if (split_better(cand, best))
    {
        best = cand;
    }
}

inline __device__ FeatBest warp_best_split(FeatBest best)
{
    for (int off = 16; off > 0; off >>= 1)
    {
        FeatBest const o = {.gain  = __shfl_down_sync(0xffffffffU, best.gain, off),
                            .gL    = __shfl_down_sync(0xffffffffU, best.gL, off),
                            .hL    = __shfl_down_sync(0xffffffffU, best.hL, off),
                            .gR    = __shfl_down_sync(0xffffffffU, best.gR, off),
                            .hR    = __shfl_down_sync(0xffffffffU, best.hR, off),
                            .bin   = __shfl_down_sync(0xffffffffU, best.bin, off),
                            .dl    = __shfl_down_sync(0xffffffffU, best.dl, off),
                            .valid = __shfl_down_sync(0xffffffffU, best.valid, off),
                            .sel   = best.sel};
        if (split_better(o, best))
        {
            best = o;
        }
    }
    return best;
}

constexpr float k_inf_f32 = __builtin_inff();

inline __device__ Interval interval_of(double x)
{
    return {.lo = __double2float_rd(x), .hi = __double2float_ru(x)};
}

constexpr float k_two_pow_32 = 4294967296.0F;

inline __device__ float float_below(hist_int_t q)
{
    int32_t const  hi = static_cast<int32_t>(q >> 32);
    uint32_t const lo = static_cast<uint32_t>(q);
    return __fmaf_rd(__int2float_rd(hi), k_two_pow_32, __uint2float_rd(lo));
}

inline __device__ float float_above(hist_int_t q)
{
    int32_t const  hi = static_cast<int32_t>(q >> 32);
    uint32_t const lo = static_cast<uint32_t>(q);
    return __fmaf_ru(__int2float_ru(hi), k_two_pow_32, __uint2float_ru(lo));
}

inline __device__ Interval interval_of(hist_int_t q, float inv)
{
    return {.lo = __fmul_rd(float_below(q), inv), .hi = __fmul_ru(float_above(q), inv)};
}

inline __device__ Interval operator+(Interval a, Interval b)
{
    return {.lo = __fadd_rd(a.lo, b.lo), .hi = __fadd_ru(a.hi, b.hi)};
}

inline __device__ Interval operator-(Interval a, Interval b)
{
    return {.lo = __fsub_rd(a.lo, b.hi), .hi = __fsub_ru(a.hi, b.lo)};
}

inline __device__ Interval square(Interval a)
{
    float const near = a.lo > 0.0f ? a.lo : (a.hi < 0.0f ? -a.hi : 0.0f);
    float const far  = fmaxf(-a.lo, a.hi);
    return {.lo = __fmul_rd(near, near), .hi = __fmul_ru(far, far)};
}

inline __device__ Interval thresholded(Interval g, Interval l1)
{
    float const lo = g.lo > l1.hi ? __fsub_rd(g.lo, l1.hi)
                                  : (g.lo < -l1.lo ? __fadd_rd(g.lo, l1.lo) : 0.0f);
    float const hi = g.hi > l1.lo ? __fsub_ru(g.hi, l1.lo)
                                  : (g.hi < -l1.hi ? __fadd_ru(g.hi, l1.hi) : 0.0f);
    return {.lo = lo, .hi = hi};
}

inline __device__ float quotient_above(float x, float y)
{
    float const q = x / y;
    return q < k_inf_f32 ? __int_as_float(__float_as_int(q) + 1) : q;
}

inline __device__ float quotient_below(float x, float y)
{
    float const q = x / y;
    return q > 0.0f ? __int_as_float(__float_as_int(q) - 1) : 0.0f;
}

template <bool k_l1>
inline __device__ Interval cut_score_bounds(Interval g, Interval h, Interval l1,
                                            Interval l2)
{
    Interval const t  = k_l1 ? thresholded(g, l1) : g;
    Interval const t2 = square(t);
    Interval const d  = h + l2;
    float const    hi =
        d.lo > 0.0f ? quotient_above(t2.hi, d.lo) : (d.hi > 0.0f ? k_inf_f32 : 0.0f);
    float const lo = d.lo > 0.0f ? quotient_below(t2.lo, d.hi) : 0.0f;
    return {.lo = lo, .hi = hi};
}

inline __device__ bool is_finite_dev(double x)
{
    return (__double_as_longlong(x) & 0x7fffffffffffffffLL) < 0x7ff0000000000000LL;
}

struct NodeBounds
{
    Interval real_g, real_h, miss_g, miss_h, node_score, l1, l2;
    Interval min_child_hess, min_gain;
    float    inv_g, inv_h;
    bool     active;
};

__forceinline__ __device__ NodeBounds node_bounds(NodeCut const    &nd,
                                                  NodeScreen const &ns,
                                                  longlong2 miss_q, GhQuant const &q,
                                                  ScreenConst const &c, bool exhaustive)
{
    bool const finite = is_finite_dev(nd.real_g) && is_finite_dev(nd.real_h) &&
                        is_finite_dev(nd.miss_g) && is_finite_dev(nd.miss_h) &&
                        is_finite_dev(nd.node_score);
    float const inv_g = q.inv_f.x;
    float const inv_h = q.inv_f.y;
    bool const  exact_inv =
        static_cast<double>(inv_g) == q.inv.x && static_cast<double>(inv_h) == q.inv.y;
    Interval const miss_g = interval_of(miss_q.x, inv_g);
    Interval const miss_h = interval_of(miss_q.y, inv_h);
    return {.real_g         = ns.sum_grad - miss_g,
            .real_h         = ns.sum_hess - miss_h,
            .miss_g         = miss_g,
            .miss_h         = miss_h,
            .node_score     = ns.score_bounds,
            .l1             = c.l1,
            .l2             = c.l2,
            .min_child_hess = c.min_child_hess,
            .min_gain       = c.min_gain,
            .inv_g          = inv_g,
            .inv_h          = inv_h,
            .active         = !exhaustive && finite && exact_inv};
}

struct CutScreen
{
    float upper, certified;
    bool  drop;
};

struct SplitBounds
{
    Interval gL, hL, gR, hR;
};

inline __device__ SplitBounds split_bounds(Interval pg, Interval ph,
                                           NodeBounds const &bounds, int dl)
{
    Interval const rg = bounds.real_g - pg;
    Interval const rh = bounds.real_h - ph;
    return {.gL = dl != 0 ? pg + bounds.miss_g : pg,
            .hL = dl != 0 ? ph + bounds.miss_h : ph,
            .gR = dl != 0 ? rg : rg + bounds.miss_g,
            .hR = dl != 0 ? rh : rh + bounds.miss_h};
}

template <bool k_l1>
inline __device__ CutScreen screen_cut(Interval pg, Interval ph,
                                       NodeBounds const &bounds, int dl, int mc)
{
    SplitBounds const b = split_bounds(pg, ph, bounds, dl);
    bool const        surely_valid =
        b.hL.lo >= bounds.min_child_hess.hi && b.hR.lo >= bounds.min_child_hess.hi;
    bool const surely_invalid =
        b.hL.hi < bounds.min_child_hess.lo || b.hR.hi < bounds.min_child_hess.lo;
    Interval const gain = (cut_score_bounds<k_l1>(b.gL, b.hL, bounds.l1, bounds.l2) +
                           cut_score_bounds<k_l1>(b.gR, b.hR, bounds.l1, bounds.l2)) -
                          bounds.node_score;
    bool const certified =
        surely_valid && mc == 0 && gain.lo > 0.0f && gain.lo >= bounds.min_gain.hi;
    return {.upper     = gain.hi,
            .certified = certified ? gain.lo : 0.0f,
            .drop = surely_invalid || gain.hi <= 0.0f || gain.hi < bounds.min_gain.lo};
}

inline __device__ float warp_max_nonnegative(float v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xffffffffU, __float_as_uint(v)));
#else
    for (int off = 16; off > 0; off >>= 1)
    {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, off));
    }
    return v;
#endif
}

struct Survivors
{
    hist_int_t qg, qh;
    uint32_t   b;
    int        dl;
    uint32_t   n;
};

template <bool k_l1>
__forceinline__ __device__ void flush_survivors(Survivors &sv, double2 inv,
                                                NodeCut const &nd, CutConst const &cc,
                                                FeatBest &best)
{
    if (threadIdx.x < sv.n)
    {
        double const pg = static_cast<double>(sv.qg) * inv.x;
        double const ph = static_cast<double>(sv.qh) * inv.y;
        score_cut_exact<k_l1>(pg, ph, sv.b, sv.dl, nd, cc, best);
    }
    sv.n = 0;
}

inline __device__ void append_survivors(Survivors &sv, uint32_t mask, hist_int_t qg,
                                        hist_int_t qh, uint32_t b, int dl)
{
    uint32_t const   lane = threadIdx.x;
    uint32_t const   cnt  = __popc(mask);
    uint32_t const   nth  = lane >= sv.n ? lane - sv.n + 1 : 1;
    int const        src  = static_cast<int>(__fns(mask, 0, static_cast<int>(nth)));
    hist_int_t const g_in = __shfl_sync(0xffffffffU, qg, src);
    hist_int_t const h_in = __shfl_sync(0xffffffffU, qh, src);
    uint32_t const   b_in = __shfl_sync(0xffffffffU, b, src);
    if (lane >= sv.n && lane < sv.n + cnt)
    {
        sv.qg = g_in;
        sv.qh = h_in;
        sv.b  = b_in;
        sv.dl = dl;
    }
    sv.n += cnt;
}

struct CutPrefix
{
    hist_int_t qg, qh;
};

template <bool k_derived, bool k_store>
inline __device__ longlong2 load_cut(CutStrip const &s, uint32_t b, uint32_t n_cut)
{
    static_assert(sizeof(longlong2) == 2 * sizeof(hist_int_t));
    if (b >= n_cut)
    {
        return longlong2{0, 0};
    }
    longlong2 const p = reinterpret_cast<longlong2 const *>(s.cells)[b];
    if constexpr (!k_derived)
    {
        return p;
    }
    else
    {
        longlong2 const q = reinterpret_cast<longlong2 const *>(s.small)[b];
        longlong2 const d = {p.x - q.x, p.y - q.y};
        if constexpr (k_store)
        {
            reinterpret_cast<longlong2 *>(s.store)[b] = d;
        }
        return d;
    }
}

inline __device__ longlong2 strip_miss(CutStrip const &s, uint32_t nb)
{
    size_t const at   = pair_off(nb - 1);
    longlong2    miss = {s.cells[at], s.cells[at + 1]};
    if (s.small != nullptr)
    {
        miss.x -= s.small[at];
        miss.y -= s.small[at + 1];
    }
    return miss;
}

inline __device__ CutPrefix warp_cut_prefix(longlong2 cut, hist_int_t &carry_g,
                                            hist_int_t &carry_h)
{
    hist_int_t const sg  = warp_inclusive_scan(cut.x);
    hist_int_t const sh_ = warp_inclusive_scan(cut.y);
    CutPrefix const  pre = {.qg = carry_g + sg, .qh = carry_h + sh_};
    carry_g += __shfl_sync(0xffffffffU, sg, 31);
    carry_h += __shfl_sync(0xffffffffU, sh_, 31);
    return pre;
}

template <bool k_l1, bool k_derived, bool k_store>
__forceinline__ __device__ FeatBest sweep_cuts(CutStrip const &s, uint32_t n_cut,
                                               int n_dirs, NodeCut const &nd,
                                               NodeBounds const &bounds, double2 inv,
                                               CutConst const &cc, uint32_t sel)
{
    uint32_t const lane = threadIdx.x;
    FeatBest       best = {};
    best.sel            = static_cast<int32_t>(sel);
    Survivors  sv       = {};
    float      l_star   = 0.0f;
    hist_int_t carry_g  = 0;
    hist_int_t carry_h  = 0;
    longlong2  next     = load_cut<k_derived, k_store>(s, lane, n_cut);
    for (uint32_t base = 0; base < n_cut; base += 32)
    {
        uint32_t const  b   = base + lane;
        longlong2 const cut = next;
        next                = load_cut<k_derived, k_store>(s, b + 32, n_cut);
        CutPrefix const pre = warp_cut_prefix(cut, carry_g, carry_h);
        Interval const  pg  = interval_of(pre.qg, bounds.inv_g);
        Interval const  ph  = interval_of(pre.qh, bounds.inv_h);
        for (int d = 0; d < n_dirs; ++d)
        {
            int const       dl = 1 - d;
            CutScreen const sc = screen_cut<k_l1>(pg, ph, bounds, dl, nd.mc);
            l_star =
                fmaxf(l_star, warp_max_nonnegative(b < n_cut ? sc.certified : 0.0f));
            bool const keep =
                b < n_cut && (!bounds.active || (!sc.drop && !(sc.upper < l_star)));
            uint32_t const mask = __ballot_sync(0xffffffffU, keep);
            if (mask == 0)
            {
                continue;
            }
            if (sv.n + __popc(mask) > 32)
            {
                flush_survivors<k_l1>(sv, inv, nd, cc, best);
            }
            append_survivors(sv, mask, pre.qg, pre.qh, b, dl);
        }
    }
    flush_survivors<k_l1>(sv, inv, nd, cc, best);
    return warp_best_split(best);
}

inline __device__ bool node_sweeps(char const *allowed, size_t oidx, uint32_t nb)
{
    return (allowed == nullptr || allowed[oidx] != 0) && nb >= 2;
}

template <bool k_l1>
__forceinline__ __device__ FeatBest sweep_strip(CutStrip const &s, uint32_t n_cut,
                                                uint32_t stride, int n_dirs,
                                                NodeCut const    &nd,
                                                NodeBounds const &bounds, double2 inv,
                                                CutConst const &cc, uint32_t sel)
{
    if (s.small == nullptr)
    {
        return sweep_cuts<k_l1, false, false>(s, n_cut, n_dirs, nd, bounds, inv, cc,
                                              sel);
    }
    if (s.store == nullptr)
    {
        return sweep_cuts<k_l1, true, false>(s, n_cut, n_dirs, nd, bounds, inv, cc,
                                             sel);
    }
    derive_strip_range(s, static_cast<uint32_t>(pair_off(n_cut)), stride);
    return sweep_cuts<k_l1, true, true>(s, n_cut, n_dirs, nd, bounds, inv, cc, sel);
}

struct FindBlock
{
    uint32_t node;
    uint32_t sel;
};

inline dim3 find_grid(uint32_t n_sel, uint32_t n_nodes)
{
    return {2 * n_sel, (n_nodes + 1) / 2};
}

inline __device__ FindBlock find_block()
{
    return {(2 * blockIdx.y) + (blockIdx.x & 1U), blockIdx.x >> 1};
}

// perf: The finder chain from node_bounds down is forced inline. With two
// find_kernel instantiations the sweep has two callers, loses the
// single-caller inline bonus and is outlined, its NodeCut and NodeBounds
// arguments crossing a 256-byte local frame with 91 STL per kernel on
// sm_87; forced, each kernel is one 22k-line body with a 16 to 24-byte
// frame and 6 to 9 STL, the shape of the single-instantiation finder.
template <bool k_l1>
__forceinline__ __device__ void
find_node(hist_int_t *hists, hist_int_t const *parents, SiblingDerive derive,
          uint32_t slot, double2 total, NodeScreen ns, double2 bound,
          uint32_t const *features, uint32_t const *n_bins, char const *allowed,
          int const *monotone, uint32_t n_sel, uint32_t stride, CutConst const &cc,
          ScreenConst const &screen, FeatBest *out, GhQuant const *quant,
          bool exhaustive, bool store_derived)
{
    auto const [node, sel] = find_block();
    uint32_t const lane    = threadIdx.x;
    CutStrip const strip =
        open_strip(hists, parents, derive, slot, n_sel, sel, stride, store_derived);
    prefetch_strips(strip, stride);
    size_t const oidx = (static_cast<size_t>(node) * n_sel) + sel;
    if (lane == 0)
    {
        out[oidx] = FeatBest{};
    }
    uint32_t const f  = features[sel];
    uint32_t const nb = n_bins[f];
    if (!node_sweeps(allowed, oidx, nb))
    {
        if (strip.store != nullptr)
        {
            derive_strip_range(strip, 0, stride);
        }
        return;
    }
    double2 const    inv    = quant->inv;
    longlong2 const  miss_q = strip_miss(strip, nb);
    double const     miss_g = static_cast<double>(miss_q.x) * inv.x;
    double const     miss_h = static_cast<double>(miss_q.y) * inv.y;
    NodeCut const    nd     = {.miss_g     = miss_g,
                               .miss_h     = miss_h,
                               .real_g     = total.x - miss_g,
                               .real_h     = total.y - miss_h,
                               .node_score = ns.score,
                               .lo         = bound.x,
                               .hi         = bound.y,
                               .mc         = monotone[f]};
    NodeBounds const bounds = node_bounds(nd, ns, miss_q, *quant, screen, exhaustive);
    uint32_t const   n_cut  = nb - 2;
    int const        n_dirs = (miss_q.x == 0 && miss_q.y == 0) ? 1 : 2;

    FeatBest const best =
        sweep_strip<k_l1>(strip, n_cut, stride, n_dirs, nd, bounds, inv, cc, sel);
    if (lane == 0 && best.valid != 0)
    {
        out[oidx] = best;
    }
}

template <typename Nodes>
__global__ void __launch_bounds__(32, 16)
    find_kernel(hist_int_t *hists, hist_int_t const *parents, Nodes nodes,
                uint32_t const *features, uint32_t const *n_bins, char const *allowed,
                int const *monotone, uint32_t n_sel, uint32_t stride, CutConst cc,
                ScreenConst screen, FeatBest *out, GhQuant const *quant,
                bool exhaustive, uint32_t n_nodes, bool store_derived)
{
    uint32_t const node = find_block().node;
    if (node >= n_nodes)
    {
        return;
    }
    SiblingDerive const derive = nodes.derive(node);
    uint32_t const      slot   = nodes.slot(node);
    double2 const       total  = nodes.sum(node);
    NodeScreen const    ns     = nodes.screen(node);
    double2 const       bound  = nodes.bound(node);
    if (cc.l1 == 0.0)
    {
        find_node<false>(hists, parents, derive, slot, total, ns, bound, features,
                         n_bins, allowed, monotone, n_sel, stride, cc, screen, out,
                         quant, exhaustive, store_derived);
        return;
    }
    find_node<true>(hists, parents, derive, slot, total, ns, bound, features, n_bins,
                    allowed, monotone, n_sel, stride, cc, screen, out, quant,
                    exhaustive, store_derived);
}

constexpr uint32_t k_reduce_threads = 256;

inline __device__ bool first_max_better(double gain, uint32_t sel, double best_gain,
                                        uint32_t best_sel)
{
    return sel != k_not_selected &&
           (gain > best_gain || (gain == best_gain && sel < best_sel));
}

__global__ void reduce_kernel(FeatBest const *per_feat, uint32_t n_sel, FeatBest *out)
{
    __shared__ double   gains[k_reduce_threads];
    __shared__ uint32_t sels[k_reduce_threads];
    uint32_t const      node      = blockIdx.x;
    FeatBest const     *row       = per_feat + (static_cast<size_t>(node) * n_sel);
    double              best_gain = 0.0;
    uint32_t            best_sel  = k_not_selected;
    for (uint32_t s = threadIdx.x; s < n_sel; s += blockDim.x)
    {
        if (row[s].valid != 0 && row[s].gain > best_gain)
        {
            best_gain = row[s].gain;
            best_sel  = s;
        }
    }
    gains[threadIdx.x] = best_gain;
    sels[threadIdx.x]  = best_sel;
    __syncthreads();
    for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1)
    {
        if (threadIdx.x < off &&
            first_max_better(gains[threadIdx.x + off], sels[threadIdx.x + off],
                             gains[threadIdx.x], sels[threadIdx.x]))
        {
            gains[threadIdx.x] = gains[threadIdx.x + off];
            sels[threadIdx.x]  = sels[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        out[node] = sels[0] == k_not_selected ? FeatBest{} : row[sels[0]];
    }
}

struct LevelPassSums
{
    double parent, cut[2];
};

struct LevelCut
{
    uint32_t b, pass;
    bool     in;
};

template <bool k_l1>
inline __device__ double level_cut_partial(LevelNode const &nd, CutSums const &sums,
                                           bool live, int dl, double2 inv,
                                           CutConst const &cc)
{
    double const pg = static_cast<double>(sums.g) * inv.x;
    double const ph = static_cast<double>(sums.h) * inv.y;
    auto const   s =
        split_sums_dev(pg, ph, nd.miss_g, nd.miss_h, nd.real_g, nd.real_h, dl);
    return live ? level_cut_score<k_l1>(s, nd.node_ps, cc) : 0.0;
}

template <bool k_l1>
inline __device__ void
stage_level_chunk(LevelNode (&s_node)[k_level_find_threads], hist_int_t const *hists,
                  double const *node_sums, uint32_t base, uint32_t n_nodes,
                  uint32_t n_sel, uint32_t f, uint32_t stride, uint32_t nb, double2 inv,
                  double l1, double l2)
{
    uint32_t const p = base + threadIdx.x;
    __syncthreads();
    if (p < n_nodes)
    {
        s_node[threadIdx.x] = stage_level_node<k_l1>(
            strip_at(hists, p, n_sel, f, stride), node_sums, p, nb, inv, l1, l2);
    }
    __syncthreads();
}

template <bool k_l1>
inline __device__ LevelPassSums
level_pass_sums(hist_int_t const *hists, double const *node_sums,
                LevelNode (&s_node)[k_level_find_threads],
                LevelPrefixTotals (&s_tot)[2][k_level_find_warps], uint32_t f,
                uint32_t n_sel, uint32_t n_nodes, uint32_t stride, uint32_t nb,
                int n_dirs, LevelCut cut, double2 inv, CutConst const &cc)
{
    LevelPassSums  acc = {.parent = 0.0, .cut = {0.0, 0.0}};
    ShuffleTreeSum ps_tree{};
    ShuffleTreeSum cut_tree[2]{};
    for (uint32_t base = 0; base < n_nodes; base += k_level_find_threads)
    {
        stage_level_chunk<k_l1>(s_node, hists, node_sums, base, n_nodes, n_sel, f,
                                stride, nb, inv, cc.l1, cc.l2);
        uint32_t const n_chunk = min(k_level_find_threads, n_nodes - base);
        for (uint32_t i0 = 0; i0 < n_chunk; i0 += 32)
        {
            for (uint32_t i = 0; i < 32; ++i)
            {
                uint32_t const    local  = i0 + bit_reverse5(i);
                uint32_t const    p      = base + local;
                bool const        active = p < n_nodes;
                bool const        live   = active && cut.in;
                LevelNode const   nd     = active ? s_node[local] : LevelNode{};
                hist_int_t const *cells =
                    active ? strip_at(hists, p, n_sel, f, stride) : nullptr;
                CutSums const sums =
                    level_cut_sums(cells, live, cut.b, cut.pass, s_tot[i & 1U]);
                double const t_ps = ps_tree.push(i, nd.node_ps);
                if (i == 31)
                {
                    acc.parent += t_ps;
                }
#pragma unroll
                for (int d = 0; d < 2; ++d)
                {
                    int const    dl = 1 - d;
                    double const cs =
                        d < n_dirs
                            ? level_cut_partial<k_l1>(nd, sums, live, dl, inv, cc)
                            : 0.0;
                    double const t = cut_tree[dl].push(i, cs);
                    if (i == 31)
                    {
                        acc.cut[dl] += t;
                    }
                }
            }
        }
    }
    return acc;
}

inline __device__ FeatBest block_best_cut(FeatBest best,
                                          FeatBest (&s_best)[k_level_find_warps])
{
    uint32_t const warp = threadIdx.x / 32;
    uint32_t const lane = threadIdx.x % 32;
    best                = warp_best_cut(best);
    if (lane == 0)
    {
        s_best[warp] = best;
    }
    __syncthreads();
    for (uint32_t w = 1; w < k_level_find_warps; ++w)
    {
        FeatBest const o = s_best[w];
        if (feat_better(o, best))
        {
            best = o;
        }
    }
    return best;
}

struct LevelFindShared
{
    LevelNode         node[k_level_find_threads];
    LevelPrefixTotals tot[2][k_level_find_warps];
    FeatBest          best[k_level_find_warps];
};

__forceinline__ __device__ FeatBest level_cut_best(double gain, uint32_t bin, int dl,
                                                   int valid)
{
    return {.gain  = gain,
            .gL    = 0.0,
            .hL    = 0.0,
            .gR    = 0.0,
            .hR    = 0.0,
            .bin   = static_cast<int32_t>(bin),
            .dl    = dl,
            .valid = valid,
            .sel   = static_cast<int32_t>(blockIdx.x)};
}

__forceinline__ __device__ LevelCut level_cut_at(uint32_t pass, uint32_t n_cut)
{
    uint32_t const b = (pass * k_level_find_threads) + threadIdx.x;
    return {.b = b, .pass = pass, .in = b < n_cut};
}

__forceinline__ __device__ void offer_level_cut(FeatBest &best, double gain,
                                                LevelCut const &cut, int dl,
                                                double min_gain)
{
    if (cut.in && gain > best.gain && gain >= min_gain)
    {
        best = level_cut_best(gain, cut.b, dl, 1);
    }
}

__forceinline__ __device__ bool
open_level_feature(hist_int_t *hists, hist_int_t const *parents,
                   SiblingDerive const *derive, uint32_t n_nodes, uint32_t n_sel,
                   uint32_t stride, uint32_t nb, FeatBest *out_feat)
{
    derive_level_strips(hists, parents, derive, n_nodes, n_sel, blockIdx.x, stride);
    __syncthreads();
    if (threadIdx.x == 0)
    {
        out_feat[blockIdx.x] = FeatBest{};
    }
    return nb >= 2;
}

__forceinline__ __device__ void
close_level_feature(FeatBest  best, FeatBest (&s_best)[k_level_find_warps],
                    FeatBest *out_feat)
{
    best = block_best_cut(best, s_best);
    if (threadIdx.x == 0)
    {
        out_feat[blockIdx.x] = best;
    }
}

template <bool k_l1>
inline __device__ void
level_find_feature(LevelFindShared &sh, hist_int_t *hists, hist_int_t const *parents,
                   SiblingDerive const *derive, uint32_t const *features,
                   uint32_t const *n_bins, double const *node_sums, uint32_t n_sel,
                   uint32_t n_nodes, uint32_t stride, CutConst const &cc,
                   FeatBest *out_feat, GhQuant const *quant)
{
    uint32_t const f   = blockIdx.x;
    uint32_t const tid = threadIdx.x;
    uint32_t const fid = features[f];
    uint32_t const nb  = n_bins[fid];

    derive_level_strips(hists, parents, derive, n_nodes, n_sel, f, stride);
    __syncthreads();
    if (tid == 0)
    {
        out_feat[f] = FeatBest{};
    }
    if (nb < 2)
    {
        return;
    }
    uint32_t const n_cut  = nb - 2;
    double2 const  inv    = quant->inv;
    int const      n_dirs = level_missing_dirs(hists, n_nodes, n_sel, f, stride, nb);

    FeatBest best = {.gain  = 0.0,
                     .gL    = 0.0,
                     .hL    = 0.0,
                     .gR    = 0.0,
                     .hR    = 0.0,
                     .bin   = 0,
                     .dl    = 0,
                     .valid = 0,
                     .sel   = static_cast<int32_t>(f)};
    for (uint32_t pass = 0; pass * k_level_find_threads < n_cut; ++pass)
    {
        LevelCut const      cut = {.b    = (pass * k_level_find_threads) + tid,
                                   .pass = pass,
                                   .in   = (pass * k_level_find_threads) + tid < n_cut};
        LevelPassSums const sums =
            level_pass_sums<k_l1>(hists, node_sums, sh.node, sh.tot, f, n_sel, n_nodes,
                                  stride, nb, n_dirs, cut, inv, cc);
#pragma unroll
        for (int d = 0; d < 2; ++d)
        {
            int const    dl   = 1 - d;
            double const gain = sums.cut[dl] - sums.parent;
            if (d < n_dirs && cut.in && gain > best.gain && gain >= cc.min_gain)
            {
                best = {.gain  = gain,
                        .gL    = 0,
                        .hL    = 0,
                        .gR    = 0,
                        .hR    = 0,
                        .bin   = static_cast<int32_t>(cut.b),
                        .dl    = dl,
                        .valid = 1,
                        .sel   = static_cast<int32_t>(f)};
            }
        }
    }
    best = block_best_cut(best, sh.best);
    if (tid == 0)
    {
        out_feat[f] = best;
    }
}

__global__ void __launch_bounds__(k_level_find_threads)
    level_find_kernel(hist_int_t *hists, hist_int_t const *parents,
                      SiblingDerive const *derive, uint32_t const *features,
                      uint32_t const *n_bins, double const *node_sums, uint32_t n_sel,
                      uint32_t n_nodes, uint32_t stride, CutConst cc,
                      FeatBest *out_feat, GhQuant const *quant)
{
    __shared__ LevelFindShared sh;
    if (cc.l1 == 0.0)
    {
        level_find_feature<false>(sh, hists, parents, derive, features, n_bins,
                                  node_sums, n_sel, n_nodes, stride, cc, out_feat,
                                  quant);
        return;
    }
    level_find_feature<true>(sh, hists, parents, derive, features, n_bins, node_sums,
                             n_sel, n_nodes, stride, cc, out_feat, quant);
}

inline __device__ void stage_chain_chunk(LevelNode (&s_node)[k_level_find_threads],
                                         hist_int_t const *hists,
                                         double const *node_sums, uint32_t const *order,
                                         uint32_t base, uint32_t n_nodes,
                                         uint32_t n_sel, uint32_t f, uint32_t stride,
                                         uint32_t nb, double2 inv, CutConst const &cc)
{
    uint32_t const k = base + threadIdx.x;
    __syncthreads();
    if (k < n_nodes)
    {
        uint32_t const p    = order[k];
        s_node[threadIdx.x] = stage_level_node<true>(
            strip_at(hists, p, n_sel, f, stride), node_sums, p, nb, inv, cc.l1, cc.l2);
    }
    __syncthreads();
}

struct ChainScan
{
    hist_int_t const *hists;
    double const     *node_sums;
    uint32_t          f, n_sel, n_nodes, stride, nb;
    double2           inv;
    int               direction;
};

inline __device__ double chain_cut_gain(LevelFindShared &sh, ChainScan const &scan,
                                        LevelChainsDev const &chains, LevelCut cut,
                                        int dl, CutConst const &cc)
{
    ScoreLeaf low[k_scored_chain_leaves];
    ScoreLeaf high[k_scored_chain_leaves / 2];
    CutChains grown{.low = low, .high = high};
    double    total = 0.0;
    for (uint32_t base = 0; base < scan.n_nodes; base += k_level_find_threads)
    {
        stage_chain_chunk(sh.node, scan.hists, scan.node_sums, chains.order, base,
                          scan.n_nodes, scan.n_sel, scan.f, scan.stride, scan.nb,
                          scan.inv, cc);
        uint32_t const n_chunk = min(k_level_find_threads, scan.n_nodes - base);
        for (uint32_t local = 0; local < n_chunk; ++local)
        {
            uint32_t const    k  = base + local;
            LevelNode const   nd = sh.node[local];
            hist_int_t const *cells =
                strip_at(scan.hists, chains.order[k], scan.n_sel, scan.f, scan.stride);
            CutSums const sums =
                level_cut_sums(cells, cut.in, cut.b, cut.pass, sh.tot[local & 1U]);
            auto const s =
                split_sums_dev(static_cast<double>(sums.g) * scan.inv.x,
                               static_cast<double>(sums.h) * scan.inv.y, nd.miss_g,
                               nd.miss_h, nd.real_g, nd.real_h, dl);
            grown.push(child_leaves({.gL = s.gL, .hL = s.hL, .gR = s.gR, .hR = s.hR},
                                    cc.l1, cc.l2, cc.min_child_hess),
                       scan.direction);
            if ((k + 1) % chains.chain_len == 0)
            {
                total += grown.finish();
            }
        }
    }
    return grown.any_feasible ? total - chains.parent_score : 0.0;
}

inline __device__ void
level_find_chained_feature(LevelFindShared &sh, hist_int_t *hists,
                           hist_int_t const *parents, SiblingDerive const *derive,
                           uint32_t const *features, uint32_t const *n_bins,
                           double const *node_sums, uint32_t n_sel, uint32_t n_nodes,
                           uint32_t stride, CutConst const &cc, FeatBest *out_feat,
                           GhQuant const *quant, LevelChainsDev const &chains)
{
    uint32_t const f         = blockIdx.x;
    uint32_t const fid       = features[f];
    uint32_t const nb        = n_bins[fid];
    int const      direction = chains.monotone[fid];
    if (chains.tree_constrained == 0 && direction == 0)
    {
        return;
    }
    if (!open_level_feature(hists, parents, derive, n_nodes, n_sel, stride, nb,
                            out_feat))
    {
        return;
    }
    uint32_t const  n_cut  = nb - 2;
    int const       n_dirs = level_missing_dirs(hists, n_nodes, n_sel, f, stride, nb);
    ChainScan const scan   = {.hists     = hists,
                              .node_sums = node_sums,
                              .f         = f,
                              .n_sel     = n_sel,
                              .n_nodes   = n_nodes,
                              .stride    = stride,
                              .nb        = nb,
                              .inv       = quant->inv,
                              .direction = direction};

    FeatBest best = level_cut_best(0.0, 0, 0, 0);
    for (uint32_t pass = 0; pass * k_level_find_threads < n_cut; ++pass)
    {
        LevelCut const cut = level_cut_at(pass, n_cut);
        for (int dl = 1; dl > 1 - n_dirs; --dl)
        {
            offer_level_cut(best, chain_cut_gain(sh, scan, chains, cut, dl, cc), cut,
                            dl, cc.min_gain);
        }
    }
    close_level_feature(best, sh.best, out_feat);
}

__global__ void __launch_bounds__(k_level_find_threads)
    level_find_chained_kernel(hist_int_t *hists, hist_int_t const *parents,
                              SiblingDerive const *derive, uint32_t const *features,
                              uint32_t const *n_bins, double const *node_sums,
                              uint32_t n_sel, uint32_t n_nodes, uint32_t stride,
                              CutConst cc, FeatBest *out_feat, GhQuant const *quant,
                              LevelChainsDev chains)
{
    __shared__ LevelFindShared sh;
    level_find_chained_feature(sh, hists, parents, derive, features, n_bins, node_sums,
                               n_sel, n_nodes, stride, cc, out_feat, quant, chains);
}

__global__ void level_child_sums_kernel(hist_int_t const *hists,
                                        double const *node_sums, FeatBest const *winner,
                                        uint32_t const *features,
                                        uint32_t const *n_bins, uint32_t n_nodes,
                                        uint32_t n_sel, uint32_t stride, double *out4,
                                        GhQuant const *quant)
{
    uint32_t const p = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (p >= n_nodes)
    {
        return;
    }
    FeatBest const b = *winner;
    if (b.valid == 0)
    {
        out4[(4 * p) + 0] = 0.0;
        out4[(4 * p) + 1] = 0.0;
        out4[(4 * p) + 2] = 0.0;
        out4[(4 * p) + 3] = 0.0;
        return;
    }
    auto const        sel   = static_cast<uint32_t>(b.sel);
    uint32_t const    nb    = n_bins[features[sel]];
    hist_int_t const *cells = hists + ((static_cast<size_t>(p) * n_sel + sel) * stride);
    double const      g     = node_sums[pair_off(p)];
    double const      h     = node_sums[pair_off(p) + 1];
    double2 const     inv   = quant->inv;
    double const      miss_g = static_cast<double>(cells[pair_off(nb - 1)]) * inv.x;
    double const      miss_h = static_cast<double>(cells[pair_off(nb - 1) + 1]) * inv.y;
    hist_int_t        pq_g = 0, pq_h = 0;
    for (uint32_t bb = 0; bb <= static_cast<uint32_t>(b.bin); ++bb)
    {
        pq_g += cells[pair_off(bb)];
        pq_h += cells[pair_off(bb) + 1];
    }
    double const pg = static_cast<double>(pq_g) * inv.x;
    double const ph = static_cast<double>(pq_h) * inv.y;
    auto const s = split_sums_dev(pg, ph, miss_g, miss_h, g - miss_g, h - miss_h, b.dl);
    out4[(4 * p) + 0] = s.gL;
    out4[(4 * p) + 1] = s.hL;
    out4[(4 * p) + 2] = s.gR;
    out4[(4 * p) + 3] = s.hR;
}

__global__ void map_leaf_values_kernel(uint32_t const *leaf_by_row,
                                       float const *node_values, uint32_t n_values,
                                       float *values, uint32_t n)
{
    uint32_t const r = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (r >= n)
    {
        return;
    }
    uint32_t const leaf = leaf_by_row[r];
    values[r]           = leaf < n_values ? node_values[leaf] : 0.0F;
}

template <typename Form, bool Weighted>
__global__ void gh_from_scores_kernel(Form form, float const *scores,
                                      float const *labels, float const *weights,
                                      uint32_t n, float2 *gh)
{
    uint32_t const span = gridDim.x * blockDim.x;
    for (uint32_t r = (blockIdx.x * blockDim.x) + threadIdx.x; r < n; r += span)
    {
        float const s = scores[r];
        float const y = labels[r];
        float       g = form.gradient(s, y);
        float       h = form.hessian(s, y);
        if constexpr (Weighted)
        {
            float const w = weights[r];
            g *= w;
            h *= w;
        }
        gh[r] = {.x = g, .y = h};
    }
}

template <typename Form>
inline void gh_from_scores_weighted(Form form, bool weighted, float const *scores,
                                    float const *labels, float const *weights,
                                    uint32_t n, float2 *gh, dim3 grid, dim3 block)
{
    if (weighted)
    {
        gh_from_scores_kernel<Form, true>
            <<<grid, block>>>(form, scores, labels, weights, n, gh);
    }
    else
    {
        gh_from_scores_kernel<Form, false>
            <<<grid, block>>>(form, scores, labels, weights, n, gh);
    }
}

inline void gh_from_scores(DeviceObjective const &objective, bool weighted,
                           float const *scores, float const *labels,
                           float const *weights, uint32_t n, float2 *gh)
{
    dim3 const grid  = strided_grid(n, 1024);
    dim3 const block = dim3(k_linear_threads);
    for_device_form(objective,
                    [&](auto const &form)
                    {
                        gh_from_scores_weighted(form, weighted, scores, labels, weights,
                                                n, gh, grid, block);
                    });
    check(cudaGetLastError(), "gh_from_scores launch");
}

template <typename Form>
__global__ void eval_loss_pass1_kernel(Form form, float const *scores,
                                       float const *labels, uint32_t n, double *partial)
{
    __shared__ double sl[k_linear_threads];
    double            acc = 0.0;
    for (uint32_t r = (blockIdx.x * blockDim.x) + threadIdx.x; r < n;
         r += gridDim.x * blockDim.x)
    {
        acc += form.loss(scores[r], labels[r]);
    }
    sl[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1U)
    {
        if (threadIdx.x < s)
        {
            sl[threadIdx.x] += sl[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        partial[blockIdx.x] = sl[0];
    }
}

inline uint32_t eval_loss_pass1(DeviceObjective const &objective, float const *scores,
                                float const *labels, uint32_t n, double *partial)
{
    dim3 const grid  = strided_grid(n, 1024);
    dim3 const block = dim3(k_linear_threads);
    for_device_form(
        objective, [&](auto const &form)
        { eval_loss_pass1_kernel<<<grid, block>>>(form, scores, labels, n, partial); });
    check(cudaGetLastError(), "eval loss pass1 launch");
    return grid.x;
}

template <typename BinT>
inline __device__ uint32_t leaf_of_row(BinT const *bins, uint32_t const *n_bins,
                                       uint32_t n_rows, uint32_t n_feats,
                                       NodeTableRef nodes, uint32_t r)
{
    uint32_t idx = 0;
    while (nodes.is_leaf[idx] == 0)
    {
        uint32_t const f    = nodes.feature[idx];
        uint32_t const last = n_bins[f] - 1;
        uint32_t const b    = bins[tiled_cell(f, r, n_rows, n_feats)];
        bool const     l =
            (b == last) ? (nodes.default_left[idx] != 0) : (b <= nodes.split_bin[idx]);
        idx = l ? nodes.left[idx] : nodes.right[idx];
    }
    return idx;
}

template <typename BinT>
__global__ void route_add_kernel(BinT const *bins, uint32_t const *n_bins,
                                 uint32_t n_rows, uint32_t n_feats, NodeTableRef nodes,
                                 float lr, float *scores, uint32_t n,
                                 uint32_t const *bin_rows, uint32_t const *score_rows)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= n)
    {
        return;
    }
    uint32_t const r   = mapped_row(bin_rows, k);
    uint32_t const idx = leaf_of_row(bins, n_bins, n_rows, n_feats, nodes, r);
    scores[mapped_row(score_rows, k)] += lr * nodes.value[idx];
}

__global__ void score_shrink_kernel(float *scores, uint32_t n, float factor,
                                    float anchor)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= n)
    {
        return;
    }
    scores[k] = __fadd_rn(anchor, __fmul_rn(factor, __fsub_rn(scores[k], anchor)));
}

inline __device__ uint32_t sortable_bits(float x)
{
    float const    z = x == 0.0F ? 0.0F : x;
    uint32_t const u = __float_as_uint(z);
    return (u & 0x80000000U) != 0U ? ~u : (u | 0x80000000U);
}

inline __device__ float float_of_sortable(uint32_t u)
{
    return __uint_as_float((u & 0x80000000U) != 0U ? (u & 0x7FFFFFFFU) : ~u);
}

template <typename BinT>
__global__ void route_leaf_kernel(BinT const *bins, uint32_t const *n_bins,
                                  uint32_t n_rows, uint32_t n_feats, NodeTableRef nodes,
                                  uint32_t n, uint32_t const *rows, uint32_t *leaf_ids)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= n)
    {
        return;
    }
    leaf_ids[k] =
        leaf_of_row(bins, n_bins, n_rows, n_feats, nodes, mapped_row(rows, k));
}

inline __device__ uint32_t select_shift(uint32_t pass)
{
    return k_select_shift_bits * (k_select_passes - 1U - pass);
}

inline __device__ uint32_t select_digit(uint32_t key, uint32_t pass)
{
    return (key >> select_shift(pass)) & (k_select_digits - 1U);
}

inline __device__ bool select_prefix_holds(uint32_t key, uint32_t prefix, uint32_t pass)
{
    uint32_t const settled = k_select_shift_bits * pass;
    return settled == 0U || (key >> (32U - settled)) == (prefix >> (32U - settled));
}

inline __device__ float residual_of(float const *labels, float const *scores,
                                    uint32_t r)
{
    return labels[r] - scores[r];
}

__global__ void renew_count_kernel(uint32_t const *leaf_ids, float const *labels,
                                   float const *scores, uint32_t n,
                                   uint32_t const *rows, LeafSelect const *select,
                                   uint32_t pass, uint32_t *hist)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= n)
    {
        return;
    }
    uint32_t const leaf = leaf_ids[k];
    uint32_t const key =
        sortable_bits(residual_of(labels, scores, mapped_row(rows, k)));
    if (select_prefix_holds(key, select[leaf].prefix, pass))
    {
        atomicAdd(&hist[(leaf * k_select_digits) + select_digit(key, pass)], 1U);
    }
}

// sync: every thread loads select[node] ahead of this __syncthreads, and the
// thread that owns the selected digit stores it after the scan. A load placed
// after the scan can read the narrowed select and claim a second digit.
template <typename SelectT>
__forceinline__ __device__ SelectT select_ahead_of_scan(SelectT const *select,
                                                        uint32_t       node)
{
    SelectT const s = select[node];
    __syncthreads();
    return s;
}

inline __device__ float clamped_deviation(float residual, float q, float delta)
{
    return fminf(fmaxf(residual - q, -delta), delta);
}

inline __device__ float fenced_leaf_value(float v, NodeTableRef nodes, uint32_t node)
{
    return static_cast<float>(
        fmin(fmax(static_cast<double>(v), nodes.lo[node]), nodes.hi[node]));
}

__global__ void renew_narrow_kernel(uint32_t *hist, uint32_t pass, double alpha,
                                    NodeTableRef nodes, LeafSelect *select)
{
    __shared__ uint32_t scan[k_select_digits];
    uint32_t const      node = blockIdx.x;
    uint32_t const      d    = threadIdx.x;
    if (nodes.is_leaf[node] == 0)
    {
        return;
    }
    uint32_t *const row   = hist + (static_cast<size_t>(node) * k_select_digits);
    uint32_t const  count = row[d];
    row[d]                = 0;
    scan[d]               = count;
    LeafSelect s          = select_ahead_of_scan(select, node);
    for (uint32_t off = 1; off < k_select_digits; off <<= 1U)
    {
        uint32_t const add = d >= off ? scan[d - off] : 0U;
        __syncthreads();
        scan[d] += add;
        __syncthreads();
    }
    uint32_t const below = scan[d] - count;
    if (pass == 0)
    {
        s.count = scan[k_select_digits - 1];
        if (s.count == 0)
        {
            return;
        }
        long long const want = llround(alpha * static_cast<double>(s.count - 1));
        s.rank = static_cast<uint32_t>(min(static_cast<long long>(s.count - 1), want));
    }
    if (count != 0 && below <= s.rank && s.rank < below + count)
    {
        s.prefix |= d << select_shift(pass);
        s.rank -= below;
        select[node] = s;
    }
}

__global__ void renew_huber_kernel(uint32_t const *leaf_ids, float const *labels,
                                   float const *scores, uint32_t n,
                                   uint32_t const *rows, LeafSelect const *select,
                                   float delta, double scale, unsigned long long *sums)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= n)
    {
        return;
    }
    uint32_t const leaf = leaf_ids[k];
    float const    q    = float_of_sortable(select[leaf].prefix);
    float const    dev =
        clamped_deviation(residual_of(labels, scores, mapped_row(rows, k)), q, delta);
    long long const fixed = llround(static_cast<double>(dev) * scale);
    atomicAdd(&sums[leaf], static_cast<unsigned long long>(fixed));
}

__global__ void renew_values_kernel(LeafSelect const         *select,
                                    unsigned long long const *sums, bool huber,
                                    double scale, NodeTableRef nodes, uint32_t n_nodes,
                                    float *values)
{
    uint32_t const node = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (node >= n_nodes || nodes.is_leaf[node] == 0 || select[node].count == 0)
    {
        return;
    }
    float v = float_of_sortable(select[node].prefix);
    if (huber)
    {
        double const sum = static_cast<double>(static_cast<long long>(sums[node]));
        v += static_cast<float>(sum / scale / static_cast<double>(select[node].count));
    }
    values[node] = fenced_leaf_value(v, nodes, node);
}

inline __host__ __device__ bool positive_finite_weight(float w)
{
    return w > 0.0F && w <= FLT_MAX;
}

inline __device__ unsigned long long fixed_weight(float w, double scale)
{
    return static_cast<unsigned long long>(ceil(static_cast<double>(w) * scale));
}

inline __device__ int bit_width(unsigned long long x)
{
    return 64 - __clzll(static_cast<long long>(x));
}

inline __host__ __device__ double huber_sum_scale(int total_bits, float delta)
{
    return ldexp(1.0, k_fixed_sum_bits - total_bits) / static_cast<double>(delta);
}

inline __device__ bool weighted_leaf_renews(NodeTableRef nodes, uint32_t n_nodes,
                                            WeightedLeafSelect const *select,
                                            uint32_t                  node)
{
    return node < n_nodes && nodes.is_leaf[node] != 0 && select[node].count != 0;
}

__global__ void renew_weight_totals_kernel(WeightedLeafRows in, double plane_scale,
                                           WeightedLeafSelect *select)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= in.n)
    {
        return;
    }
    float const w = in.weights[mapped_row(in.rows, k)];
    if (positive_finite_weight(w))
    {
        uint32_t const leaf = in.leaf_ids[k];
        atomicAdd(&select[leaf].count, 1U);
        atomicAdd(&select[leaf].plane_total, fixed_weight(w, plane_scale));
        atomicMax(&select[leaf].top_weight_bits, __float_as_uint(w));
    }
}

__global__ void renew_weight_scale_kernel(NodeTableRef nodes, uint32_t n_nodes,
                                          int plane_exp, WeightedLeafSelect *select)
{
    uint32_t const node = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (weighted_leaf_renews(nodes, n_nodes, select, node))
    {
        WeightedLeafSelect &s       = select[node];
        int                 top_exp = 0;
        frexpf(__uint_as_float(s.top_weight_bits), &top_exp);
        int const total_exp = plane_exp + k_leaf_weight_bits - bit_width(s.plane_total);
        int const top_floor = k_leaf_weight_bits - bit_width(s.count) - top_exp;
        s.scale             = ldexp(1.0, max(total_exp, top_floor));
    }
}

__global__ void renew_weighted_count_kernel(WeightedLeafRows          in,
                                            WeightedLeafSelect const *select,
                                            uint32_t pass, unsigned long long *hist)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= in.n)
    {
        return;
    }
    uint32_t const key =
        sortable_bits(residual_of(in.labels, in.scores, mapped_row(in.rows, k)));
    uint32_t const leaf = in.leaf_ids[k];
    if (!select_prefix_holds(key, select[leaf].prefix, pass))
    {
        return;
    }
    float const w = in.weights[mapped_row(in.rows, k)];
    if (positive_finite_weight(w))
    {
        atomicAdd(&hist[(leaf * k_select_digits) + select_digit(key, pass)],
                  fixed_weight(w, select[leaf].scale));
    }
}

__global__ void renew_weighted_narrow_kernel(unsigned long long *hist, uint32_t pass,
                                             double alpha, NodeTableRef nodes,
                                             WeightedLeafSelect *select)
{
    __shared__ unsigned long long scan[k_select_digits];
    uint32_t const                d    = threadIdx.x;
    uint32_t const                node = blockIdx.x;
    if (nodes.is_leaf[node] == 0)
    {
        return;
    }
    unsigned long long *const row =
        hist + (static_cast<size_t>(node) * k_select_digits);
    unsigned long long const cell = row[d];
    row[d]                        = 0;
    scan[d]                       = cell;
    WeightedLeafSelect s          = select_ahead_of_scan(select, node);
    for (uint32_t off = 1; off < k_select_digits; off <<= 1U)
    {
        unsigned long long const add = d >= off ? scan[d - off] : 0ULL;
        __syncthreads();
        scan[d] += add;
        __syncthreads();
    }
    unsigned long long const below = scan[d] - cell;
    unsigned long long const whole = scan[k_select_digits - 1];
    if (pass == 0)
    {
        s.total = whole;
    }
    if (s.count == 0)
    {
        return;
    }
    WeightedQuantile const   quantile{.mean_weight = static_cast<double>(s.total) /
                                                   static_cast<double>(s.count),
                                      .rank = alpha * static_cast<double>(s.count - 1)};
    unsigned long long const before = s.settled + below;
    bool const               last   = scan[d] == whole;
    if (cell != 0 && !quantile.bounded_by(static_cast<double>(before)) &&
        (quantile.bounded_by(static_cast<double>(before + cell)) || last))
    {
        s.prefix |= d << select_shift(pass);
        s.settled    = before;
        select[node] = s;
    }
}

__global__ void renew_weighted_huber_scale_kernel(NodeTableRef nodes, uint32_t n_nodes,
                                                  float               delta,
                                                  WeightedLeafSelect *select)
{
    uint32_t const node = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (weighted_leaf_renews(nodes, n_nodes, select, node))
    {
        select[node].huber_scale =
            huber_sum_scale(bit_width(select[node].total), delta);
    }
}

__global__ void renew_weighted_huber_kernel(WeightedLeafRows          in,
                                            WeightedLeafSelect const *select,
                                            float delta, unsigned long long *sums)
{
    uint32_t const k = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (k >= in.n)
    {
        return;
    }
    float const residual = residual_of(in.labels, in.scores, mapped_row(in.rows, k));
    float const w        = in.weights[mapped_row(in.rows, k)];
    if (!positive_finite_weight(w))
    {
        return;
    }
    uint32_t const            leaf = in.leaf_ids[k];
    WeightedLeafSelect const &s    = select[leaf];
    float const               q    = float_of_sortable(s.prefix);
    float const               dev  = clamped_deviation(residual, q, delta);
    double const              weighted =
        static_cast<double>(fixed_weight(w, s.scale)) * static_cast<double>(dev);
    long long const term = llround(weighted * s.huber_scale);
    atomicAdd(&sums[leaf], static_cast<unsigned long long>(term));
}

__global__ void renew_weighted_values_kernel(WeightedLeafSelect const *select,
                                             unsigned long long const *sums, bool huber,
                                             NodeTableRef nodes, uint32_t n_nodes,
                                             float *values)
{
    uint32_t const node = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (!weighted_leaf_renews(nodes, n_nodes, select, node))
    {
        return;
    }
    float v = float_of_sortable(select[node].prefix);
    if (huber)
    {
        WeightedLeafSelect const &s = select[node];
        double const sum = static_cast<double>(static_cast<long long>(sums[node]));
        v += static_cast<float>(sum / s.huber_scale / static_cast<double>(s.total));
    }
    values[node] = fenced_leaf_value(v, nodes, node);
}

// perf: Identity row list built on device: full-data fits
// never ship the 64MB identity permutation over the bus or build it on host.
__global__ void iota_kernel(uint32_t *out, uint32_t n)
{
    uint32_t const i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i < n)
    {
        out[i] = i;
    }
}

__global__ void sum_gh_pass1_kernel(float2 const *gh, uint32_t n, double2 *partial)
{
    __shared__ double sg[k_linear_threads];
    __shared__ double sh[k_linear_threads];
    double            g = 0.0;
    double            h = 0.0;
    for (uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
    {
        g += gh[i].x;
        h += gh[i].y;
    }
    sg[threadIdx.x] = g;
    sh[threadIdx.x] = h;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1U)
    {
        if (threadIdx.x < s)
        {
            sg[threadIdx.x] += sg[threadIdx.x + s];
            sh[threadIdx.x] += sh[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        partial[blockIdx.x] = {sg[0], sh[0]};
    }
}

__global__ void sum_gh_pass2_kernel(double2 const *partial, uint32_t n_blocks,
                                    double2 *out)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        double g = 0.0;
        double h = 0.0;
        for (uint32_t b = 0; b < n_blocks; ++b)
        {
            g += partial[b].x;
            h += partial[b].y;
        }
        *out = {g, h};
    }
}

// NOLINTEND(bugprone-easily-swappable-parameters,cppcoreguidelines-avoid-c-arrays,cppcoreguidelines-pro-bounds-pointer-arithmetic,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-non-const-global-variables,cppcoreguidelines-pro-bounds-array-to-pointer-decay,readability-function-cognitive-complexity,readability-identifier-naming)

} // namespace
} // namespace bonsai
