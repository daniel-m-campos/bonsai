
#include "bonsai/config/errors.hpp"
#include "bonsai/config/tree_config.hpp"
#include "bonsai/cuda/histogram_engine.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/histogram.hpp"
#include "bonsai/monotone.hpp"
#include "bonsai/parallel.hpp"
#include "bonsai/split.hpp"
#include "bonsai/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <format>
#include <limits>
#include <mdspan>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
#include <vector_types.h>

#include "device_buffer.cuh"
#include "device_context.cuh"
#include "kernels.cuh"

namespace bonsai
{
namespace cuda_detail
{

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,bugprone-easily-swappable-parameters)

namespace
{

constexpr uint32_t k_sum_blocks      = 64;
constexpr uint32_t k_slot_stream_cap = 256;

dim3 slot_stream_grid(uint32_t slot_cells, uint32_t n_slots)
{
    return dim3(std::clamp<uint32_t>(covering_blocks(slot_cells), 1, k_slot_stream_cap),
                n_slots);
}

Interval bracket(double x)
{
    float const nearest = static_cast<float>(x);
    float const inf     = std::numeric_limits<float>::infinity();
    return {.lo = static_cast<double>(nearest) > x ? std::nextafter(nearest, -inf)
                                                   : nearest,
            .hi = static_cast<double>(nearest) < x ? std::nextafter(nearest, inf)
                                                   : nearest};
}

CutConst cut_const(TreeConfig const &config)
{
    return {.l1             = config.lambda_l1,
            .l2             = config.lambda_l2,
            .min_child_hess = config.min_child_hess,
            .min_gain       = config.min_gain_to_split};
}

ScreenConst screen_const(TreeConfig const &config)
{
    return {.l1             = bracket(config.lambda_l1),
            .l2             = bracket(config.lambda_l2),
            .min_child_hess = bracket(config.min_child_hess),
            .min_gain       = bracket(config.min_gain_to_split)};
}

NodeScreen node_screen_of(NodeTotals const &sums, TreeConfig const &config)
{
    double const s =
        score(sums.sum_grad, sums.sum_hess, config.lambda_l1, config.lambda_l2);
    return {.score        = s,
            .score_bounds = bracket(s),
            .sum_grad     = bracket(sums.sum_grad),
            .sum_hess     = bracket(sums.sum_hess)};
}

SplitOutput split_of(FeatBest const &b, std::span<uint32_t const> features)
{
    return {.gain = b.gain,
            .feature_id =
                static_cast<feature_id_t>(features[static_cast<size_t>(b.sel)]),
            .bin_id       = static_cast<bin_id_t>(b.bin),
            .default_left = b.dl != 0,
            .valid        = true};
}

void stage_monotone(Staged<int> &monotone, TreeConfig const &config, size_t n_features)
{
    monotone.host.resize(n_features);
    for (feature_id_t f = 0; f < n_features; ++f)
    {
        monotone.host[f] = monotone_constraint_of(config, f);
    }
    monotone.sync();
}

[[noreturn]] void refuse_hist_budget(size_t max_bins, size_t limit)
{
    throw ConfigError(
        "cuda: the widest selected feature has " + std::to_string(max_bins) +
        " bins, so one node histogram needs " +
        std::to_string(hist_shared_bytes(max_bins)) +
        " bytes of shared memory, above this device's " + std::to_string(limit) +
        "-byte limit. Lower bin_mapper.max_bin, or train on the host plane "
        "(device=\"cpu\", or a dispatch.grower_name without the cuda_ prefix).");
}

[[noreturn]] void refuse_leaf_pool(size_t max_slots, size_t n_selected, size_t max_bins)
{
    throw ConfigError(
        "cuda_leafwise: a leaf budget of " + std::to_string(max_slots) +
        " leaves over " + std::to_string(n_selected) + " features at " +
        std::to_string(max_bins) +
        " bins needs a histogram pool larger than a quarter of this device's free "
        "memory. Lower tree.max_leaves or bin_mapper.max_bin, or train on the host "
        "plane (device=\"cpu\", or a dispatch.grower_name without the cuda_ prefix).");
}

[[noreturn]] void refuse_empty_selection()
{
    throw ConfigError("cuda: this tree selected no features; raise "
                      "tree.feature_fraction, or train on the host plane "
                      "(device=\"cpu\").");
}

template <typename BinT>
__global__ void gather_cols_kernel(BinT const *src, BinT *dst, uint32_t const *keep,
                                   uint32_t const *rows, uint32_t n_rows_src,
                                   uint32_t n_feats_src, uint32_t n_rows_dst,
                                   uint32_t n_feats_dst)
{
    uint32_t const i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= n_rows_dst)
    {
        return;
    }
    uint32_t const t = blockIdx.y;
    uint32_t const w = tile_strip(t, n_feats_dst);
    uint32_t const r = mapped_row(rows, i);
    for (uint32_t j = 0; j < w; ++j)
    {
        uint32_t const f = (t * k_bin_tile_width) + j;
        dst[tiled_cell(f, i, n_rows_dst, n_feats_dst)] =
            src[tiled_cell(keep[f], r, n_rows_src, n_feats_src)];
    }
}

template <typename BinT>
void materialize_tiled(DeviceBuffer<BinT> const &bins, size_t n_rows, size_t n_feats,
                       std::vector<std::vector<BinT>> &out)
{
    out.resize(n_feats);
    for (size_t f = 0; f < n_feats; ++f)
    {
        out[f].resize(n_rows);
    }
    size_t const      chunk = std::max<size_t>(1, (1UL << 22) / k_bin_tile_width);
    std::vector<BinT> staging(chunk * k_bin_tile_width);
    auto const        tiles = tile_count(static_cast<uint32_t>(n_feats));
    for (uint32_t t = 0; t < tiles; ++t)
    {
        size_t const wt   = tile_strip(t, static_cast<uint32_t>(n_feats));
        size_t const base = n_rows * t * k_bin_tile_width;
        for (size_t r0 = 0; r0 < n_rows; r0 += chunk)
        {
            size_t const rows = std::min(chunk, n_rows - r0);
            check(cudaMemcpy(staging.data(), bins.data() + base + (r0 * wt),
                             rows * wt * sizeof(BinT), cudaMemcpyDeviceToHost),
                  "materialize bins");
            for (size_t j = 0; j < wt; ++j)
            {
                auto &col = out[(t * k_bin_tile_width) + j];
                for (size_t r = 0; r < rows; ++r)
                {
                    col[r0 + r] = staging[(r * wt) + j];
                }
            }
        }
    }
}

template <typename BinT> void stage_tiled(Dataset const &dataset, BinT *staging)
{
    size_t const     n_rows  = dataset.plane_n_rows();
    auto const       n_feats = static_cast<uint32_t>(dataset.n_features());
    constexpr size_t block   = 8192;
    parallel::for_each_index(
        (n_rows + block - 1) / block,
        [&](size_t b)
        {
            size_t const r0 = b * block;
            size_t const r1 = std::min(r0 + block, n_rows);
            for (uint32_t f = 0; f < n_feats; ++f)
            {
                dataset.visit_bins(
                    f,
                    [&](auto src)
                    {
                        for (size_t r = r0; r < r1; ++r)
                        {
                            staging[tiled_cell(f, static_cast<uint32_t>(r),
                                               static_cast<uint32_t>(n_rows),
                                               n_feats)] = static_cast<BinT>(src[r]);
                        }
                    });
            }
        });
}

} // namespace

void CudaIngestPlane::materialize(BinColumns &cols) const
{
    if (bins_are_u8)
    {
        materialize_tiled(bins8, n_rows, n_feats, std::get<U8Columns>(cols));
        return;
    }
    materialize_tiled(bins16, n_rows, n_feats, std::get<U16Columns>(cols));
}

std::shared_ptr<IngestPlane const>
CudaIngestPlane::select_columns(std::span<feature_id_t const> keep,
                                std::span<row_id_t const>     rows) const
{
    if (keep.empty() || keep.size() > n_feats)
    {
        return nullptr;
    }
    for (feature_id_t const f : keep)
    {
        if (f >= n_feats)
        {
            return nullptr;
        }
    }
    RowMap const map{rows, n_rows};
    size_t const out_rows = map.n;
    if (out_rows == 0)
    {
        return nullptr;
    }

    std::vector<uint32_t> counts(n_feats);
    check(cudaMemcpy(counts.data(), n_bins.data(), n_feats * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost),
          "select_columns bin counts");
    std::vector<uint32_t> kept_counts(keep.size());
    bool                  u8 = true;
    for (size_t k = 0; k < keep.size(); ++k)
    {
        kept_counts[k] = counts[keep[k]];
        u8             = u8 && kept_counts[k] <= 256;
    }
    if (u8 != bins_are_u8)
    {
        return nullptr;
    }

    auto out         = std::make_shared<CudaIngestPlane>();
    out->bins_are_u8 = bins_are_u8;
    out->tile_w      = tile_w;
    out->n_rows      = out_rows;
    out->n_feats     = keep.size();
    out->n_bins.upload(kept_counts.data(), kept_counts.size());

    DeviceBuffer<uint32_t> d_keep;
    d_keep.upload(keep.data(), keep.size());

    auto const n_dst = static_cast<uint32_t>(out_rows);
    auto const f_dst = static_cast<uint32_t>(keep.size());
    dim3 const grid(covering_blocks(n_dst), tile_count(f_dst));
    auto const launch = [&](auto const *src, auto *dst)
    {
        gather_cols_kernel<<<grid, dim3(k_linear_threads)>>>(
            src, dst, d_keep.data(), map.data(), static_cast<uint32_t>(n_rows),
            static_cast<uint32_t>(n_feats), n_dst, f_dst);
    };
    out->reserve_bins(out_rows * keep.size());
    with_bins(*out, launch);
    check(cudaGetLastError(), "select_columns gather launch");
    check(cudaDeviceSynchronize(), "select_columns gather");
    return out;
}

void CudaDeviceContext::LevelPipeline::fill_done(uint32_t level)
{
    hist_timer.end();
    fill_timed = true;
    fill_level = level;
}

void CudaDeviceContext::LevelPipeline::prof_read(ProfileCounters &prof)
{
    if (!fill_timed)
    {
        return;
    }
    fill_timed = false;
    if (fill_level == 0)
    {
        hist_timer.add_elapsed(prof.root_hist_s);
        return;
    }
    hist_timer.add_elapsed(prof.adv_hist_s);
    ProfileCounters::LevelCounters &c = prof.level(fill_level);
    hist_timer.add_elapsed(c.hist_s);
    small_timer.add_elapsed(c.small_s);
    memset_timer.add_elapsed(prof.adv_memset_s);
}

size_t CudaDeviceContext::LevelPipeline::find_strip_bytes(bool children_read) const
{
    size_t const derived_strips = children_read ? 3 : 2;
    size_t       strips         = 0;
    for (SiblingDerive const &d : derive.host)
    {
        strips += d.parent_slot == k_not_selected ? 1 : derived_strips;
    }
    return strips * slot_cells() * sizeof(hist_int_t);
}

size_t CudaDeviceContext::LevelPipeline::stage_children(
    std::span<CudaHistogramEngine::LevelOp const> ops)
{
    size_t max_rows = 0;
    row_offsets.clear();
    row_counts.clear();
    slots.clear();
    small_offsets.clear();
    small_counts.clear();
    small_slots.clear();
    triples.clear();
    derive.host.assign(2 * ops.size(), k_filled_slot);
    for (CudaHistogramEngine::LevelOp const &op : ops)
    {
        derive.host[op.large_slot] = {.parent_slot = op.parent_slot,
                                      .small_slot  = op.small_slot};
        RowSeg const seg           = next_segs[op.small_slot];
        if (seg.count >= k_min_gpu_rows)
        {
            row_offsets.host.push_back(seg.offset);
            row_counts.host.push_back(seg.count);
            slots.host.push_back(op.small_slot);
            max_rows = std::max<size_t>(max_rows, seg.count);
        }
        else
        {
            small_offsets.host.push_back(seg.offset);
            small_counts.host.push_back(seg.count);
            small_slots.host.push_back(op.small_slot);
        }
        triples.host.push_back(op.parent_slot);
        triples.host.push_back(op.small_slot);
        triples.host.push_back(op.large_slot);
    }
    if (!row_offsets.empty())
    {
        row_offsets.sync();
        row_counts.sync();
        slots.sync();
    }
    if (!small_offsets.empty())
    {
        small_offsets.sync();
        small_counts.sync();
        small_slots.sync();
    }
    triples.sync();
    derive.sync();
    return max_rows;
}

void CudaDeviceContext::LevelPipeline::layout_children(
    std::span<CudaHistogramEngine::PartitionOp const> ops,
    std::span<uint32_t>                               child_counts)
{
    size_t const n = ops.size();
    next_segs.assign(2 * n, RowSeg{});
    for (size_t k = 0; k < n; ++k)
    {
        uint32_t const nl            = nl_dev.host[k];
        uint32_t const parent_offset = part_ops.host[k].offset;
        uint32_t const parent_count  = part_ops.host[k].count;
        next_segs[ops[k].left_slot]  = {parent_offset, nl};
        next_segs[ops[k].right_slot] = {parent_offset + nl, parent_count - nl};
        child_counts[2 * k]          = nl;
        child_counts[(2 * k) + 1]    = parent_count - nl;
    }
}

bool CudaDeviceContext::LevelPipeline::stage_find_inputs(
    std::span<SplitInput const> level, TreeConfig const &config, Dataset const &ds)
{
    size_t const n = level.size();
    stage_level_sums(level);
    node_bounds.host.resize(2 * n);
    node_screen.host.resize(n);
    for (size_t i = 0; i < n; ++i)
    {
        node_bounds.host[2 * i]       = level[i].lo;
        node_bounds.host[(2 * i) + 1] = level[i].hi;
        node_screen.host[i]           = node_screen_of(level[i].sums, config);
    }
    node_bounds.sync();
    node_screen.sync();
    bool const any_mask = stage_allowed(level);
    stage_monotone(monotone, config, ds.n_features());
    return any_mask;
}

bool CudaDeviceContext::LevelPipeline::stage_allowed(std::span<SplitInput const> nodes)
{
    allowed.host.clear();
    if (std::ranges::all_of(nodes,
                            [](SplitInput const &s) { return s.allowed.empty(); }))
    {
        return false;
    }
    size_t const n = nodes.size();
    allowed.host.resize(n * n_selected);
    for (size_t i = 0; i < n; ++i)
    {
        for (uint32_t s = 0; s < n_selected; ++s)
        {
            allowed.host[(i * n_selected) + s] =
                nodes[i].allowed.empty() ? char{1} : nodes[i].allowed[features.host[s]];
        }
    }
    allowed.sync();
    return true;
}

void CudaDeviceContext::LevelPipeline::unpack_splits(std::span<SplitInput const> level,
                                                     TreeConfig const           &config,
                                                     std::span<FeatBest const>   best,
                                                     std::span<SplitOutput>      out,
                                                     std::span<NodeTotals> child_sums)
{
    for (size_t i = 0; i < level.size(); ++i)
    {
        FeatBest const &b = best[i];
        bool const      eligible =
            level[i].row_count >= 2 * static_cast<size_t>(config.min_data_in_leaf);
        if (b.valid == 0 || !eligible)
        {
            out[i]                  = {};
            child_sums[2 * i]       = {};
            child_sums[(2 * i) + 1] = {};
            continue;
        }
        out[i]                  = split_of(b, features.host);
        child_sums[2 * i]       = {.sum_grad = b.gL, .sum_hess = b.hL};
        child_sums[(2 * i) + 1] = {.sum_grad = b.gR, .sum_hess = b.hR};
    }
}

void CudaDeviceContext::LevelPipeline::stage_level_sums(
    std::span<SplitInput const> level)
{
    node_sums.host.resize(2 * level.size());
    for (size_t i = 0; i < level.size(); ++i)
    {
        node_sums.host[2 * i]       = level[i].sums.sum_grad;
        node_sums.host[(2 * i) + 1] = level[i].sums.sum_hess;
    }
    node_sums.sync();
}

namespace
{

template <typename... Kernels>
bool opt_in_dynamic_shared(size_t ceiling, Kernels... kernels)
{
    auto const opt_in = [ceiling](auto kernel)
    {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(ceiling)) == cudaSuccess;
    };
    return (opt_in(kernels) && ...);
}

} // namespace

void CudaDeviceContext::init_shared_limit()
{
    if (shared_probed)
    {
        return;
    }
    shared_probed = true;
    int dev       = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
    {
        return;
    }
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) !=
        cudaSuccess)
    {
        sm_count = 0;
    }
    size_t const ceiling = device_shared_ceiling();
    if (ceiling <= k_max_shared_bytes)
    {
        return;
    }
    if (opt_in_dynamic_shared(
            ceiling, hist_kernel<uint8_t>, hist_kernel<uint16_t>,
            hist_tile_kernel<k_bin_tile_width, false, uint8_t>,
            hist_tile_kernel<k_bin_tile_width, false, uint16_t>,
            hist_tile_kernel<k_bin_tile_width, true, uint8_t>,
            hist_tile_kernel<k_bin_tile_width, true, uint16_t>,
            hist_small_kernel<k_bin_tile_width, SmallFill::store, uint8_t>,
            hist_small_kernel<k_bin_tile_width, SmallFill::store, uint16_t>,
            hist_small_kernel<k_bin_tile_width, SmallFill::store_unit_h, uint8_t>,
            hist_small_kernel<k_bin_tile_width, SmallFill::store_unit_h, uint16_t>))
    {
        shared_limit = ceiling;
    }
    cudaGetLastError();
}

size_t CudaDeviceContext::stage_selection(Dataset const                &ds,
                                          std::span<feature_id_t const> selected)
{
    size_t max_sel_bins = 0;
    for (feature_id_t const fid : selected)
    {
        max_sel_bins = std::max(max_sel_bins, ds.n_bins(fid));
    }
    lvl.n_selected = static_cast<uint32_t>(selected.size());
    lvl.stride     = static_cast<uint32_t>(2 * max_sel_bins);
    lvl.features.assign(selected);
    lvl.sel_slot.host.assign(ds.n_features(), k_not_selected);
    for (uint32_t i = 0; i < selected.size(); ++i)
    {
        lvl.sel_slot.host[selected[i]] = i;
    }
    lvl.sel_slot.sync();
    return max_sel_bins;
}

void CudaDeviceContext::require_hist_fits(size_t max_sel_bins) const
{
    if (lvl.n_selected == 0)
    {
        refuse_empty_selection();
    }
    if (!hist_budget_ok(max_sel_bins))
    {
        refuse_hist_budget(max_sel_bins, shared_limit);
    }
}

void CudaDeviceContext::launch_root_sums(float2 const *gh, uint32_t n)
{
    lvl.sum_partial.reserve(k_sum_blocks);
    lvl.sum_out.reserve(1);
    sum_gh_pass1_kernel<<<dim3(k_sum_blocks), dim3(k_linear_threads)>>>(
        gh, n, lvl.sum_partial.data());
    check(cudaGetLastError(), "root sum pass1 launch");
    sum_gh_pass2_kernel<<<dim3(1), dim3(32)>>>(lvl.sum_partial.data(), k_sum_blocks,
                                               lvl.sum_out.data());
    check(cudaGetLastError(), "root sum pass2 launch");
}

NodeTotals CudaDeviceContext::fetch_root_sums()
{
    double2 sums{};
    check(
        cudaMemcpy(&sums, lvl.sum_out.data(), sizeof(double2), cudaMemcpyDeviceToHost),
        "root sums fetch");
    return {.sum_grad = sums.x, .sum_hess = sums.y};
}

void CudaDeviceContext::finish_kernels_for_profile() const
{
    if (prof_counters.enabled)
    {
        check(cudaDeviceSynchronize(), "profile wait");
    }
}

void CudaDeviceContext::wait_for_profile(ProfileCounters::Lap &lap)
{
    if (!prof_counters.enabled)
    {
        return;
    }
    finish_kernels_for_profile();
    lap(prof_counters.gpu_wait_s);
    lvl.prof_read(prof_counters);
}

void CudaDeviceContext::note_plane(bool tiled, size_t shared)
{
    note_once(plane_noted,
              [&]
              {
                  return std::format(
                      "bin plane is tile-blocked, width {}, {} cells; histogram "
                      "build is {} at {} shared bytes per block, fixed-point int64 "
                      "cells{}, small nodes {}",
                      k_bin_tile_width, data.bins_are_u8 ? "u8" : "u16",
                      tiled ? "tiled" : "one feature per block", shared,
                      unit_hessian() ? ", unit-hessian count plane" : "",
                      tiled ? "stored whole" : "added in place");
              });
}

bool CudaDeviceContext::unit_hessian() const
{
    return resident.armed && !resident.weighted && !grads.weighted_by_draw &&
           unit_hessian_on_device(resident.objective);
}

size_t CudaDeviceContext::tiled_shared_bytes() const
{
    return static_cast<size_t>(k_bin_tile_width) * tile_stride(lvl.stride) *
           sizeof(hist_int_t);
}

bool CudaDeviceContext::tiled_plane() const
{
    return tiled_shared_bytes() <= shared_limit;
}

void CudaDeviceContext::note_quant()
{
    note_once(quant_noted,
              [&]
              {
                  GhQuant q{};
                  check(cudaMemcpy(&q, grads.quant.data(), sizeof(GhQuant),
                                   cudaMemcpyDeviceToHost),
                        "quant fetch");
                  return std::format("fixed-point scale_g=2^{} scale_h=2^{}",
                                     std::ilogb(q.scale.x), std::ilogb(q.scale.y));
              });
}

FillLaunch CudaDeviceContext::launch_hist(uint32_t ds_rows, uint32_t ds_feats,
                                          uint32_t n_nodes, uint32_t max_rows,
                                          float2 const *gh, uint32_t const *rows,
                                          uint32_t const *offsets,
                                          uint32_t const *counts, hist_int_t *out,
                                          uint32_t const *slots)
{
    size_t const tiled_shared   = tiled_shared_bytes();
    size_t const feature_shared = static_cast<size_t>(lvl.stride) * sizeof(hist_int_t);
    bool const   tiled          = tiled_plane();
    note_plane(tiled, tiled ? tiled_shared : feature_shared);
    uint32_t const grid_x  = tiled ? tile_count(ds_feats) : lvl.n_selected;
    uint32_t const by_rows = (max_rows + k_fill_chunk_rows - 1) / k_fill_chunk_rows;
    uint32_t const blocks  = grid_x * n_nodes;
    uint32_t const fill =
        sm_count > 0
            ? ((static_cast<uint32_t>(sm_count) * k_fill_blocks_per_sm) + blocks - 1) /
                  blocks
            : 1;
    uint32_t const   n_chunks = std::clamp<uint32_t>(std::max(by_rows, fill), 1, 64);
    FillLaunch const launched{.grid_x     = grid_x,
                              .n_chunks   = n_chunks,
                              .chunk_rows = std::max<uint32_t>(max_rows / n_chunks, 1)};
    if (tiled)
    {
        dim3 const grid(grid_x, n_nodes, n_chunks);
        dispatch_tiled(
            [&](auto const *bins, auto unit_h)
            {
                hist_tile_kernel<k_bin_tile_width, decltype(unit_h)::value>
                    <<<grid, dim3(k_tile_fill_threads), tiled_shared>>>(
                        bins, gh, rows, offsets, counts, lvl.sel_slot.device(),
                        data.n_bins_ptr(), ds_rows, ds_feats, lvl.n_selected, out,
                        lvl.stride, slots, grads.quant.data(), launched.chunk_rows);
            });
        return launched;
    }
    dim3 const grid(grid_x, n_nodes, n_chunks);
    data.dispatch_bins(
        [&](auto const *bins)
        {
            hist_kernel<<<grid, dim3(256), feature_shared>>>(
                bins, gh, rows, offsets, counts, lvl.features.device(),
                data.n_bins_ptr(), ds_rows, ds_feats, lvl.n_selected, out, lvl.stride,
                slots, grads.quant.data(), launched.chunk_rows);
        });
    return launched;
}

void CudaDeviceContext::ensure_dataset(Dataset const &dataset)
{
    if (auto const &receipt = dataset.ingest_plane();
        receipt && receipt->backend_tag() == cuda_backend_tag())
    {
        auto plane = std::static_pointer_cast<CudaIngestPlane const>(receipt);
        DatasetKey const key{.store   = &dataset.store(),
                             .bins0   = plane.get(),
                             .n_rows  = plane->n_rows,
                             .n_feats = plane->n_feats};
        if (data.adopted == plane && data.key == key)
        {
            return;
        }
        data.adopted           = std::move(plane);
        data.bins_are_u8       = data.adopted->bins_are_u8;
        data.key               = key;
        lvl.root_rows_cached_n = 0;
        return;
    }
    data.adopted      = nullptr;
    void const *first = dataset.n_features() > 0
                            ? dataset.visit_bins(0, [](auto bins) -> void const *
                                                 { return bins.data(); })
                            : nullptr;
    if (data.key == DatasetKey{.store   = &dataset.store(),
                               .bins0   = first,
                               .n_rows  = dataset.plane_n_rows(),
                               .n_feats = dataset.n_features()})
    {
        return;
    }
    auto                  blap = prof_counters.lap();
    std::vector<uint32_t> counts(dataset.n_features());
    for (size_t f = 0; f < dataset.n_features(); ++f)
    {
        counts[f] = static_cast<uint32_t>(dataset.n_bins(f));
    }
    data.bins_are_u8       = dataset.bins_are_u8();
    lvl.root_rows_cached_n = 0;
    size_t const cells     = dataset.n_features() * dataset.plane_n_rows();
    auto const   upload    = [&]<typename BinT>(DeviceBuffer<BinT> &target)
    {
        PinnedBuffer<BinT> staging(cells);
        stage_tiled(dataset, staging.data());
        target.upload(staging.data(), cells);
    };
    if (data.bins_are_u8)
    {
        upload(data.bins8);
    }
    else
    {
        upload(data.bins16);
    }
    data.n_bins.upload(counts.data(), counts.size());
    blap(prof_counters.bins_upload_s);
    data.key = {.store   = &dataset.store(),
                .bins0   = first,
                .n_rows  = dataset.plane_n_rows(),
                .n_feats = dataset.n_features()};
}

void CudaDeviceContext::begin_tree(Dataset const &ds, floats_view grad,
                                   floats_view hess)
{
    ensure_dataset(ds);
    grads.weighted_by_draw = false;
    if (resident.armed)
    {
        auto lap = prof_counters.lap();
        wait_for_profile(lap);
        auto const n = static_cast<uint32_t>(resident.n_rows);
        grads.gh.reserve(resident.n_rows);
        gh_from_scores(resident.objective, resident.weighted, resident.scores_at(),
                       resident.labels_at(),
                       resident.weighted ? resident.weights.data() : nullptr, n,
                       grads.gh.data());
        quantize_over(resident.rows);
        finish_kernels_for_profile();
        lap(prof_counters.obj_kernel_s);
        return;
    }
    auto       lap = prof_counters.lap();
    auto const n   = static_cast<uint32_t>(grad.size());
    grads.grad_raw.upload(grad.data(), grad.size());
    grads.hess_raw.upload(hess.data(), hess.size());
    grads.gh.reserve(grad.size());
    interleave(grads.grad_raw.data(), grads.hess_raw.data(), n, grads.gh.data());
    if (grads.rows_key != ds.fit_identity())
    {
        grads.rows.stage(ds.row_view());
        grads.rows_key = ds.fit_identity();
    }
    quantize_over(grads.rows);
    lap(prof_counters.gh_upload_s);
}

void CudaDeviceContext::quantize_over(RowMap const &fit_rows)
{
    grads.absmax.reserve(1);
    grads.quant.reserve(1);
    launch_gh_quant(grads.gh.data(), fit_rows.data(), static_cast<uint32_t>(fit_rows.n),
                    grads.absmax.data(), grads.quant.data());
}

bool CudaDeviceContext::lists_whole_plane(SplitInput const &root) const
{
    return root.rows.empty() && root.row_count == data.key.n_rows;
}

uint32_t CudaDeviceContext::stage_root_rows(SplitInput const &root, bool identity)
{
    auto const n = static_cast<uint32_t>(identity ? root.row_count : root.rows.size());
    lvl.rows.reserve(n);
    if (!identity)
    {
        lvl.rows.upload(root.rows.data(), root.rows.size());
        return n;
    }
    size_t const bytes = static_cast<size_t>(n) * sizeof(uint32_t);
    if (lvl.root_rows_cached(data.key.n_rows))
    {
        check(cudaMemcpy(lvl.rows.data(), lvl.root_rows.data(), bytes,
                         cudaMemcpyDeviceToDevice),
              "root rows restore");
        return n;
    }
    iota_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(lvl.rows.data(), n);
    check(cudaGetLastError(), "iota launch");
    lvl.root_rows.reserve(n);
    check(cudaMemcpy(lvl.root_rows.data(), lvl.rows.data(), bytes,
                     cudaMemcpyDeviceToDevice),
          "root rows cache");
    lvl.root_rows_cached_n = data.key.n_rows;
    return n;
}

void CudaDeviceContext::require_resident_for_a_draw() const
{
    if (!resident.armed)
    {
        throw std::logic_error(
            "a drawn row selection needs the resident objective armed");
    }
}

uint32_t CudaDeviceContext::stage_drawn_rows(RowDraw const &draw)
{
    require_resident_for_a_draw();
    auto const n_rows = static_cast<uint32_t>(data.key.n_rows);
    lvl.rows.reserve(n_rows);
    ++prof_counters.root_draws;
    return draw_rows(draw, n_rows, lvl.draw_kept, lvl.rows.data());
}

uint32_t CudaDeviceContext::stage_drawn_rows(MvsDraw const &draw)
{
    require_resident_for_a_draw();
    auto const n_rows = static_cast<uint32_t>(data.key.n_rows);
    grads.row_weights.reserve(n_rows);
    weigh_rows(draw, n_rows, grads.gh.data(), grads.run_sums, grads.derived_reg,
               grads.row_weights.data());
    quantize_over(resident.rows);
    grads.weighted_by_draw = true;
    lvl.rows.reserve(n_rows);
    ++prof_counters.root_draws;
    return draw_rows(KeptRows{grads.row_weights.data()}, n_rows, lvl.draw_kept,
                     lvl.rows.data());
}

uint32_t CudaDeviceContext::stage_root_rows(SplitInput const &root,
                                            AnyRowDraw const &draw)
{
    if (auto const *row_draw = std::get_if<RowDraw>(&draw))
    {
        return stage_drawn_rows(*row_draw);
    }
    if (auto const *mvs_draw = std::get_if<MvsDraw>(&draw))
    {
        return stage_drawn_rows(*mvs_draw);
    }
    return stage_root_rows(root, lists_whole_plane(root));
}

void CudaDeviceContext::begin_root(Dataset const &ds, floats_view grad,
                                   floats_view hess, SplitInput &root,
                                   std::span<feature_id_t const> selected,
                                   AnyRowDraw const             &draw)
{
    init_shared_limit();
    require_hist_fits(stage_selection(ds, selected));

    bool const identity =
        std::holds_alternative<std::monostate>(draw) && lists_whole_plane(root);

    auto root_lap = prof_counters.lap();
    lvl.cur_is_a  = true;
    lvl.depth     = 0;
    lvl.cur().reserve_zeroed(lvl.slot_cells(), "zero root slot");
    uint32_t const n = stage_root_rows(root, draw);
    lvl.row_offsets.assign_one(0);
    lvl.row_counts.assign_one(n);
    lvl.slots.assign_one(0);
    lvl.derive.assign_one(k_filled_slot);
    root_lap(prof_counters.root_stage_s);
    if (identity)
    {
        launch_root_sums(grads.gh.data(), n);
    }
    lvl.gh_ordered.reserve(n);
    size_t const partition_rows = std::max<size_t>(n, data.key.n_rows);
    lvl.rows_b.reserve(partition_rows);
    lvl.gh_b.reserve(partition_rows);
    gather(grads.gh.data(), lvl.rows.data(), n, lvl.gh_ordered.data());
    lvl.hist_timer.begin();
    launch_hist(static_cast<uint32_t>(ds.plane_n_rows()),
                static_cast<uint32_t>(ds.n_features()), 1, static_cast<uint32_t>(n),
                lvl.gh_ordered.data(), lvl.rows.data(), lvl.row_offsets.device(),
                lvl.row_counts.device(), lvl.cur().data(), lvl.slots.device());
    check(cudaGetLastError(), "root hist launch");
    lvl.fill_done(0);

    lvl.segs.assign(1, RowSeg{0, n});
    lvl.leaf_by_row.reserve(ds.plane_n_rows());

    auto sums_lap = prof_counters.lap();
    if (identity)
    {
        root.sums      = fetch_root_sums();
        root.row_count = n;
    }
    else if (resident.armed || n == ds.view_n_rows())
    {
        launch_root_sums(lvl.gh_ordered.data(), n);
        root.sums      = fetch_root_sums();
        root.row_count = n;
    }
    else
    {
        double sg = 0.0;
        double sh = 0.0;
        for (row_id_t const r : root.rows)
        {
            sg += grad[r];
            sh += hess[r];
        }
        root.sums      = {.sum_grad = sg, .sum_hess = sh};
        root.row_count = root.rows.size();
    }
    sums_lap(prof_counters.root_sums_s);
    note_quant();
    prof_counters.launched(1);
}

void CudaDeviceContext::launch_stamp(
    std::span<CudaHistogramEngine::LeafStamp const> stamps,
    std::span<RowSeg const> segs, uint32_t const *rows, char const *label)
{
    if (stamps.empty())
    {
        return;
    }
    auto stamp_lap = prof_counters.lap();
    lvl.part_ops.clear();
    lvl.stamp_ids.clear();
    for (CudaHistogramEngine::LeafStamp const &st : stamps)
    {
        lvl.part_ops.host.push_back(
            {segs[st.slot].offset, segs[st.slot].count, 0, 0, 0});
        lvl.stamp_ids.host.push_back(st.node_id);
    }
    lvl.part_ops.sync();
    lvl.stamp_ids.sync();
    stamp_kernel<<<dim3(static_cast<uint32_t>(stamps.size())), dim3(256)>>>(
        rows, lvl.part_ops.device(), lvl.stamp_ids.device(), lvl.leaf_by_row.data());
    check(cudaGetLastError(), label);
    stamp_lap(prof_counters.fin_stamp_s);
}

void CudaDeviceContext::stamp_leaves(
    std::span<CudaHistogramEngine::LeafStamp const> stamps)
{
    launch_stamp(stamps, lvl.segs, lvl.cur_rows().data(), "stamp launch");
}

void CudaDeviceContext::partition_level(
    Dataset const & /*ds*/, std::span<CudaHistogramEngine::PartitionOp const> ops,
    std::span<uint32_t> child_counts)
{
    if (ops.empty())
    {
        lvl.next_segs.clear();
        return;
    }
    auto &prof = prof_counters;
    auto  lap  = prof.lap();

    size_t const n       = ops.size();
    uint32_t     max_cnt = 0;
    lvl.part_ops.clear();
    for (CudaHistogramEngine::PartitionOp const &op : ops)
    {
        RowSeg const parent = lvl.segs[op.parent_slot];
        lvl.part_ops.host.push_back({parent.offset, parent.count, op.feature_id,
                                     op.bin_id, op.default_left ? 1U : 0U});
        max_cnt = std::max(max_cnt, parent.count);
    }
    lvl.part_ops.sync();
    uint32_t const max_chunks =
        std::max(1U, (max_cnt + k_part_chunk - 1) / k_part_chunk);
    lvl.nl_dev.reserve(n);
    lap(prof.part_stage_s);

    uint32_t const     n_tiles = max_chunks * static_cast<uint32_t>(n);
    PartTilesDev const tiles   = lvl.part_tiles.arm(n_tiles);
    lvl.part_timer.begin();
    data.dispatch_bins(
        [&](auto const *bins)
        {
            partition_kernel<<<dim3(n_tiles), dim3(k_part_block)>>>(
                bins, data.n_bins_ptr(), lvl.cur_rows().data(), lvl.cur_gh().data(),
                PartOpTable{lvl.part_ops.device()},
                static_cast<uint32_t>(data.key.n_rows),
                static_cast<uint32_t>(data.key.n_feats), max_chunks, tiles,
                lvl.nl_dev.device(), SmallChildDev{}, lvl.other_rows().data(),
                lvl.other_gh().data());
        });
    check(cudaGetLastError(), "partition launch");
    lvl.part_timer.end();
    lvl.nl_dev.fetch(n);
    lvl.part_timer.add_elapsed(prof.part_kernel_s);
    prof.launched();
    lap(prof.gpu_s);

    lvl.layout_children(ops, child_counts);
}

void CudaDeviceContext::finalize_tree(std::span<float const> node_values,
                                      std::span<float>       values,
                                      std::span<node_id_t>   leaf_ids)
{
    auto       map_lap = prof_counters.lap();
    auto const n       = static_cast<uint32_t>(values.size());
    lvl.epi_node_vals.upload(node_values.data(), node_values.size());
    lvl.epi_values.reserve(values.size());
    map_leaf_values_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(
        lvl.leaf_by_row.data(), lvl.epi_node_vals.data(),
        static_cast<uint32_t>(node_values.size()), lvl.epi_values.data(), n);
    check(cudaGetLastError(), "epilogue map launch");
    map_lap(prof_counters.fin_map_s);
    auto flap = prof_counters.lap();
    if (prof_counters.enabled)
    {
        check(cudaDeviceSynchronize(), "epilogue wait");
        flap(prof_counters.fin_wait_s);
        lvl.prof_read(prof_counters);
    }
    check(cudaMemcpy(leaf_ids.data(), lvl.leaf_by_row.data(),
                     leaf_ids.size() * sizeof(node_id_t), cudaMemcpyDeviceToHost),
          "epilogue leaf ids copy");
    check(cudaMemcpy(values.data(), lvl.epi_values.data(),
                     values.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "epilogue values copy");
    flap(prof_counters.fin_d2h_s);
}

void CudaDeviceContext::advance_level(Dataset const                                &ds,
                                      std::span<CudaHistogramEngine::LevelOp const> ops)
{
    if (ops.empty())
    {
        return;
    }
    auto &prof = prof_counters;
    auto  lap  = prof.lap();

    size_t const max_rows = lvl.stage_children(ops);
    lap(prof.adv_stage_s);

    size_t const child_slots = 2 * ops.size();
    lvl.other().reserve(child_slots * lvl.slot_cells());
    bool const small_stored = tiled_plane();
    lvl.memset_timer.begin();
    auto const sd = static_cast<uint32_t>(lvl.slot_cells());
    if (!small_stored)
    {
        zero_slots_kernel<<<slot_stream_grid(sd, static_cast<uint32_t>(ops.size())),
                            dim3(k_linear_threads)>>>(lvl.other().data(),
                                                      lvl.triples.device() + 1, 3, sd);
    }
    else if (!lvl.row_offsets.empty())
    {
        zero_slots_kernel<<<slot_stream_grid(
                                sd, static_cast<uint32_t>(lvl.row_offsets.size())),
                            dim3(k_linear_threads)>>>(lvl.other().data(),
                                                      lvl.slots.device(), 1, sd);
    }
    check(cudaGetLastError(), "zero level launch");
    lvl.memset_timer.end();
    lvl.hist_timer.begin();
    if (!lvl.row_offsets.empty())
    {
        FillLaunch const launched = launch_hist(
            static_cast<uint32_t>(ds.plane_n_rows()),
            static_cast<uint32_t>(ds.n_features()),
            static_cast<uint32_t>(lvl.row_offsets.size()),
            static_cast<uint32_t>(max_rows), lvl.other_gh().data(),
            lvl.other_rows().data(), lvl.row_offsets.device(), lvl.row_counts.device(),
            lvl.other().data(), lvl.slots.device());
        prof.note_fill(lvl.depth + 1, launched, lvl.row_counts.host,
                       lvl.small_counts.host);
    }
    lvl.small_timer.begin();
    if (!lvl.small_offsets.empty())
    {
        launch_small_fill(ds, small_stored);
    }
    lvl.small_timer.end();
    check(cudaGetLastError(), "level hist launch");
    lvl.fill_done(lvl.depth + 1);
    lvl.cur_is_a = !lvl.cur_is_a;
    ++lvl.depth;
    lvl.segs = lvl.next_segs;
    prof.launched(child_slots);
    lap(prof.gpu_s);
}

void CudaDeviceContext::launch_small_fill(Dataset const &ds, bool stored)
{
    dim3 const grid(tile_count(static_cast<uint32_t>(ds.n_features())),
                    static_cast<uint32_t>(lvl.small_offsets.size()));
    auto const launch = [&](auto fill, auto const *bins)
    {
        using BinT            = std::remove_cv_t<std::remove_pointer_t<decltype(bins)>>;
        constexpr SmallFill f = decltype(fill)::value;
        hist_small_kernel<k_bin_tile_width, f>
            <<<grid, dim3(small_fill_threads(f)),
               f == SmallFill::direct ? 0 : tiled_shared_bytes()>>>(SmallFillArgs<BinT>{
                bins, lvl.other_gh().data(), lvl.other_rows().data(),
                lvl.small_offsets.device(), lvl.small_counts.device(),
                lvl.sel_slot.device(), static_cast<uint32_t>(ds.plane_n_rows()),
                static_cast<uint32_t>(ds.n_features()), lvl.n_selected,
                lvl.other().data(), lvl.stride, lvl.small_slots.device(),
                grads.quant.data()});
    };
    if (stored)
    {
        dispatch_tiled(
            [&](auto const *bins, auto unit_h)
            {
                constexpr SmallFill f = decltype(unit_h)::value
                                            ? SmallFill::store_unit_h
                                            : SmallFill::store;
                launch(std::integral_constant<SmallFill, f>{}, bins);
            });
        return;
    }
    data.dispatch_bins(
        [&](auto const *bins)
        { launch(std::integral_constant<SmallFill, SmallFill::direct>{}, bins); });
}

void CudaDeviceContext::advance_layout_only()
{
    lvl.cur_is_a = !lvl.cur_is_a;
    ++lvl.depth;
    lvl.segs = lvl.next_segs;
}

void CudaDeviceContext::find_splits_many(Dataset const &ds, TreeConfig const &config,
                                         std::span<SplitInput const> level,
                                         std::span<SplitOutput>      out,
                                         std::span<NodeTotals>       child_sums)
{
    size_t const n    = level.size();
    auto        &prof = prof_counters;
    auto         lap  = prof.lap();

    wait_for_profile(lap);
    bool const any_mask = lvl.stage_find_inputs(level, config, ds);
    lap(prof.find_stage_s);

    lvl.feat_best.reserve(n * lvl.n_selected);
    lvl.node_best.reserve(n);
    auto const n_nodes       = static_cast<uint32_t>(n);
    bool const children_read = lvl.depth + 1 < static_cast<uint32_t>(config.max_depth);
    FindNodesRef const nodes{.sums    = lvl.node_sums.device(),
                             .bounds  = lvl.node_bounds.device(),
                             .screens = lvl.node_screen.device(),
                             .derives = lvl.derive.device(),
                             .slots   = nullptr};
    find_kernel<<<find_grid(lvl.n_selected, n_nodes), dim3(32)>>>(
        lvl.cur().data(), lvl.other().data(), nodes, lvl.features.device(),
        data.n_bins_ptr(), any_mask ? lvl.allowed.device() : nullptr,
        lvl.monotone.device(), lvl.n_selected, lvl.stride, cut_const(config),
        screen_const(config), lvl.feat_best.data(), grads.quant.data(),
        finder_exhaustive, n_nodes, children_read);
    check(cudaGetLastError(), "find launch");
    reduce_kernel<<<dim3(static_cast<uint32_t>(n)), dim3(k_reduce_threads)>>>(
        lvl.feat_best.data(), lvl.n_selected, lvl.node_best.device());
    check(cudaGetLastError(), "reduce launch");
    if (prof.enabled)
    {
        check(cudaDeviceSynchronize(), "find kernel wait");
        double kern_s = 0;
        lap(kern_s);
        prof.note_find(lvl.depth, kern_s, lvl.find_strip_bytes(children_read));
    }
    lvl.node_best.fetch(n);
    prof.launched();
    lap(prof.find_d2h_s);
    lap(prof.gpu_s);

    lvl.unpack_splits(level, config, lvl.node_best.host, out, child_sums);
    lap(prof.unpack_s);
}

LevelChainsDev CudaDeviceContext::LevelPipeline::stage_chains(
    std::span<SplitInput const> level, TreeConfig const &config, size_t n_features,
    std::span<int const> level_directions)
{
    LeafChains const chains = monotone_chains(level_directions);
    stage_monotone(monotone, config, n_features);
    chain_order.assign(chains.order);
    std::vector<ScoreLeaf> stack(chains.chain_len);
    double const           parent_score =
        chains_score(chains, stack,
                     [&](uint32_t node)
                     {
                         NodeTotals const &sums = level[node].sums;
                         return score_leaf(sums.sum_grad, sums.sum_hess,
                                           config.lambda_l1, config.lambda_l2);
                     });
    return {.monotone         = monotone.device(),
            .order            = chain_order.device(),
            .chain_len        = static_cast<uint32_t>(chains.chain_len),
            .tree_constrained = has_monotone_constraint(level_directions) ? 1 : 0,
            .parent_score     = parent_score};
}

void CudaDeviceContext::find_level_split(Dataset const &ds, TreeConfig const &config,
                                         std::span<SplitInput const> level,
                                         std::span<SplitOutput>      out,
                                         std::span<NodeTotals>       child_sums,
                                         std::span<int const>        level_directions)
{
    size_t const n    = level.size();
    auto        &prof = prof_counters;
    auto         lap  = prof.lap();

    wait_for_profile(lap);
    lvl.stage_level_sums(level);
    bool const projected = has_monotone_constraint(config.monotone_constraints) &&
                           scores_chains(level_directions);
    LevelChainsDev const chains =
        projected ? lvl.stage_chains(level, config, ds.n_features(), level_directions)
                  : LevelChainsDev{};
    lap(prof.lfind_stage_s);

    lvl.feat_best.reserve(lvl.n_selected);
    lvl.node_best.reserve(1);
    lvl.level_child.reserve(4 * n);
    bool const finder_derives =
        lvl.n_selected >= static_cast<uint32_t>(sm_count) * k_derive_blocks_per_sm;
    if (!finder_derives)
    {
        derive_strips_kernel<<<dim3(lvl.n_selected, static_cast<uint32_t>(n)),
                               dim3(32)>>>(lvl.cur().data(), lvl.other().data(),
                                           lvl.derive.device(), lvl.n_selected,
                                           lvl.stride);
        check(cudaGetLastError(), "level derive launch");
    }
    SiblingDerive const *const derive = finder_derives ? lvl.derive.device() : nullptr;
    if (chains.tree_constrained == 0)
    {
        level_find_kernel<<<dim3(lvl.n_selected), dim3(k_level_find_threads)>>>(
            lvl.cur().data(), lvl.other().data(), derive, lvl.features.device(),
            data.n_bins_ptr(), lvl.node_sums.device(), lvl.n_selected,
            static_cast<uint32_t>(n), lvl.stride, cut_const(config),
            lvl.feat_best.data(), grads.quant.data());
        check(cudaGetLastError(), "level find launch");
    }
    if (projected)
    {
        level_find_chained_kernel<<<dim3(lvl.n_selected), dim3(k_level_find_threads)>>>(
            lvl.cur().data(), lvl.other().data(),
            chains.tree_constrained != 0 ? derive : nullptr, lvl.features.device(),
            data.n_bins_ptr(), lvl.node_sums.device(), lvl.n_selected,
            static_cast<uint32_t>(n), lvl.stride, cut_const(config),
            lvl.feat_best.data(), grads.quant.data(), chains);
        check(cudaGetLastError(), "level chained find launch");
    }
    reduce_kernel<<<dim3(1), dim3(k_reduce_threads)>>>(
        lvl.feat_best.data(), lvl.n_selected, lvl.node_best.device());
    check(cudaGetLastError(), "level reduce launch");
    level_child_sums_kernel<<<dim3((static_cast<uint32_t>(n) + 127) / 128),
                              dim3(128)>>>(
        lvl.cur().data(), lvl.node_sums.device(), lvl.node_best.device(),
        lvl.features.device(), data.n_bins_ptr(), static_cast<uint32_t>(n),
        lvl.n_selected, lvl.stride, lvl.level_child.device(), grads.quant.data());
    check(cudaGetLastError(), "level child sums launch");
    lvl.node_best.fetch(1);
    lvl.level_child.fetch(4 * n);
    if (prof.enabled)
    {
        prof.launches += 3;
    }
    lap(prof.gpu_s);

    FeatBest const   &b = lvl.node_best.host[0];
    SplitOutput const split =
        b.valid != 0 ? split_of(b, lvl.features.host) : SplitOutput{};
    for (size_t i = 0; i < n; ++i)
    {
        out[i]                  = split;
        child_sums[2 * i]       = {.sum_grad = lvl.level_child.host[(4 * i) + 0],
                                   .sum_hess = lvl.level_child.host[(4 * i) + 1]};
        child_sums[(2 * i) + 1] = {.sum_grad = lvl.level_child.host[(4 * i) + 2],
                                   .sum_hess = lvl.level_child.host[(4 * i) + 3]};
    }
    lap(prof.unpack_s);
}

bool CudaDeviceContext::leaf_pool_ok(size_t bytes) const
{
    size_t free_bytes = 0;
    size_t total      = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess)
    {
        return false;
    }
    return bytes <= free_bytes / 4;
}

namespace
{

size_t leaf_max_slots(TreeConfig const &config)
{
    if (config.max_leaves != 0)
    {
        return config.max_leaves;
    }
    return config.max_depth < 31 ? (size_t{1} << config.max_depth)
                                 : static_cast<size_t>(-1);
}

size_t widest_bins(Dataset const &ds)
{
    size_t max_bins = 0;
    for (size_t f = 0; f < ds.n_features(); ++f)
    {
        max_bins = std::max(max_bins, ds.n_bins(f));
    }
    return max_bins;
}

} // namespace

bool CudaDeviceContext::leaf_budget_ok(TreeConfig const &config, size_t n_selected,
                                       size_t max_bins) const
{
    if (n_selected == 0 || !hist_budget_ok(max_bins))
    {
        return false;
    }
    size_t const max_slots  = leaf_max_slots(config);
    size_t const slot_cells = n_selected * 2 * max_bins;
    if (max_slots > static_cast<size_t>(-1) / std::max<size_t>(1, slot_cells))
    {
        return false;
    }
    return leaf_pool_ok(max_slots * slot_cells * sizeof(hist_int_t));
}

void CudaDeviceContext::leaf_begin_root(Dataset const &ds, TreeConfig const &config,
                                        floats_view /*grad*/, floats_view /*hess*/,
                                        SplitInput                   &root,
                                        std::span<feature_id_t const> selected,
                                        AnyRowDraw const             &draw)
{
    init_shared_limit();
    size_t const max_slots    = leaf_max_slots(config);
    size_t const max_sel_bins = stage_selection(ds, selected);
    if (!resident.armed)
    {
        require_hist_fits(max_sel_bins);
        if (!leaf_budget_ok(config, selected.size(), max_sel_bins))
        {
            refuse_leaf_pool(max_slots, selected.size(), max_sel_bins);
        }
    }
    stage_monotone(leaf.monotone, config, ds.n_features());

    auto root_lap  = prof_counters.lap();
    lvl.cur_is_a   = true;
    leaf.max_slots = static_cast<uint32_t>(max_slots);
    leaf.next_slot = 1;
    leaf.segs.assign(max_slots, RowSeg{});
    leaf.slot_in_b.assign(max_slots, 0);
    leaf.pool.reserve(max_slots * lvl.slot_cells());
    check(cudaMemset(leaf.pool.data(), 0, lvl.slot_cells() * sizeof(hist_int_t)),
          "zero leaf root slot");

    uint32_t const n = stage_root_rows(root, draw);
    leaf.segs[0]     = {0, n};
    BuildSeg const root_seg{0, n, 0};
    leaf.build_seg.upload(&root_seg, 1);
    root_lap(prof_counters.root_stage_s);

    lvl.gh_ordered.reserve(n);
    lvl.rows_b.reserve(n);
    lvl.gh_b.reserve(n);
    gather(grads.gh.data(), lvl.rows.data(), n, lvl.gh_ordered.data());
    launch_root_sums(lvl.gh_ordered.data(), n);

    BuildSeg *const seg = leaf.build_seg.data();
    launch_hist(static_cast<uint32_t>(ds.plane_n_rows()),
                static_cast<uint32_t>(ds.n_features()), 1, static_cast<uint32_t>(n),
                lvl.gh_ordered.data(), lvl.rows.data(), &seg->offset, &seg->count,
                leaf.pool.data(), &seg->slot);
    check(cudaGetLastError(), "leaf root hist launch");
    lvl.leaf_by_row.reserve(ds.plane_n_rows());

    auto sums_lap  = prof_counters.lap();
    root.sums      = fetch_root_sums();
    root.row_count = n;
    sums_lap(prof_counters.root_sums_s);
    note_quant();
    prof_counters.launched(1);
}

CudaHistogramEngine::LeafRound
CudaDeviceContext::leaf_split(Dataset const                         &ds,
                              CudaHistogramEngine::LeafPartOp const &op)
{
    auto &prof = prof_counters;
    auto  lap  = prof.lap();

    auto const [offset, count] = leaf.segs[op.parent_slot];
    bool const in_b            = leaf.slot_in_b[op.parent_slot] != 0;
    if (op.build_children && leaf.next_slot >= leaf.max_slots)
    {
        throw std::runtime_error("cuda: leaf histogram pool exhausted");
    }
    PartOpValue const part_op{
        {offset, count, op.feature_id, op.bin_id, op.default_left ? 1U : 0U}};
    uint32_t const max_chunks = std::max(1U, (count + k_part_chunk - 1) / k_part_chunk);
    PartTilesDev const  tiles = lvl.part_tiles.arm(max_chunks);
    SmallChildDev const small =
        op.build_children ? SmallChildDev{leaf.build_seg.data(), leaf.next_slot}
                          : SmallChildDev{};
    lap(prof.part_stage_s);

    data.dispatch_bins(
        [&](auto const *bins)
        {
            partition_kernel<<<dim3(max_chunks), dim3(k_part_block)>>>(
                bins, data.n_bins_ptr(), lvl.rows_of(in_b).data(),
                lvl.gh_of(in_b).data(), part_op, static_cast<uint32_t>(data.key.n_rows),
                static_cast<uint32_t>(data.key.n_feats), max_chunks, tiles,
                leaf.n_left.device(1), small, lvl.rows_of(!in_b).data(),
                lvl.gh_of(!in_b).data());
        });
    check(cudaGetLastError(), "leaf partition launch");
    leaf.fence.record();
    if (op.build_children)
    {
        leaf_enqueue_fill(ds, !in_b, count / 2);
        note_once(leaf.queued_fill_noted, "leaf fill queued behind the partition, "
                                          "small child chosen on device, nl by event");
    }
    note_once(leaf.launch_args_noted,
              "leaf partition op and finder nodes ride the "
              "launch as kernel parameters, best split by event");
    leaf.fence.wait();
    prof.launched();
    lap(prof.gpu_s);
    return leaf_children(op, offset, count, leaf.n_left.host(1)[0], in_b);
}

CudaHistogramEngine::LeafRound
CudaDeviceContext::leaf_children(CudaHistogramEngine::LeafPartOp const &op,
                                 uint32_t offset, uint32_t count, uint32_t nl,
                                 bool in_b)
{
    CudaHistogramEngine::LeafRound round{};
    round.left_count   = nl;
    round.right_count  = count - nl;
    leaf.pending_small = k_not_selected;
    leaf.pending_large = k_not_selected;
    if (nl == 0 || nl == count)
    {
        return round;
    }
    if (leaf.next_slot >= leaf.max_slots)
    {
        throw std::runtime_error("cuda: leaf histogram pool exhausted");
    }
    bool const     left_small        = round.left_count <= round.right_count;
    uint32_t const fresh             = leaf.next_slot++;
    round.left_slot                  = left_small ? fresh : op.parent_slot;
    round.right_slot                 = left_small ? op.parent_slot : fresh;
    leaf.segs[round.left_slot]       = {offset, round.left_count};
    leaf.segs[round.right_slot]      = {offset + nl, round.right_count};
    leaf.slot_in_b[round.left_slot]  = !in_b;
    leaf.slot_in_b[round.right_slot] = !in_b;
    if (op.build_children)
    {
        leaf.pending_small = fresh;
        leaf.pending_large = op.parent_slot;
    }
    return round;
}

void CudaDeviceContext::leaf_enqueue_fill(Dataset const &ds, bool in_b,
                                          uint32_t max_rows)
{
    auto const      sd  = static_cast<uint32_t>(lvl.slot_cells());
    BuildSeg *const seg = leaf.build_seg.data();
    zero_slots_kernel<<<slot_stream_grid(sd, 1), dim3(k_linear_threads)>>>(
        leaf.pool.data(), &seg->slot, 1, sd);
    check(cudaGetLastError(), "zero leaf slot launch");
    launch_hist(static_cast<uint32_t>(ds.plane_n_rows()),
                static_cast<uint32_t>(ds.n_features()), 1, max_rows,
                lvl.gh_of(in_b).data(), lvl.rows_of(in_b).data(), &seg->offset,
                &seg->count, leaf.pool.data(), &seg->slot);
    if (prof_counters.enabled)
    {
        ++prof_counters.launches;
        prof_counters.gpu_nodes += 2;
    }
}

LeafFindNodes CudaDeviceContext::leaf_find_nodes(std::span<SplitInput const> nodes,
                                                 std::span<uint32_t const>   slots,
                                                 TreeConfig const           &config)
{
    if (nodes.size() > k_leaf_find_nodes)
    {
        throw std::invalid_argument("cuda: leaf_find takes a root or a sibling pair");
    }
    LeafFindNodes args{};
    for (size_t i = 0; i < nodes.size(); ++i)
    {
        args.sums[2 * i]         = nodes[i].sums.sum_grad;
        args.sums[(2 * i) + 1]   = nodes[i].sums.sum_hess;
        args.bounds[2 * i]       = nodes[i].lo;
        args.bounds[(2 * i) + 1] = nodes[i].hi;
        args.screens[i]          = node_screen_of(nodes[i].sums, config);
        args.slots[i]            = slots[i];
        args.derives[i]          = slots[i] == leaf.pending_large
                                       ? SiblingDerive{.parent_slot = slots[i],
                                                       .small_slot  = leaf.pending_small}
                                       : k_filled_slot;
    }
    leaf.pending_small = k_not_selected;
    leaf.pending_large = k_not_selected;
    return args;
}

void CudaDeviceContext::leaf_find(Dataset const & /*ds*/, TreeConfig const &config,
                                  std::span<SplitInput const> nodes,
                                  std::span<uint32_t const>   slots,
                                  std::span<SplitOutput>      out,
                                  std::span<NodeTotals>       child_sums)
{
    auto const n    = static_cast<uint32_t>(nodes.size());
    auto      &prof = prof_counters;
    auto       lap  = prof.lap();

    wait_for_profile(lap);
    LeafFindNodes const args     = leaf_find_nodes(nodes, slots, config);
    bool const          any_mask = lvl.stage_allowed(nodes);
    lap(prof.find_stage_s);

    lvl.feat_best.reserve(static_cast<size_t>(n) * lvl.n_selected);
    find_kernel<<<find_grid(lvl.n_selected, n), dim3(32)>>>(
        leaf.pool.data(), leaf.pool.data(), args, lvl.features.device(),
        data.n_bins_ptr(), any_mask ? lvl.allowed.device() : nullptr,
        leaf.monotone.device(), lvl.n_selected, lvl.stride, cut_const(config),
        screen_const(config), lvl.feat_best.data(), grads.quant.data(),
        finder_exhaustive, n, /*store_derived=*/true);
    check(cudaGetLastError(), "leaf find launch");
    reduce_kernel<<<dim3(n), dim3(k_reduce_threads)>>>(
        lvl.feat_best.data(), lvl.n_selected, leaf.node_best.device(n));
    check(cudaGetLastError(), "leaf reduce launch");
    leaf.fence.record();
    leaf.fence.wait();
    prof.launched();
    lap(prof.gpu_s);

    lvl.unpack_splits(nodes, config, leaf.node_best.host(n), out, child_sums);
    lap(prof.unpack_s);
}

void CudaDeviceContext::leaf_stamp(
    std::span<CudaHistogramEngine::LeafStamp const> stamps)
{
    std::array<std::vector<CudaHistogramEngine::LeafStamp>, 2> side;
    for (CudaHistogramEngine::LeafStamp const &st : stamps)
    {
        side[leaf.slot_in_b[st.slot]].push_back(st);
    }
    for (bool const in_b : {false, true})
    {
        launch_stamp(side[in_b ? 1 : 0], leaf.segs, lvl.rows_of(in_b).data(),
                     "leaf stamp launch");
    }
}

namespace
{

std::vector<float> columns_of(std::span<float const> block, size_t n, size_t k)
{
    std::vector<float> columns(block.size());
    auto const         rows = std::mdspan(block.data(), n, k);
    auto const         cols = std::mdspan(columns.data(), k, n);
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t t = 0; t < k; ++t)
        {
            cols[t, i] = rows[i, t];
        }
    }
    return columns;
}

void upload_columns(DeviceBuffer<float> &buffer, std::span<float const> block, size_t n,
                    size_t k)
{
    if (k == 1)
    {
        buffer.upload(block.data(), block.size());
        return;
    }
    auto const columns = columns_of(block, n, k);
    buffer.upload(columns.data(), columns.size());
}

int top_weight_exponent(floats_view weights)
{
    float top = 0.0F;
    for (float const w : weights)
    {
        if (positive_finite_weight(w))
        {
            top = std::max(top, w);
        }
    }
    int exponent = 0;
    std::frexp(top, &exponent);
    return exponent;
}

} // namespace

bool CudaDeviceContext::resident_begin(Dataset const &ds, DeviceObjective objective,
                                       std::span<float const> initial_scores,
                                       float                  learning_rate)
{
    if (!has_device_form(objective))
    {
        return false;
    }
    ensure_dataset(ds);
    init_shared_limit();
    size_t const n = ds.plane_n_rows();
    size_t const k = ds.n_targets();
    if (ds.n_features() == 0 || initial_scores.size() != n * k ||
        !hist_budget_ok(widest_bins(ds)))
    {
        return false;
    }
    if (resident.labels_key != ds.labels_identity())
    {
        upload_columns(resident.labels, ds.labels(), n, k);
        if (!ds.weights().empty())
        {
            resident.weights.upload(ds.weights().data(), ds.weights().size());
        }
        resident.top_weight_exp = top_weight_exponent(ds.weights());
        resident.labels_key     = ds.labels_identity();
    }
    upload_columns(resident.scores, initial_scores, n, k);
    resident.objective     = objective;
    resident.weighted      = !ds.weights().empty();
    resident.n_rows        = n;
    resident.n_targets     = k;
    resident.active        = 0;
    resident.learning_rate = learning_rate;
    resident.rows.stage_each_once(ds.row_view());
    resident.armed = true;
    return true;
}

bool CudaDeviceContext::resident_begin_leaf(Dataset const &ds, TreeConfig const &config,
                                            DeviceObjective        objective,
                                            std::span<float const> initial_scores,
                                            float                  learning_rate)
{
    ensure_dataset(ds);
    init_shared_limit();
    if (ds.n_features() == 0 ||
        !leaf_budget_ok(config, ds.n_features(), widest_bins(ds)))
    {
        return false;
    }
    return resident_begin(ds, objective, initial_scores, learning_rate);
}

void CudaDeviceContext::NodeTable::stage(
    std::span<CudaHistogramEngine::ResidentNode const> nodes)
{
    using ResidentNode = CudaHistogramEngine::ResidentNode;
    auto const column  = [&](auto &st, auto projection)
    {
        st.host.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            st.host[i] = projection(nodes[i]);
        }
        st.sync();
    };
    column(feature, [](ResidentNode const &rn) { return rn.feature_id; });
    column(split_bin, [](ResidentNode const &rn) { return rn.split_bin; });
    column(left, [](ResidentNode const &rn) { return rn.left; });
    column(right, [](ResidentNode const &rn) { return rn.right; });
    column(default_left,
           [](ResidentNode const &rn) { return rn.default_left ? 1U : 0U; });
    column(is_leaf, [](ResidentNode const &rn) { return rn.is_leaf ? 1U : 0U; });
    column(value, [](ResidentNode const &rn) { return rn.value; });
    column(lo, [](ResidentNode const &rn) { return rn.lo; });
    column(hi, [](ResidentNode const &rn) { return rn.hi; });
}

void CudaDeviceContext::resident_renew(uint32_t n, uint32_t n_nodes)
{
    resident_route_leaves(n);
    if (resident.weighted)
    {
        resident_renew_weighted(n, n_nodes);
        return;
    }
    resident_renew_counted(n, n_nodes);
}

void CudaDeviceContext::resident_route_leaves(uint32_t n)
{
    resident.leaf_ids.reserve(n);
    data.dispatch_bins(
        [&](auto const *bins)
        {
            route_leaf_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(
                bins, data.n_bins_ptr(), static_cast<uint32_t>(data.key.n_rows),
                static_cast<uint32_t>(data.key.n_feats), resident.nodes.ref(), n,
                resident.rows.data(), resident.leaf_ids.data());
        });
    check(cudaGetLastError(), "resident route launch");
}

template <typename Digits, typename CountLaunch>
void CudaDeviceContext::resident_narrow_digits(Digits &digits, uint32_t n_nodes,
                                               typename Digits::NarrowKernel narrow,
                                               CountLaunch const            &count)
{
    double const alpha = leaf_quantile_on_device(resident.objective);
    // perf: Four passes of 8-bit digits over the 32-bit residual key settle
    // every leaf's k-th residual in place, 4 B of scratch per row; the key sort
    // this replaced moved 24 B per row through five passes.
    for (uint32_t pass = 0; pass < k_select_passes; ++pass)
    {
        count(pass);
        check(cudaGetLastError(), "resident digit count launch");
        narrow<<<dim3(n_nodes), dim3(k_select_digits)>>>(digits.hist.data(), pass,
                                                         alpha, resident.nodes.ref(),
                                                         digits.select.data());
        check(cudaGetLastError(), "resident digit narrow launch");
    }
}

void CudaDeviceContext::resident_renew_counted(uint32_t n, uint32_t n_nodes)
{
    auto &digits = resident.digits;
    digits.zero(n_nodes);
    resident_narrow_digits(
        digits, n_nodes, renew_narrow_kernel,
        [&](uint32_t pass)
        {
            renew_count_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(
                resident.leaf_ids.data(), resident.labels_at(), resident.scores_at(), n,
                resident.rows.data(), digits.select.data(), pass, digits.hist.data());
        });
    auto const *huber = std::get_if<DeviceHuber>(&resident.objective);
    double      scale = 0.0;
    if (huber != nullptr)
    {
        scale = huber_sum_scale(std::bit_width(n), huber->delta);
        resident.sums.reserve_zeroed(n_nodes, "resident huber sums zero");
        renew_huber_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(
            resident.leaf_ids.data(), resident.labels_at(), resident.scores_at(), n,
            resident.rows.data(), digits.select.data(), huber->delta, scale,
            resident.sums.data());
        check(cudaGetLastError(), "resident huber sum launch");
    }
    renew_values_kernel<<<covering_grid(n_nodes), dim3(k_linear_threads)>>>(
        digits.select.data(), resident.sums.data(), huber != nullptr, scale,
        resident.nodes.ref(), n_nodes, resident.nodes.value.dev.data());
    check(cudaGetLastError(), "resident renew launch");
}

void CudaDeviceContext::resident_renew_weighted(uint32_t n, uint32_t n_nodes)
{
    WeightedLeafRows const rows{.leaf_ids = resident.leaf_ids.data(),
                                .labels   = resident.labels_at(),
                                .scores   = resident.scores_at(),
                                .weights  = resident.weights.data(),
                                .rows     = resident.rows.data(),
                                .n        = n};
    resident_select_weighted(rows, n_nodes);
    auto const *huber = std::get_if<DeviceHuber>(&resident.objective);
    if (huber != nullptr)
    {
        resident_huber_weighted(rows, n_nodes, huber->delta);
    }
    renew_weighted_values_kernel<<<covering_grid(n_nodes), dim3(k_linear_threads)>>>(
        resident.weighted_digits.select.data(), resident.sums.data(), huber != nullptr,
        resident.nodes.ref(), n_nodes, resident.nodes.value.dev.data());
    check(cudaGetLastError(), "resident weighted renew launch");
}

void CudaDeviceContext::resident_select_weighted(WeightedLeafRows rows,
                                                 uint32_t         n_nodes)
{
    auto &digits = resident.weighted_digits;
    digits.zero(n_nodes);
    int const row_bits  = std::bit_width(rows.n);
    int const plane_exp = k_fixed_sum_bits - row_bits - resident.top_weight_exp;
    renew_weight_totals_kernel<<<covering_grid(rows.n), dim3(k_linear_threads)>>>(
        rows, std::ldexp(1.0, plane_exp), digits.select.data());
    check(cudaGetLastError(), "resident weight totals launch");
    renew_weight_scale_kernel<<<covering_grid(n_nodes), dim3(k_linear_threads)>>>(
        resident.nodes.ref(), n_nodes, plane_exp, digits.select.data());
    check(cudaGetLastError(), "resident weight scale launch");
    resident_narrow_digits(digits, n_nodes, renew_weighted_narrow_kernel,
                           [&](uint32_t pass)
                           {
                               renew_weighted_count_kernel<<<covering_grid(rows.n),
                                                             dim3(k_linear_threads)>>>(
                                   rows, digits.select.data(), pass,
                                   digits.hist.data());
                           });
}

void CudaDeviceContext::resident_huber_weighted(WeightedLeafRows rows, uint32_t n_nodes,
                                                float delta)
{
    renew_weighted_huber_scale_kernel<<<covering_grid(n_nodes),
                                        dim3(k_linear_threads)>>>(
        resident.nodes.ref(), n_nodes, delta, resident.weighted_digits.select.data());
    check(cudaGetLastError(), "resident weighted huber scale launch");
    resident.sums.reserve_zeroed(n_nodes, "resident huber sums zero");
    renew_weighted_huber_kernel<<<covering_grid(rows.n), dim3(k_linear_threads)>>>(
        rows, resident.weighted_digits.select.data(), delta, resident.sums.data());
    check(cudaGetLastError(), "resident weighted huber sum launch");
}

std::vector<float> CudaDeviceContext::resident_finalize(
    std::span<CudaHistogramEngine::ResidentNode const> nodes)
{
    auto lap = prof_counters.lap();
    wait_for_profile(lap);
    resident.nodes.stage(nodes);

    auto const         n = static_cast<uint32_t>(resident.rows.n);
    std::vector<float> renewed;
    if (renew_leaf_on_device(resident.objective) && n > 0)
    {
        resident_renew(n, static_cast<uint32_t>(nodes.size()));
        resident.nodes.value.fetch(nodes.size());
        renewed = resident.nodes.value.host;
        lap(prof_counters.renew_kernel_s);
    }
    auto const n_once = static_cast<uint32_t>(resident.rows.n_once);
    data.dispatch_bins(
        [&](auto const *bins)
        {
            route_add_kernel<<<covering_grid(n_once), dim3(k_linear_threads)>>>(
                bins, data.n_bins_ptr(), static_cast<uint32_t>(data.key.n_rows),
                static_cast<uint32_t>(data.key.n_feats), resident.nodes.ref(),
                resident.learning_rate, resident.scores_at(), n_once,
                resident.rows.each_once(), resident.rows.each_once());
        });
    check(cudaGetLastError(), "resident route+add launch");
    finish_kernels_for_profile();
    lap(prof_counters.score_kernel_s);
    return renewed;
}

void CudaDeviceContext::resident_end(std::span<float> scores_out)
{
    if (!resident.armed)
    {
        return;
    }
    size_t const n = resident.n_rows;
    size_t const k = resident.n_targets;
    if (k == 1)
    {
        check(cudaMemcpy(scores_out.data(), resident.scores.data(),
                         scores_out.size() * sizeof(float), cudaMemcpyDeviceToHost),
              "resident scores fetch");
    }
    else
    {
        std::vector<float> columns(n * k);
        check(cudaMemcpy(columns.data(), resident.scores.data(), n * k * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "resident score columns fetch");
        auto const cols = std::mdspan(columns.data(), k, n);
        auto const rows = std::mdspan(scores_out.data(), n, k);
        for (size_t i = 0; i < n; ++i)
        {
            for (size_t t = 0; t < k; ++t)
            {
                rows[i, t] = cols[t, i];
            }
        }
    }
    resident.armed = false;
}

namespace
{

using EvalPlane = CudaDeviceContext::EvalPlane;

void stage_eval_labels(EvalPlane &veval, Dataset const &valid,
                       DeviceObjective objective)
{
    size_t const k  = valid.n_targets();
    veval.objective = valid.labels().size() == valid.plane_n_rows() * k
                          ? objective
                          : DeviceObjective{};
    if (!has_device_form(veval.objective))
    {
        return;
    }
    auto const  &view = valid.row_view();
    size_t const n    = valid.view_n_rows();
    if (view.is_identity())
    {
        upload_columns(veval.labels, valid.labels(), n, k);
    }
    else
    {
        auto const gathered = view.gather(valid.labels(), k);
        upload_columns(veval.labels, gathered, n, k);
    }
    veval.loss_partial.reserve(1024);
}

bool adopt_eval_plane(EvalPlane &veval, Dataset const &valid)
{
    auto const &plane = valid.ingest_plane();
    if (!plane)
    {
        return false;
    }
    auto const *cp = matching_plane(*plane, valid.plane_n_rows(), valid.n_features(),
                                    valid.n_features());
    if (cp == nullptr || !cp->bins_are_u8)
    {
        return false;
    }
    veval.adopted    = plane;
    veval.bin_source = cp->bins8.data();
    veval.plane_rows = valid.plane_n_rows();
    veval.rows.stage(valid.row_view());
    return true;
}

void retile_eval_plane(EvalPlane &veval, Dataset const &valid)
{
    RowIndex const index{valid.row_view()};
    size_t const   n_rows  = index.size();
    size_t const   n_feats = valid.n_features();
    // perf: Rearrange the host bins into the device plane's tile order once; the
    // per-round walk then reads the same addressing as the training plane.
    // Parallel over rows: serial, this pass costs more than the walks it
    // enables (0.5s per 134M cells measured on an EPYC draw).
    std::vector<uint8_t> tiled(n_rows * n_feats);
    parallel::for_each_index(
        n_rows,
        [&](size_t k)
        {
            for (size_t f = 0; f < n_feats; ++f)
            {
                tiled[tiled_cell(static_cast<uint32_t>(f), static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(n_rows),
                                 static_cast<uint32_t>(n_feats))] =
                    static_cast<uint8_t>(valid.bin_at(f, index[k]));
            }
        });
    veval.bins.upload(tiled.data(), tiled.size());
    veval.bin_source = veval.bins.data();
    veval.plane_rows = n_rows;
    veval.rows.stage({}, n_rows);
}

} // namespace

bool CudaDeviceContext::eval_begin(Dataset const &valid, DeviceObjective objective,
                                   std::span<float const> initial_scores)
{
    veval.armed = false;
    veval.adopted.reset();
    size_t const k = valid.n_targets();
    if (!valid.bins_are_u8() || valid.n_features() == 0 ||
        initial_scores.size() != valid.view_n_rows() * k)
    {
        return false;
    }
    stage_eval_labels(veval, valid, objective);
    if (k > 1 && !has_device_form(veval.objective))
    {
        return false;
    }
    if (!adopt_eval_plane(veval, valid))
    {
        retile_eval_plane(veval, valid);
    }
    size_t const          n_feats = valid.n_features();
    std::vector<uint32_t> nb(n_feats);
    for (size_t f = 0; f < n_feats; ++f)
    {
        nb[f] = static_cast<uint32_t>(valid.n_bins(f));
    }
    veval.n_bins.upload(nb.data(), nb.size());
    upload_columns(veval.scores, initial_scores, valid.view_n_rows(), k);
    veval.n_feats   = n_feats;
    veval.n_targets = k;
    veval.active    = 0;
    veval.armed     = true;
    if (prof_counters.enabled)
    {
        std::fprintf(stderr,
                     "cuda eval plane armed: rows=%zu plane=%zu adopted=%d feats=%zu\n",
                     veval.rows.n, veval.plane_rows, veval.adopted ? 1 : 0, n_feats);
    }
    return true;
}

void CudaDeviceContext::eval_select(size_t target)
{
    veval.active = target < veval.n_targets ? target : 0;
}

void CudaDeviceContext::resident_shrink(float factor, float anchor)
{
    if (!resident.armed || resident.n_rows == 0)
    {
        return;
    }
    auto lap = prof_counters.lap();
    wait_for_profile(lap);
    auto const n = static_cast<uint32_t>(resident.n_rows);
    score_shrink_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(
        resident.scores_at(), n, factor, anchor);
    check(cudaGetLastError(), "resident score shrink launch");
    finish_kernels_for_profile();
    lap(prof_counters.score_kernel_s);
}

void CudaDeviceContext::eval_shrink(float factor, float anchor)
{
    if (!veval.armed || veval.rows.n == 0)
    {
        return;
    }
    auto       lap = prof_counters.lap();
    auto const n   = static_cast<uint32_t>(veval.rows.n);
    score_shrink_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(
        veval.scores_at(), n, factor, anchor);
    check(cudaGetLastError(), "eval score shrink launch");
    lap(prof_counters.eval_kernel_s);
}

std::optional<float> CudaDeviceContext::eval_accumulate(
    std::span<CudaHistogramEngine::ResidentNode const> nodes, float lr,
    std::span<float> scores_out)
{
    auto lap = prof_counters.lap();
    veval.nodes.stage(nodes);

    auto const n = static_cast<uint32_t>(veval.rows.n);
    route_add_kernel<<<covering_grid(n), dim3(k_linear_threads)>>>(
        veval.bin_source, veval.n_bins.data(), static_cast<uint32_t>(veval.plane_rows),
        static_cast<uint32_t>(veval.n_feats), veval.nodes.ref(), lr, veval.scores_at(),
        n, veval.rows.data(), nullptr);
    check(cudaGetLastError(), "eval route+add launch");
    if (has_device_form(veval.objective))
    {
        uint32_t const blocks =
            eval_loss_pass1(veval.objective, veval.scores_at(), veval.labels_at(), n,
                            veval.loss_partial.device());
        veval.loss_partial.fetch(blocks);
        double const total = std::accumulate(veval.loss_partial.host.begin(),
                                             veval.loss_partial.host.end(), 0.0);
        lap(prof_counters.eval_kernel_s);
        return static_cast<float>(total / static_cast<double>(n));
    }
    check(cudaMemcpy(scores_out.data(), veval.scores.data(),
                     scores_out.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "eval scores fetch");
    lap(prof_counters.eval_kernel_s);
    return std::nullopt;
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,bugprone-easily-swappable-parameters)

} // namespace cuda_detail
} // namespace bonsai
