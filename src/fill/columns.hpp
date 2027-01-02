#pragma once

#include "bonsai/dataset.hpp"
#include "bonsai/histogram.hpp"
#include "bonsai/parallel.hpp"
#include "bonsai/split.hpp"
#include "bonsai/types.hpp"
#include "fill/ordered.hpp"
#include <cstddef>
#include <span>

namespace bonsai::fill_detail
{

// perf: Prefetch distance for the column fill's gathered arm, in rows: the loop
// carries one L1-resident add per row, so the lookahead has to cover a DRAM
// latency in row iterations rather than the mirror fill's 16 rows.
inline constexpr size_t k_col_ahead = 64;

template <typename FillFn>
inline void with_hess(std::span<float const> hess, FillFn &&fill)
{
    if (hess.empty())
    {
        fill([](size_t) { return 1.0F; });
    }
    else
    {
        fill([hess](size_t k) { return hess[k]; });
    }
}

inline void fill_column(Dataset const &ds, feature_id_t fid, Histogram &h,
                        std::span<row_id_t const> rows, bool identity, GhView const &gh)
{
    size_t const                 n  = rows.size();
    std::span<float const> const og = gh.g;
    std::span<float const> const oh = gh.h;
    ds.visit_bins(fid,
                  [&](auto bins)
                  {
                      auto add = [&](auto hess_of)
                      {
                          for (size_t k = 0; k < n; ++k)
                          {
                              h.add(bins[k], og[k], hess_of(k));
                          }
                      };
                      auto gather = [&](auto hess_of)
                      {
                          size_t const kp = n > k_col_ahead ? n - k_col_ahead : 0;
                          for (size_t k = 0; k < kp; ++k)
                          {
                              __builtin_prefetch(&bins[rows[k + k_col_ahead]], 0, 3);
                              h.add(bins[rows[k]], og[k], hess_of(k));
                          }
                          for (size_t k = kp; k < n; ++k)
                          {
                              h.add(bins[rows[k]], og[k], hess_of(k));
                          }
                      };
                      auto fill = [&](auto hess_of)
                      {
                          if (identity)
                          {
                              add(hess_of);
                              return;
                          }
                          gather(hess_of);
                      };
                      with_hess(oh, fill);
                  });
}

template <typename OnFilled>
inline void fill_each_column(Dataset const &ds, floats_view grad, floats_view hess,
                             SplitInput &node, std::span<feature_id_t const> selected,
                             ArenaLayout const &carve, OnFilled &&on_filled)
{
    GhView const gh = node_gh(ds, node, grad, hess);
    parallel::for_each_index(selected.size(),
                             [&](size_t s)
                             {
                                 node.hists.carve_run(carve, selected, s);
                                 feature_id_t const fid = selected[s];
                                 Histogram         &h   = node.hists[fid];
                                 fill_column(ds, fid, h, node.rows, node.shape.identity,
                                             gh);
                                 on_filled(fid, h);
                             });
}

inline void fill_columns(Dataset const &ds, floats_view grad, floats_view hess,
                         SplitInput &node, std::span<feature_id_t const> selected,
                         ArenaLayout const &carve)
{
    fill_each_column(ds, grad, hess, node, selected, carve,
                     [](feature_id_t, Histogram const &) {});
}

inline void fill_columns_lone(Dataset const &ds, floats_view grad, floats_view hess,
                              SplitInput &node, std::span<feature_id_t const> selected,
                              ArenaLayout const &carve, NodeHistograms &sibling)
{
    fill_each_column(ds, grad, hess, node, selected, carve,
                     [&](feature_id_t fid, Histogram const &h) { sibling[fid] -= h; });
}

} // namespace bonsai::fill_detail
