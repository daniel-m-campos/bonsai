#include "bonsai/dataset.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/config/data_config.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/detail/perf.hpp"
#include "bonsai/parallel.hpp"
#include "bonsai/types.hpp"

namespace bonsai
{

namespace
{
std::atomic<uint64_t> &identity_counter()
{
    static std::atomic<uint64_t> counter{1};
    return counter;
}
size_t label_width(size_t n_labels, size_t n_rows)
{
    if (n_labels == 0)
    {
        return 1;
    }
    if (n_rows == 0 || n_labels % n_rows != 0)
    {
        throw std::invalid_argument("Dataset: " + std::to_string(n_labels) +
                                    " labels for " + std::to_string(n_rows) +
                                    " rows; the label block is rows x targets");
    }
    return n_labels / n_rows;
}

void require_rows_held(std::span<row_id_t const> rows, size_t n_rows)
{
    if (rows.empty())
    {
        throw std::invalid_argument("Dataset::select: no rows named; a dataset with "
                                    "no rows has nothing to fit");
    }
    auto const past =
        std::ranges::find_if(rows, [n_rows](row_id_t r) { return r >= n_rows; });
    if (past != rows.end())
    {
        throw std::invalid_argument("Dataset::select: row " + std::to_string(*past) +
                                    " is past the last of this dataset's " +
                                    std::to_string(n_rows) + " rows");
    }
}

std::vector<float> gather_rows(floats_view values, std::span<row_id_t const> rows,
                               size_t width)
{
    std::vector<float> gathered;
    if (values.empty())
    {
        return gathered;
    }
    gathered.reserve(rows.size() * width);
    for (row_id_t const r : rows)
    {
        auto const row = values.subspan(r * width, width);
        gathered.insert(gathered.end(), row.begin(), row.end());
    }
    return gathered;
}
} // namespace

LabelsId Dataset::mint_labels_id()
{
    return LabelsId{identity_counter().fetch_add(1, std::memory_order_relaxed)};
}

FitId Dataset::mint_fit_id()
{
    return FitId{identity_counter().fetch_add(1, std::memory_order_relaxed)};
}

Dataset Dataset::mint(std::shared_ptr<BinStore const> store, std::vector<float> labels,
                      std::vector<float> weights)
{
    Dataset ds;
    ds.store_              = std::move(store);
    ds.id_                 = mint_fit_id();
    size_t const n_targets = label_width(labels.size(), ds.store_->n_rows());
    ds.meta_ = std::make_shared<Meta const>(Meta{.labels    = std::move(labels),
                                                 .weights   = std::move(weights),
                                                 .n_targets = n_targets,
                                                 .id        = mint_labels_id()});
    return ds;
}

template <typename Source>
Dataset Dataset::mint_binned(size_t n_rows, BinMappers mappers, Source &&source,
                             floats_view labels, floats_view weights)
{
    return mint(std::make_shared<BinStore const>(BinStore::Key{}, n_rows,
                                                 std::move(mappers),
                                                 std::forward<Source>(source)),
                {labels.begin(), labels.end()}, {weights.begin(), weights.end()});
}

namespace
{

// perf: workers own row tiles and visit every feature within the tile, so a
// row-major source is pulled into cache once per tile instead of once per
// feature (a straight column pass reads X[r, f] at n_features x 4B stride,
// ~25x line amplification at 100 features). 64 u8 rows = one cache line per
// column, so tiles never share one.
template <typename BinT, typename Read>
void bin_into_columns(std::vector<std::vector<BinT>> &out, size_t n_features,
                      size_t n_rows, BinMappers const &mappers, Read read)
{
    out.resize(n_features);
    parallel::for_each_index(n_features, [&](size_t f) { out[f].resize(n_rows); });
    constexpr size_t tile = 64;
    parallel::for_each_index((n_rows + tile - 1) / tile,
                             [&](size_t block)
                             {
                                 size_t const r0 = block * tile;
                                 size_t const r1 = std::min(r0 + tile, n_rows);
                                 for (size_t f = 0; f < n_features; ++f)
                                 {
                                     auto const &mapper = mappers[f];
                                     BinT *const col    = out[f].data();
                                     for (size_t r = r0; r < r1; ++r)
                                     {
                                         col[r] = static_cast<BinT>(
                                             mapper.transform(read(f, r)));
                                     }
                                 }
                             });
}

template <typename Read>
BinColumns bin_columns(BinMappers const &mappers, size_t n_features, size_t n_rows,
                       Read read)
{
    BinColumns cols =
        mappers.all_fit_u8() ? BinColumns{U8Columns{}} : BinColumns{U16Columns{}};
    std::visit([&](auto &out)
               { bin_into_columns(out, n_features, n_rows, mappers, read); }, cols);
    return cols;
}

} // namespace

void require_n_features(size_t given, size_t expected, std::string_view what)
{
    if (given != expected)
    {
        throw std::invalid_argument(
            std::string(what) + " has " + std::to_string(given) +
            " columns and the cuts describe " + std::to_string(expected) +
            " features; a tree routes on feature ids, so the columns must match, "
            "in the order they were fit on");
    }
}

Dataset Dataset::bin(detail::ColumnBatch const &batch, BinMappers const &mappers,
                     DataConfig const & /*cfg*/,
                     std::shared_ptr<IngestPlane const> plane)
{
    require_n_features(batch.features.size(), mappers.size(),
                       "the input to Dataset::bin");
    detail::Phase<&detail::IngestProfiler::bin_s> phase;
    size_t const                                  n = batch.labels.size();
    if (plane)
    {
        return mint_binned(n, mappers, std::move(plane), batch.labels, batch.weights);
    }
    return mint_binned(n, mappers,
                       bin_columns(mappers, batch.features.size(), n,
                                   [&](size_t f, size_t r)
                                   { return batch.features[f][r]; }),
                       batch.labels, batch.weights);
}

Dataset Dataset::bin(features_view X, floats_view labels, BinMappers const &mappers,
                     DataConfig const &cfg, std::shared_ptr<IngestPlane const> plane,
                     floats_view weights)
{
    require_n_features(X.extent(1), mappers.size(), "the input to Dataset::bin");
    if (plane)
    {
        return bin(X.extent(0), X.extent(1), labels, mappers, cfg, std::move(plane),
                   weights);
    }
    detail::Phase<&detail::IngestProfiler::bin_s> phase;
    size_t const                                  n = X.extent(0);
    return mint_binned(n, mappers,
                       bin_columns(mappers, X.extent(1), n,
                                   [&](size_t f, size_t r) { return X[r, f]; }),
                       labels, weights);
}

Dataset Dataset::bin(size_t n_rows, [[maybe_unused]] size_t n_features,
                     floats_view labels, BinMappers const &mappers,
                     DataConfig const & /*cfg*/,
                     std::shared_ptr<IngestPlane const> plane, floats_view weights)
{
    assert(plane != nullptr);
    require_n_features(n_features, mappers.size(), "the input to Dataset::bin");
    detail::Phase<&detail::IngestProfiler::bin_s> phase;
    return mint_binned(n_rows, mappers, std::move(plane), labels, weights);
}

Dataset Dataset::from_bins(BinColumns cols, BinMappers mappers, floats_view labels,
                           floats_view weights)
{
    size_t const n_features = std::visit([](auto const &c) { return c.size(); }, cols);
    if (n_features == 0)
    {
        throw std::invalid_argument(
            "Dataset::from_bins: no binned columns of the declared width");
    }
    if (mappers.size() != n_features)
    {
        throw std::invalid_argument(
            "Dataset::from_bins: " + std::to_string(mappers.size()) + " bin mapper" +
            (mappers.size() == 1 ? "" : "s") + " for " + std::to_string(n_features) +
            " binned columns");
    }
    size_t const n_rows = std::visit([](auto const &c) { return c[0].size(); }, cols);
    std::visit(
        [&](auto const &c)
        {
            for (size_t f = 0; f < n_features; ++f)
            {
                if (c[f].size() != n_rows)
                {
                    throw std::invalid_argument(
                        "Dataset::from_bins: column " + std::to_string(f) + " holds " +
                        std::to_string(c[f].size()) + " bins and this dataset holds " +
                        std::to_string(n_rows) + " rows");
                }
            }
        },
        cols);
    return mint_binned(n_rows, std::move(mappers), std::move(cols), labels, weights);
}

Dataset Dataset::select_features(std::span<feature_id_t const> keep) const
{
    return mint(store_->select_columns(keep, {}), meta_->labels, meta_->weights);
}

Dataset Dataset::select(std::span<row_id_t const>     rows,
                        std::span<feature_id_t const> keep) const
{
    require_rows_held(rows, store_->n_rows());
    return mint(store_->select_columns(keep, rows),
                gather_rows(meta_->labels, rows, meta_->n_targets),
                gather_rows(meta_->weights, rows, 1));
}

Dataset Dataset::with_labels(floats_view                labels,
                             std::optional<floats_view> weights) const
{
    size_t const n = plane_n_rows();
    if (n == 0 || labels.empty() || labels.size() % n != 0)
    {
        throw std::invalid_argument(
            "Dataset::with_labels: " + std::to_string(labels.size()) + " labels for " +
            std::to_string(n) +
            " rows; the label block is rows x targets, in this dataset's row order");
    }
    if (weights && !weights->empty() && weights->size() != n)
    {
        throw std::invalid_argument(
            "Dataset::with_labels: " + std::to_string(weights->size()) +
            " weights for " + std::to_string(n) + " rows; one weight per row");
    }
    size_t const n_targets = labels.size() / n;
    Dataset      relabeled = *this;
    relabeled.id_          = mint_fit_id();
    relabeled.meta_        = std::make_shared<Meta const>(
        Meta{.labels    = {labels.begin(), labels.end()},
                    .weights   = weights ? std::vector<float>{weights->begin(), weights->end()}
                                         : meta_->weights,
                    .n_targets = n_targets,
                    .id        = mint_labels_id()});
    return relabeled;
}

size_t Dataset::plane_n_rows() const
{
    return store_->n_rows();
}

size_t Dataset::n_features() const
{
    return store_->n_features();
}

floats_view Dataset::labels() const
{
    return meta_->labels;
}

size_t Dataset::n_targets() const
{
    return meta_->n_targets;
}

floats_view Dataset::weights() const
{
    return meta_->weights;
}

BinMappers const &Dataset::mappers() const
{
    return store_->mappers();
}

size_t Dataset::n_bins(size_t fid) const
{
    return store_->n_bins(fid);
}

} // namespace bonsai
