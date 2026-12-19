#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/objective.hpp"
#include "bonsai/registry/typelists.hpp"
#include "bonsai/typelist.hpp"
#include "bonsai/types.hpp"

namespace bonsai::test
{

// Owning row-major copy of ColumnBatch.features (column-major) + mdspan view.
struct RawFeatures
{
    std::vector<float> data;
    size_t             n_rows;
    size_t             n_features;
    features_view      view() const
    {
        return features_view{data.data(), n_rows, n_features};
    }
};

inline RawFeatures to_raw(detail::ColumnBatch const &batch)
{
    size_t const       n_features = batch.features.size();
    size_t const       n_rows     = n_features == 0 ? 0 : batch.features[0].size();
    std::vector<float> data(n_rows * n_features);
    for (size_t f = 0; f < n_features; ++f)
    {
        for (size_t r = 0; r < n_rows; ++r)
        {
            data[(r * n_features) + f] = batch.features[f][r];
        }
    }
    return RawFeatures{
        .data = std::move(data), .n_rows = n_rows, .n_features = n_features};
}

inline Dataset make_dataset(detail::ColumnBatch const &batch)
{
    BinMappers const mappers = BinMappers::fit(batch, {});
    return Dataset::bin(batch, mappers, {});
}

// One feature whose low rows carry one label and whose high rows another, so
// a single cut separates them.
inline detail::ColumnBatch separable_batch()
{
    return detail::ColumnBatch{
        .features      = {{0.0F, 0.1F, 0.9F, 1.0F}},
        .labels        = {-1.0F, -1.0F, +1.0F, +1.0F},
        .weights       = {},
        .feature_names = {"a"},
    };
}

inline detail::ColumnBatch separable_binary_batch()
{
    return detail::ColumnBatch{
        .features      = {{0.0F, 0.1F, 0.9F, 1.0F}},
        .labels        = {0.0F, 0.0F, 1.0F, 1.0F},
        .weights       = {},
        .feature_names = {"a"},
    };
}

inline detail::ColumnBatch separable_3class_batch()
{
    return detail::ColumnBatch{
        .features      = {{0.0F, 0.1F, 0.5F, 0.6F, 0.9F, 1.0F}},
        .labels        = {0.0F, 0.0F, 1.0F, 1.0F, 2.0F, 2.0F},
        .weights       = {},
        .feature_names = {"a"},
    };
}

// The separable batch whose labels objective O accepts. An objective with no
// specialization fails to link, so a new one has to name its batch here.
template <typename O> detail::ColumnBatch batch_for();

template <> inline detail::ColumnBatch batch_for<MSEObjective>()
{
    return separable_batch();
}

template <> inline detail::ColumnBatch batch_for<LogLossObjective>()
{
    return separable_binary_batch();
}

template <> inline detail::ColumnBatch batch_for<MAEObjective>()
{
    return separable_batch();
}

template <> inline detail::ColumnBatch batch_for<HuberObjective>()
{
    return separable_batch();
}

template <> inline detail::ColumnBatch batch_for<QuantileObjective>()
{
    return separable_batch();
}

// Non-negative counts: the objective rejects negative labels.
template <> inline detail::ColumnBatch batch_for<PoissonObjective>()
{
    return detail::ColumnBatch{
        .features      = {{0.0F, 0.1F, 0.9F, 1.0F}},
        .labels        = {0.0F, 1.0F, 3.0F, 5.0F},
        .weights       = {},
        .feature_names = {"a"},
    };
}

template <> inline detail::ColumnBatch batch_for<SoftmaxObjective>()
{
    return separable_3class_batch();
}

using DispatchCombos = cartesian_product_t<Objectives, Growers, Samplers>;

} // namespace bonsai::test
