#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/bin_store.hpp"
#include "bonsai/config/data_config.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/row_mirror.hpp"
#include "bonsai/row_view.hpp"
#include "bonsai/types.hpp"

namespace bonsai
{

// The one width rule, for every place a matrix meets a set of cuts: a tree
// routes on feature ids, so `given` columns must equal the `expected`
// features the cuts describe, in the order they were fit on, or the call is
// refused with std::invalid_argument before any read. `what` names the
// offending input in the message. Pinned by the "columns must match" cases
// in test_dataset, test_cli_pipeline, and python/tests/test_estimators.
void require_n_features(size_t given, size_t expected, std::string_view what);

// Monotone identity tokens, minted once and never reused, so equality means
// "the same thing". An address will not do: a freed block's address comes back
// from the allocator, and a cache keyed on it would serve the previous fit's
// data to a same-shaped successor. Strong enums so a token cannot be
// dereferenced or built from a stray pointer; zero is the never-minted
// sentinel.
enum class LabelsId : uint64_t
{
};
enum class FitId : uint64_t
{
};

// The binned training matrix plus everything a fit reads beside it: labels,
// weights, cuts and names. A Dataset holds every row it describes, numbered
// from zero in its own order, so bins, labels, weights, grad and hess all
// index by the one row id; fewer rows, or another order, is another Dataset
// (select). Copying a Dataset copies pointers, not bins: the plane lives in a
// shared BinStore. Anything caching against a Dataset keys on a FitId or
// LabelsId, never an address.
class Dataset
{
  public:
    // The optional plane is a completed ingest transaction for this data:
    // when present the host fill is skipped and host columns materialize
    // lazily from the plane on first host consumer.
    static Dataset bin(detail::ColumnBatch const &batch, BinMappers const &mappers,
                       DataConfig const                  &cfg,
                       std::shared_ptr<IngestPlane const> plane = nullptr);
    // Row-major matrix path: transforms strided columns directly, no
    // column-major float materialization. Bin ids identical to the
    // ColumnBatch overload.
    static Dataset bin(features_view X, floats_view labels, BinMappers const &mappers,
                       DataConfig const                  &cfg,
                       std::shared_ptr<IngestPlane const> plane   = nullptr,
                       floats_view                        weights = {});
    // Plane-only path: the raw matrix was never host-addressable (device-
    // resident input), so there is nothing to fall back to and the plane is
    // required. Host consumers materialize from it like any other plane.
    static Dataset bin(size_t n_rows, size_t n_features, floats_view labels,
                       BinMappers const &mappers, DataConfig const &cfg,
                       std::shared_ptr<IngestPlane const> plane,
                       floats_view                        weights = {});

    // Bins that already exist, adopted as the host columns of a new dataset:
    // exactly one width is populated, the one `bins_are_u8` names. Nothing is
    // re-binned and no plane is involved, so the caller owns the pairing of
    // columns to mappers. The lazily minted caches are this dataset's own,
    // never the ones a dataset the bins were read out of is sharing.
    static Dataset from_bins(BinColumns cols, BinMappers mappers, floats_view labels,
                             floats_view weights = {});

    size_t plane_n_rows() const;
    size_t n_features() const;

    // Always every row in order, and always plane_n_rows().
    RowView row_view() const
    {
        return RowView::all(store_->n_rows());
    }

    size_t view_n_rows() const
    {
        return store_->n_rows();
    }

    // The same bins and rows under other labels: `labels` is this dataset's
    // rows in its own order, plane_n_rows x n_targets row-major, any width.
    // `weights` unset keeps the weights; set, it replaces them, and empty
    // means uniform. The store is shared, so T targets cost one plane, and
    // the result mints a LabelsId and a FitId, so no cache serves it the
    // labels it replaced. Pinned by "Dataset: other labels share the bin
    // store" and "Dataset: other labels follow a selection's own rows".
    Dataset with_labels(floats_view                labels,
                        std::optional<floats_view> weights = std::nullopt) const;

    // The same rows under the features `keep` names, in the order it names
    // them and renumbered densely from zero. The result owns its columns and
    // its labels.
    //
    // Dense renumbering is what pays for the rewrite. A device plane reads
    // feature tiles whole, so scattered survivors leave every tile part-dead
    // while the same count renumbered fills the first tiles completely: worth
    // 21-36% of the histogram fill at any keep fraction.
    Dataset select_features(std::span<feature_id_t const> keep) const;

    // The rows `rows` names, in the order it names them and renumbered from
    // zero, under the features `keep` names. Bins, labels and weights are
    // gathered into a plane the result owns, so it outlives this dataset and
    // a fit on it is the fit on those rows binned again under these cuts. A
    // row named twice is two rows. A row id past the last row, or no row at
    // all, throws std::invalid_argument. Pinned by "Dataset: a fit over
    // selected rows is the fit over those rows binned again".
    Dataset select(std::span<row_id_t const>     rows,
                   std::span<feature_id_t const> keep) const;

    // The label block, n_rows x n_targets row-major (target k of row r at
    // r * n_targets + k), and its width; select gathers whole rows of it
    // (invariants: label-block-rows-by-targets).
    floats_view       labels() const;
    size_t            n_targets() const;
    floats_view       weights() const; // empty if uniform
    BinMappers const &mappers() const;
    size_t            n_bins(size_t fid) const;

    // Exposed because identity matters: the device cache keys uploads off the
    // store's address. The accessors below forward, so a call site reads
    // through the Dataset.
    BinStore const &store() const
    {
        return *store_;
    }

    // Equal exactly when the labels block is shared, so a copy skips the
    // device re-upload and a different-labels twin cannot inherit one.
    LabelsId labels_identity() const
    {
        return meta_->id;
    }

    // Which labels over which rows: distinct for every factory product,
    // every selection and every relabeling, shared by copies.
    FitId fit_identity() const
    {
        return id_;
    }

    std::span<float const> cuts(feature_id_t f) const
    {
        return store_->cuts(f);
    }

    bin_id_t bin_of_threshold(feature_id_t f, float threshold) const
    {
        return store_->bin_of_threshold(f, threshold);
    }

    bool bins_are_u8() const
    {
        return store_->bins_are_u8();
    }

    template <typename F> decltype(auto) visit_bins(size_t fid, F &&f) const
    {
        return store_->visit_bins(fid, std::forward<F>(f));
    }

    bin_id_t bin_at(size_t fid, size_t row) const
    {
        return store_->bin_at(fid, row);
    }

    std::shared_ptr<IngestPlane const> const &ingest_plane() const
    {
        return store_->ingest_plane();
    }

    RowMirror const &mirror() const
    {
        return store_->mirror();
    }

    // Features per mirror block, as the layout defines it.
    static constexpr size_t mirror_tile_width()
    {
        return RowMirror::tile_width;
    }

  private:
    // Labels and weights. Fixed at bin time and never mutated, so a copy
    // shares them the way it shares the store: at 16M rows the labels alone
    // are 64MB.
    struct Meta
    {
        std::vector<float> labels;
        std::vector<float> weights;
        size_t             n_targets = 1;
        LabelsId           id{};
    };

    static LabelsId mint_labels_id();
    static FitId    mint_fit_id();
    static Dataset  mint(std::shared_ptr<BinStore const> store,
                         std::vector<float> labels, std::vector<float> weights);
    template <typename Source>
    static Dataset mint_binned(size_t n_rows, BinMappers mappers, Source &&source,
                               floats_view labels, floats_view weights);

    std::shared_ptr<BinStore const> store_ =
        std::make_shared<BinStore const>(BinStore::Key{});
    std::shared_ptr<Meta const> meta_ = std::make_shared<Meta const>();
    FitId                       id_{};
};

// The one host routing truth: which child a row takes at an internal node.
// The last bin holds missing values and follows default_left; every other bin
// routes left iff it is at or below the split bin (invariants:
// routing-rule-one-source).
inline bool routes_left(bin_id_t bin, bin_id_t last_bin, bin_id_t split_bin,
                        bool default_left)
{
    return bin == last_bin ? default_left : bin <= split_bin;
}

} // namespace bonsai
