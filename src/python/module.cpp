
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <map>
#include <mdspan>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/booster.hpp"
#include "bonsai/cli/common.hpp"
#include "bonsai/cli/pipeline.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/config/sections/all.hpp"
#include "bonsai/config/toml.hpp"
#include "bonsai/cuda/histogram_engine.hpp"
#include "bonsai/cuda/predict.hpp"
#include "bonsai/cuda/shap.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/io/model.hpp"
#include "bonsai/metric.hpp"
#include "bonsai/parallel.hpp"
#include "bonsai/registry/make_booster.hpp"
#include "bonsai/registry/objective_dispatch.hpp"

namespace nb = nanobind;

namespace
{

using array_2d = nb::ndarray<float const, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using array_1d = nb::ndarray<float const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using cuda_2d  = nb::ndarray<float const, nb::ndim<2>, nb::c_contig, nb::device::cuda>;
using cuda_1d  = nb::ndarray<float const, nb::ndim<1>, nb::c_contig, nb::device::cuda>;

bonsai::features_view as_view(array_2d const &X)
{
    return bonsai::features_view{X.data(), X.shape(0), X.shape(1)};
}

template <typename Array, typename T>
Array owning_array(std::unique_ptr<std::vector<T>> out,
                   std::initializer_list<size_t>   shape)
{
    auto       *raw = out.release();
    nb::capsule owner(raw, [](void *p) noexcept
                      { delete static_cast<std::vector<T> *>(p); });
    return {raw->data(), shape, owner};
}

template <typename T>
nb::ndarray<nb::numpy, T> to_numpy(std::unique_ptr<std::vector<T>> out,
                                   std::initializer_list<size_t>   shape)
{
    return owning_array<nb::ndarray<nb::numpy, T>>(std::move(out), shape);
}

std::vector<float> gather_cells(array_2d const                       &x,
                                std::span<bonsai::row_id_t const>     rows,
                                std::span<bonsai::feature_id_t const> columns)
{
    size_t const       width = x.shape(1);
    std::vector<float> out(rows.size() * columns.size());
    float             *cell = out.data();
    for (bonsai::row_id_t const r : rows)
    {
        float const *row = x.data() + (static_cast<size_t>(r) * width);
        for (bonsai::feature_id_t const f : columns)
        {
            *cell++ = row[f];
        }
    }
    return out;
}

bonsai::cli::FeatureBuffer borrow_features(std::span<float const> cells, size_t n_rows,
                                           size_t n_features)
{
    return {.data = {}, .borrowed = cells, .n_rows = n_rows, .n_features = n_features};
}

// ffi: borrowed() runs inside a fit, after nb::gil_scoped_release, so it
// gathers into a plain vector and builds no Python object. array() wraps that
// vector in an ndarray and is for callers that hold the GIL.
class RawRows
{
  public:
    explicit RawRows(array_2d given) : source_(std::move(given)) {}

    RawRows(RawRows const &parent, std::span<bonsai::row_id_t const> rows,
            std::span<bonsai::feature_id_t const> columns)
        : source_(parent.source_), rows_(rows.begin(), rows.end()),
          columns_(columns.begin(), columns.end()), selects_(true)
    {
        if (!parent.selects_)
        {
            return;
        }
        for (bonsai::row_id_t &r : rows_)
        {
            r = parent.rows_[r];
        }
        for (bonsai::feature_id_t &f : columns_)
        {
            f = parent.columns_[f];
        }
    }

    bonsai::cli::FeatureBuffer borrowed() const
    {
        if (!selects_)
        {
            return borrow_features(std::span{source_.data(), source_.size()},
                                   source_.shape(0), source_.shape(1));
        }
        std::call_once(gathered_once_,
                       [this] { gathered_ = gather_cells(source_, rows_, columns_); });
        return borrow_features(gathered_, rows_.size(), columns_.size());
    }

    array_2d const &array() const
    {
        if (!selects_)
        {
            return source_;
        }
        std::call_once(wrapped_once_,
                       [this]
                       {
                           bonsai::cli::FeatureBuffer const cells = borrowed();
                           wrapped_ = array_2d{cells.borrowed.data(),
                                               {cells.n_rows, cells.n_features}};
                       });
        return *wrapped_;
    }

  private:
    array_2d                          source_;
    std::vector<bonsai::row_id_t>     rows_;
    std::vector<bonsai::feature_id_t> columns_;
    bool                              selects_ = false;
    mutable std::once_flag            gathered_once_;
    mutable std::vector<float>        gathered_;
    mutable std::once_flag            wrapped_once_;
    mutable std::optional<array_2d>   wrapped_;
};

template <typename T, typename Fill>
nb::ndarray<nb::numpy, T> emit(std::initializer_list<size_t> shape, Fill &&fill)
{
    size_t const count = std::ranges::fold_left(shape, size_t{1}, std::multiplies<>{});
    auto         out   = std::make_unique<std::vector<T>>(count, T{});
    {
        nb::gil_scoped_release release;
        fill(*out);
    }
    return to_numpy(std::move(out), shape);
}

template <typename Array>
void place_device_array(Array const &arr, uint32_t device_id, char const *what)
{
    if (arr.data() == nullptr || arr.size() == 0)
    {
        throw std::invalid_argument(std::format("{} is an empty device array", what));
    }
    if (!bonsai::cuda_available())
    {
        throw std::invalid_argument(
            std::format("{} is device-resident (DLPack), which needs a CUDA build and "
                        "a visible device; cuda_available() is False",
                        what));
    }
    bonsai::cuda_select_device(device_id);
    auto const on = static_cast<uint32_t>(arr.device_id());
    if (on != device_id)
    {
        throw std::invalid_argument(std::format(
            "{} is resident on CUDA device {}; parallel.device_id={} would train on "
            "another device. Train with device_id={} or move the array to device {}.",
            what, on, device_id, on, device_id));
    }
}

constexpr std::string_view k_no_rows_consequence =
    "an empty training set has no gradients to boost on";
constexpr std::string_view k_no_columns_consequence =
    "a dataset with no columns has nothing to split on";

struct MatrixArg
{
    std::optional<array_2d> host;
    std::optional<cuda_2d>  device;
    bonsai::DeviceMatrix    dev;
    size_t                  n_rows     = 0;
    size_t                  n_features = 0;

    bool on_device() const
    {
        return dev.data != nullptr;
    }
    bonsai::features_view view() const
    {
        return as_view(*host);
    }
};

MatrixArg resolve_matrix(nb::handle X, uint32_t device_id)
{
    MatrixArg out;
    if (cuda_2d device; nb::try_cast(X, device))
    {
        place_device_array(device, device_id, "X");
        out.dev        = {.data    = device.data(),
                          .n_rows  = device.shape(0),
                          .n_feats = device.shape(1)};
        out.n_rows     = device.shape(0);
        out.n_features = device.shape(1);
        out.device     = std::move(device);
        return out;
    }
    array_2d host;
    if (!nb::try_cast(X, host))
    {
        throw std::invalid_argument(
            "X must be a row-major float32 numpy array, or a CUDA array supporting "
            "DLPack (cupy, torch, jax)");
    }
    out.host       = host;
    out.n_rows     = host.shape(0);
    out.n_features = host.shape(1);
    return out;
}

struct VectorArg
{
    std::optional<array_1d> host;
    std::optional<array_2d> block;
    std::vector<float>      owned;
    size_t                  width = 1;

    bonsai::floats_view view() const
    {
        if (host)
        {
            return {host->data(), host->shape(0)};
        }
        if (block)
        {
            return {block->data(), block->shape(0) * block->shape(1)};
        }
        return bonsai::floats_view{owned};
    }
    size_t rows() const
    {
        return host ? host->shape(0) : block ? block->shape(0) : owned.size() / width;
    }
};

void require_target_columns(size_t n_targets)
{
    if (n_targets == 0)
    {
        throw std::invalid_argument("y has no columns; a 2-D y is n_rows x n_targets");
    }
}

VectorArg resolve_vector(nb::handle v, uint32_t device_id, char const *what)
{
    if (cuda_1d device; nb::try_cast(v, device))
    {
        place_device_array(device, device_id, what);
        VectorArg out;
        out.owned.resize(device.shape(0));
        bonsai::cuda_download(device.data(), device.shape(0), out.owned.data());
        return out;
    }
    array_1d host;
    if (!nb::try_cast(v, host))
    {
        throw std::invalid_argument(
            std::format("{} must be a float32 numpy array, or a CUDA array supporting "
                        "DLPack (cupy, torch, jax)",
                        what));
    }
    VectorArg out;
    out.host = host;
    return out;
}

VectorArg resolve_targets(nb::handle y, uint32_t device_id)
{
    if (cuda_2d device; nb::try_cast(y, device))
    {
        place_device_array(device, device_id, "y");
        require_target_columns(device.shape(1));
        VectorArg out;
        out.width = device.shape(1);
        out.owned.resize(device.shape(0) * device.shape(1));
        bonsai::cuda_download(device.data(), out.owned.size(), out.owned.data());
        return out;
    }
    if (array_2d block; nb::try_cast(y, block))
    {
        require_target_columns(block.shape(1));
        VectorArg out;
        out.block = block;
        out.width = block.shape(1);
        return out;
    }
    return resolve_vector(y, device_id, "y");
}

void require_rows_and_columns(MatrixArg const &x, std::string_view where)
{
    if (x.n_rows == 0)
    {
        throw std::invalid_argument(
            std::format("{}X has no rows; {}", where, k_no_rows_consequence));
    }
    if (x.n_features == 0)
    {
        throw std::invalid_argument(
            std::format("{}X has no columns; {}", where, k_no_columns_consequence));
    }
}

template <typename Accept>
void require_each(VectorArg const &v, std::string_view where, std::string_view what,
                  std::string_view rule, Accept accept)
{
    bonsai::floats_view const values = v.view();
    auto const                bad    = std::ranges::find_if_not(values, accept);
    if (bad != values.end())
    {
        throw std::invalid_argument(
            std::format("{}{} must be {}; entry {} is {}", where, what, rule,
                        std::distance(values.begin(), bad), *bad));
    }
}

void require_finite_labels(VectorArg const &y, std::string_view where)
{
    require_each(y, where, "y", "finite", [](float v) { return std::isfinite(v); });
}

void require_usable_weights(VectorArg const &w, std::string_view name,
                            std::string_view where)
{
    require_each(w, where, name, "finite and non-negative",
                 [](float v) { return std::isfinite(v) && v >= 0.0F; });
}

void require_one_per_row(VectorArg const &y, std::optional<VectorArg> const &w,
                         size_t n_rows, std::string_view weight_name,
                         std::string_view where)
{
    if (y.rows() != n_rows)
    {
        throw std::invalid_argument(
            std::format("{}len(y) must equal the row count", where));
    }
    if (w && w->rows() != n_rows)
    {
        throw std::invalid_argument(
            std::format("{}len({}) must equal the row count", where, weight_name));
    }
    require_finite_labels(y, where);
    if (w)
    {
        require_usable_weights(*w, weight_name, where);
    }
}

struct Inputs
{
    MatrixArg                xarg;
    VectorArg                yarg;
    std::optional<VectorArg> warg;
};

Inputs resolve_inputs(nb::handle X, nb::handle y, nb::handle weight, uint32_t device_id,
                      char const *weight_name, std::string_view where)
{
    Inputs in{.xarg = resolve_matrix(X, device_id),
              .yarg = resolve_targets(y, device_id),
              .warg = std::nullopt};
    require_rows_and_columns(in.xarg, where);
    if (!weight.is_none())
    {
        in.warg = resolve_vector(weight, device_id, weight_name);
    }
    require_one_per_row(in.yarg, in.warg, in.xarg.n_rows, weight_name, where);
    return in;
}

void check_feature_names(std::vector<std::string> const &names, size_t n_features)
{
    if (names.size() != n_features)
    {
        throw std::invalid_argument(
            std::format("feature_names has {} entries and X has {} columns; one name "
                        "per column",
                        names.size(), n_features));
    }
    std::unordered_set<std::string_view> seen;
    for (auto const &name : names)
    {
        if (!seen.insert(name).second)
        {
            throw std::invalid_argument(std::format(
                "feature_names must be unique; '{}' appears more than once", name));
        }
    }
}

std::vector<std::string>
resolve_feature_names(size_t                                         n_features,
                      std::optional<std::vector<std::string>> const &supplied)
{
    if (supplied)
    {
        check_feature_names(*supplied, n_features);
        return *supplied;
    }
    return bonsai::detail::numbered_feature_names(n_features);
}

using ResidentMatrix = std::shared_ptr<bonsai::DeviceMatrix const>;

ResidentMatrix stage(MatrixArg const &X, bonsai::Config const &cfg, bool on_device)
{
    if (on_device)
    {
        bonsai::cuda_select_device(cfg.parallel.device_id);
    }
    if (X.on_device())
    {
        return std::make_shared<bonsai::DeviceMatrix const>(X.dev);
    }
    if (!on_device)
    {
        return nullptr;
    }
    return bonsai::cuda_upload(X.view(), static_cast<size_t>(cfg.bin_mapper.max_bin));
}

bonsai::BinMappers fit_mappers(MatrixArg const &X, ResidentMatrix const &resident,
                               std::vector<std::string> names,
                               bonsai::Config const    &cfg,
                               bonsai::BinEdges const  &edges = {})
{
    if (resident)
    {
        return bonsai::cuda_fit_mappers(*resident, std::move(names), cfg.bin_mapper,
                                        edges);
    }
    return bonsai::BinMappers::fit(X.view(), std::move(names), cfg.bin_mapper, edges);
}

bonsai::cli::LabeledData
make_labeled(MatrixArg const &X, ResidentMatrix const &resident, bonsai::floats_view y,
             bonsai::BinMappers const &mappers, bonsai::Config const &cfg,
             bool on_device, bonsai::floats_view weights = {})
{
    bonsai::cli::FeatureBuffer buf;
    buf.n_rows     = X.n_rows;
    buf.n_features = X.n_features;
    auto plane     = resident    ? bonsai::cuda_ingest_device(*resident, mappers)
                     : on_device ? bonsai::cuda_ingest(X.view(), mappers)
                                 : nullptr;
    if (X.on_device())
    {
        return bonsai::cli::LabeledData{
            .dataset  = bonsai::Dataset::bin(X.n_rows, X.n_features, y, mappers,
                                             cfg.data, std::move(plane), weights),
            .features = std::move(buf),
            .labels   = {}};
    }
    buf.borrowed = std::span{X.host->data(), X.n_rows * X.n_features};
    return bonsai::cli::LabeledData{
        .dataset  = bonsai::Dataset::bin(X.view(), y, mappers, cfg.data,
                                         std::move(plane), weights),
        .features = std::move(buf),
        .labels   = {}};
}

bool dataset_runs_on_device(std::optional<std::string> const &device,
                            MatrixArg const &X, std::optional<uint32_t> ref_device)
{
    std::string const hint =
        device.value_or(X.on_device() || ref_device.has_value() ? "cuda" : "cpu");
    bool const on_device = hint == "cuda";
    if (!on_device && hint != "cpu")
    {
        throw std::invalid_argument(R"(Dataset: device must be "cpu" or "cuda")");
    }
    if (on_device && !bonsai::cuda_available())
    {
        throw std::invalid_argument(
            "Dataset(device=\"cuda\") needs a CUDA build and a visible device; "
            "cuda_available() is False");
    }
    if (X.on_device() && !on_device)
    {
        throw std::invalid_argument(
            "Dataset: X is device-resident (DLPack), so device=\"cpu\" would "
            "copy it back to the host. Drop the device argument to bin it "
            "where it already lives, or pass a host array.");
    }
    return on_device;
}

bonsai::BinEdges
edges_from_python(std::optional<std::map<size_t, array_1d>> const &bin_edges)
{
    bonsai::BinEdges edges;
    if (!bin_edges)
    {
        return edges;
    }
    edges.reserve(bin_edges->size());
    for (auto const &[col, arr] : *bin_edges)
    {
        edges.emplace_back(col,
                           std::vector<float>(arr.data(), arr.data() + arr.shape(0)));
    }
    return edges;
}

bonsai::cli::LoadedTrainValidation
ingest_training(MatrixArg const &X, bonsai::floats_view y, bonsai::floats_view weights,
                bonsai::Config const &cfg, bool on_device,
                std::optional<bonsai::BinMappers> preset,
                std::vector<std::string> names, bonsai::BinEdges const &edges = {})
{
    auto const                         resident = stage(X, cfg, on_device);
    bonsai::cli::LoadedTrainValidation loaded;
    loaded.mappers = preset ? std::move(*preset)
                            : fit_mappers(X, resident, std::move(names), cfg, edges);
    loaded.train =
        make_labeled(X, resident, y, loaded.mappers, cfg, on_device, weights);
    return loaded;
}

bonsai::cli::LabeledData make_validation_labeled(array_2d const &X, array_1d const &y,
                                                 size_t n_targets)
{
    size_t const n = X.shape(0);
    if (y.shape(0) != n * n_targets)
    {
        throw std::invalid_argument(std::format(
            "eval_set y has {} values for {} rows of {} target{}; a 2-D y flattens "
            "row-major",
            y.shape(0), n, n_targets, n_targets == 1 ? "" : "s"));
    }

    bonsai::cli::FeatureBuffer buf;
    buf.n_rows     = n;
    buf.n_features = X.shape(1);
    buf.borrowed   = std::span{X.data(), n * X.shape(1)};
    return bonsai::cli::LabeledData{
        .dataset  = {},
        .features = std::move(buf),
        .labels   = std::vector<float>(y.data(), y.data() + y.shape(0))};
}

std::string view_shape_phrase(bonsai::RowView const &view)
{
    switch (view.form())
    {
    case bonsai::RowView::Form::Range:
        return "1 range";
    case bonsai::RowView::Form::Segments:
        return std::format("{} segments", view.n_runs());
    case bonsai::RowView::Form::Gather:
        break;
    }
    return std::format("{} gathered rows", view.size());
}

struct IndexAxis
{
    std::string_view                            keyword;
    std::string_view                            one;
    std::string_view                            many;
    std::string_view                            empty_consequence;
    std::optional<std::span<std::string const>> names;
};

IndexAxis row_axis()
{
    return {.keyword           = "rows",
            .one               = "row",
            .many              = "rows",
            .empty_consequence = k_no_rows_consequence,
            .names             = std::nullopt};
}

IndexAxis column_axis(std::span<std::string const> names)
{
    return {.keyword           = "columns",
            .one               = "feature",
            .many              = "features",
            .empty_consequence = k_no_columns_consequence,
            .names             = names};
}

nb::object name_positions(nb::object const &np, nb::object const &arr,
                          IndexAxis const &axis)
{
    std::vector<int64_t> ids;
    for (nb::handle const item :
         nb::cast<nb::sequence>(np.attr("atleast_1d")(arr).attr("tolist")()))
    {
        auto const want = nb::cast<std::string>(nb::str(item));
        auto const it   = std::ranges::find(*axis.names, want);
        if (it == axis.names->end())
        {
            throw nb::key_error(std::format("Dataset.subset({}=...) names the {} '{}', "
                                            "which this dataset does not have",
                                            axis.keyword, axis.one, want)
                                    .c_str());
        }
        ids.push_back(std::distance(axis.names->begin(), it));
    }
    return np.attr("asarray")(nb::cast(ids));
}

nb::object selection_as_array(nb::object const &np, nb::handle selection, size_t n)
{
    if (!nb::isinstance<nb::slice>(selection))
    {
        return np.attr("asarray")(selection);
    }
    auto const [start, stop, step, len] = nb::cast<nb::slice>(selection).compute(n);
    return np.attr("arange")(start, stop, step);
}

bool is_empty(nb::object const &arr)
{
    return nb::cast<size_t>(arr.attr("size")) == 0;
}

nb::object mask_positions(nb::object const &np, nb::object const &mask, size_t n,
                          IndexAxis const &axis)
{
    if (size_t const given = nb::cast<size_t>(mask.attr("size")); given != n)
    {
        throw nb::value_error(
            std::format("Dataset.subset({}=<bool mask>): the mask has {} entries and "
                        "the dataset has {} {}; a mask names one {} per entry",
                        axis.keyword, given, n, axis.many, axis.one)
                .c_str());
    }
    return np.attr("flatnonzero")(mask);
}

nb::object integer_positions(nb::object const &np, nb::object const &arr, size_t n,
                             IndexAxis const &axis)
{
    auto const kind = nb::cast<std::string>(arr.attr("dtype").attr("kind"));
    if (kind == "b")
    {
        return mask_positions(np, arr, n, axis);
    }
    if (axis.names && (kind == "U" || kind == "S" || kind == "O"))
    {
        return name_positions(np, arr, axis);
    }
    if (kind != "i" && kind != "u")
    {
        throw nb::type_error(
            std::format("Dataset.subset({}=...) takes a slice, a boolean mask, {}an "
                        "integer array{}; got dtype kind '{}'",
                        axis.keyword, axis.names ? "" : "or ",
                        axis.names ? std::format(", or {} names", axis.one) : "", kind)
                .c_str());
    }
    return arr;
}

template <typename IdT> IdT bounded_id(int64_t id, size_t n, IndexAxis const &axis)
{
    if (id < 0)
    {
        throw nb::index_error(
            std::format("Dataset.subset({}=...) got the negative index "
                        "{}; {} ids index the binned plane and do not wrap",
                        axis.keyword, id, axis.one)
                .c_str());
    }
    if (static_cast<size_t>(id) >= n)
    {
        throw nb::index_error(
            std::format("Dataset.subset({}=...) got {} {}, out of range "
                        "for a dataset of {} {}",
                        axis.keyword, axis.one, id, n, axis.many)
                .c_str());
    }
    return static_cast<IdT>(id);
}

template <typename IdT>
std::vector<IdT> parse_index_selection(nb::handle selection, size_t n,
                                       IndexAxis const &axis)
{
    nb::object const np        = nb::module_::import_("numpy");
    nb::object const arr       = selection_as_array(np, selection, n);
    nb::object const positions = np.attr("ascontiguousarray")(
        is_empty(arr) ? arr : integer_positions(np, arr, n, axis), np.attr("int64"));
    if (is_empty(positions))
    {
        throw nb::value_error(std::format("Dataset.subset({}=...) selected no {}; {}",
                                          axis.keyword, axis.many,
                                          axis.empty_consequence)
                                  .c_str());
    }
    if (nb::cast<size_t>(positions.attr("ndim")) != 1)
    {
        throw nb::value_error(
            std::format("Dataset.subset({}=...) takes one dimension of {} ids",
                        axis.keyword, axis.one)
                .c_str());
    }
    auto const ids = nb::cast<
        nb::ndarray<int64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(
        positions);
    std::vector<IdT> out;
    out.reserve(ids.shape(0));
    for (int64_t const id : std::span<int64_t const>{ids.data(), ids.shape(0)})
    {
        out.push_back(bounded_id<IdT>(id, n, axis));
    }
    return out;
}

void require_distinct_columns(std::span<bonsai::feature_id_t const> keep,
                              std::span<std::string const>          names)
{
    std::vector<bool> seen(names.size(), false);
    for (bonsai::feature_id_t const id : keep)
    {
        if (seen[id])
        {
            throw nb::value_error(
                std::format("subset(columns=...) selects '{}' twice; names are unique",
                            names[id])
                    .c_str());
        }
        seen[id] = true;
    }
}

class Dataset
{
  public:
    Dataset(nb::handle X, nb::handle y, nb::handle weight, std::optional<int> max_bin,
            std::optional<size_t> n_samples, std::optional<uint64_t> seed,
            std::optional<int>                               min_data_in_bin,
            std::optional<std::map<size_t, array_1d>> const &bin_edges,
            std::optional<std::string> const &device, std::optional<uint32_t> device_id,
            uint32_t n_threads, Dataset const *reference,
            std::optional<std::vector<std::string>> const &feature_names,
            bool                                           release_memory)
    {
        std::optional<uint32_t> const ref_device =
            reference != nullptr ? reference->device_id_ : std::nullopt;
        uint32_t const dev_id =
            device_id.value_or(ref_device.value_or(bonsai::ParallelConfig{}.device_id));
        auto const [xarg, yarg, warg] =
            resolve_inputs(X, y, weight, dev_id, "weight", "Dataset: ");
        bool const on_device = dataset_runs_on_device(device, xarg, ref_device);
        bonsai::BinMapperConfig const base =
            reference != nullptr ? reference->bin_cfg_ : bonsai::BinMapperConfig{};
        bonsai::Config cfg;
        cfg.bin_mapper.max_bin         = max_bin.value_or(base.max_bin);
        cfg.bin_mapper.n_samples       = n_samples.value_or(base.n_samples);
        cfg.bin_mapper.seed            = seed.value_or(base.seed);
        cfg.bin_mapper.min_data_in_bin = min_data_in_bin.value_or(base.min_data_in_bin);
        cfg.parallel.n_threads         = n_threads;
        cfg.parallel.device_id         = dev_id;
        bonsai::config::require_in_bounds(cfg);
        if (reference != nullptr)
        {
            check_reference(*reference, cfg.bin_mapper, bin_edges.has_value(),
                            feature_names.has_value(), xarg.n_features);
        }

        std::vector<std::string> names =
            resolve_feature_names(xarg.n_features, feature_names);
        bonsai::floats_view const w = warg ? warg->view() : bonsai::floats_view{};
        nb::gil_scoped_release    release;
        bonsai::parallel::set_n_threads(cfg.parallel.n_threads);
        bonsai::parallel::FitPlace const placed;
        bin_cfg_ = cfg.bin_mapper;
        *loaded_ = ingest_training(xarg, yarg.view(), w, cfg, on_device,
                                   reference != nullptr
                                       ? std::optional{reference->loaded_->mappers}
                                       : std::nullopt,
                                   std::move(names), edges_from_python(bin_edges));
        if (release_memory && on_device)
        {
            bonsai::cuda_empty_cache(dev_id);
        }
        if (loaded_->train.dataset.ingest_plane())
        {
            device_id_ = dev_id;
        }
        if (xarg.host)
        {
            x_ = std::make_shared<RawRows const>(*xarg.host);
        }
        n_features_ = xarg.n_features;
    }

    Dataset(Dataset const &parent, bonsai::RowView rows, nb::object base)
        : x_(parent.x_), n_features_(parent.n_features_), loaded_(parent.loaded_),
          view_train_(
              std::make_shared<bonsai::cli::LabeledData>(bonsai::cli::LabeledData{
                  .dataset  = parent.bins().with_rows(std::move(rows)),
                  .features = parent.train_data().features,
                  .labels   = {}})),
          base_(std::move(base)), device_id_(parent.device_id_),
          bin_cfg_(parent.bin_cfg_)
    {
    }

    Dataset(bonsai::Dataset gathered, std::shared_ptr<RawRows const> x,
            bonsai::BinMapperConfig cfg, std::optional<uint32_t> device_id)
        : x_(std::move(x)), n_features_(gathered.n_features()),
          device_id_(gathered.ingest_plane() != nullptr ? device_id : std::nullopt),
          bin_cfg_(cfg)
    {
        loaded_->mappers = gathered.mappers();
        bonsai::cli::FeatureBuffer unread;
        unread.n_rows     = gathered.view_n_rows();
        unread.n_features = gathered.n_features();
        loaded_->train    = bonsai::cli::LabeledData{
               .dataset  = std::move(gathered),
               .features = std::move(unread),
               .labels   = {},
        };
    }

    Dataset subset(nb::handle self, nb::handle rows, nb::handle columns) const
    {
        if (rows.is_none() && columns.is_none())
        {
            throw std::invalid_argument(
                "Dataset.subset() needs rows= or columns=: a numpy integer array, a "
                "slice, a boolean mask, or (for columns) feature names");
        }
        if (!columns.is_none())
        {
            Dataset const narrowed =
                rows.is_none() ? *this : subset(self, rows, nb::none());
            auto const names = narrowed.loaded_->mappers.feature_names();
            std::vector<bonsai::feature_id_t> const keep =
                parse_index_selection<bonsai::feature_id_t>(columns, names.size(),
                                                            column_axis(names));
            require_distinct_columns(keep, names);
            return {narrowed.bins().select_features(keep), narrowed.raw_rows_of(keep),
                    narrowed.bin_cfg_, narrowed.device_id_};
        }
        std::vector<bonsai::row_id_t> ids =
            parse_index_selection<bonsai::row_id_t>(rows, n_rows(), row_axis());
        if (is_view())
        {
            std::vector<bonsai::row_id_t> const mine = bins().row_view().materialize();
            for (bonsai::row_id_t &id : ids)
            {
                id = mine[id];
            }
        }
        nb::object base = is_view() ? base_ : nb::borrow(self);
        return {*this, bonsai::RowView::encode(ids, bins().plane_n_rows()),
                std::move(base)};
    }

    Dataset with_labels(nb::handle y, nb::handle weight) const
    {
        uint32_t const dev_id = device_id_.value_or(bonsai::ParallelConfig{}.device_id);
        bool const     keeps_weights  = nb::isinstance<nb::ellipsis>(weight);
        VectorArg const          yarg = resolve_targets(y, dev_id);
        std::optional<VectorArg> warg;
        if (!keeps_weights && !weight.is_none())
        {
            warg = resolve_vector(weight, dev_id, "weight");
        }
        require_one_per_row(yarg, warg, n_rows(), "weight", "Dataset.with_labels: ");
        std::optional<bonsai::floats_view> weights;
        if (!keeps_weights)
        {
            weights = warg ? warg->view() : bonsai::floats_view{};
        }
        return relabeled(bins().with_labels(yarg.view(), weights));
    }

    Dataset reorder(nb::handle self, nb::handle rows) const
    {
        if (rows.is_none())
        {
            throw std::invalid_argument(
                "Dataset.reorder() needs rows=: a permutation of this Dataset's "
                "rows, as an integer array or a slice");
        }
        std::vector<bonsai::row_id_t> const ids =
            parse_index_selection<bonsai::row_id_t>(rows, n_rows(), row_axis());
        std::vector<bool> seen(n_rows(), false);
        bool const        whole = ids.size() == n_rows();
        for (bonsai::row_id_t const id : ids)
        {
            if (!whole || seen[id])
            {
                throw nb::value_error(
                    std::format("Dataset.reorder(rows=...) takes a permutation of this "
                                "Dataset's {} rows: every row exactly once. Use "
                                "subset(rows=...) to keep only some of them.",
                                n_rows())
                        .c_str());
            }
            seen[id] = true;
        }
        Dataset const                     laid = subset(self, rows, nb::none());
        std::vector<bonsai::feature_id_t> every_column(n_features_);
        std::iota(every_column.begin(), every_column.end(), bonsai::feature_id_t{0});
        return {laid.bins().materialize(), laid.raw_rows_of(every_column), bin_cfg_,
                laid.device_id_};
    }

    bool is_view() const
    {
        return view_train_ != nullptr;
    }

    nb::object base() const
    {
        return base_;
    }

    std::string device() const
    {
        return device_id_ ? "cuda" : "cpu";
    }

    std::optional<uint32_t> device_id() const
    {
        return device_id_;
    }

    size_t n_rows() const
    {
        return bins().view_n_rows();
    }
    size_t n_targets() const
    {
        return bins().n_targets();
    }
    size_t n_features() const
    {
        return n_features_;
    }

    std::vector<std::string> feature_names() const
    {
        auto const names = loaded_->mappers.feature_names();
        return {names.begin(), names.end()};
    }

    bool has_host_matrix() const
    {
        return x_ != nullptr;
    }

    void stage_raw_rows() const
    {
        bonsai::cli::FeatureBuffer &features = loaded_->train.features;
        if (x_ && !is_view() && features.borrowed.empty())
        {
            features = x_->borrowed();
        }
    }

    bonsai::BinMapperConfig const &bin_config() const
    {
        return bin_cfg_;
    }

    bonsai::cli::LoadedTrainValidation const &loaded() const
    {
        return *loaded_;
    }

    bonsai::cli::LabeledData const &train_data() const
    {
        return view_train_ ? *view_train_ : loaded_->train;
    }

    bonsai::Dataset const &bins() const
    {
        return train_data().dataset;
    }

    [[noreturn]] void refuse_view(char const *method, char const *because) const
    {
        throw std::invalid_argument(
            std::format("this Dataset is a row view (its .base names the plane it "
                        "selects from), and {} {}. Materialize the rows with "
                        "Dataset(X[idx], y[idx], reference=parent).",
                        method, because));
    }

    bonsai::RowView const &row_view() const
    {
        return bins().row_view();
    }

    array_2d const &host_matrix(char const *method) const
    {
        if (!x_)
        {
            throw std::invalid_argument(
                std::format("this Dataset was built from device-resident (DLPack) "
                            "input and kept no host matrix, but {} reads raw rows. "
                            "Pass X as a host array, or build the Dataset from one.",
                            method));
        }
        return x_->array();
    }

  private:
    Dataset relabeled(bonsai::Dataset bins) const
    {
        bonsai::cli::LabeledData data{.dataset  = std::move(bins),
                                      .features = train_data().features,
                                      .labels   = {}};
        Dataset                  out = *this;
        if (is_view())
        {
            out.view_train_ =
                std::make_shared<bonsai::cli::LabeledData>(std::move(data));
            return out;
        }
        out.loaded_ = std::make_shared<bonsai::cli::LoadedTrainValidation>(
            bonsai::cli::LoadedTrainValidation{.mappers    = loaded_->mappers,
                                               .train      = std::move(data),
                                               .validation = std::nullopt});
        return out;
    }

    std::shared_ptr<RawRows const>
    raw_rows_of(std::span<bonsai::feature_id_t const> columns) const
    {
        if (!x_)
        {
            return nullptr;
        }
        return std::make_shared<RawRows const>(*x_, row_view().materialize(), columns);
    }

    static void check_reference(Dataset const                 &reference,
                                bonsai::BinMapperConfig const &bin_cfg,
                                bool has_bin_edges, bool has_feature_names,
                                size_t n_features)
    {
        if (bin_cfg != reference.bin_cfg_)
        {
            throw std::invalid_argument(
                "Dataset(reference=...) bins with the reference's cut points, so "
                "max_bin/n_samples/seed/min_data_in_bin cannot differ from the "
                "reference's; leave them out to inherit, or set them there");
        }
        if (has_bin_edges)
        {
            throw std::invalid_argument(
                "Dataset(reference=...) bins with the reference's cut points, so "
                "bin_edges belongs on the reference instead");
        }
        if (has_feature_names)
        {
            throw std::invalid_argument(
                "feature_names cannot be given with reference=: the reference "
                "already names these columns, and its mappers carry the names "
                "through. Name the columns on the reference instead.");
        }
        if (n_features != reference.n_features_)
        {
            throw std::invalid_argument(
                std::format("Dataset(reference=...): X has {} columns and the "
                            "reference has {}; one set of cuts describes one set of "
                            "columns",
                            n_features, reference.n_features_));
        }
    }

    std::shared_ptr<RawRows const>                      x_;
    size_t                                              n_features_ = 0;
    std::shared_ptr<bonsai::cli::LoadedTrainValidation> loaded_ =
        std::make_shared<bonsai::cli::LoadedTrainValidation>();
    std::shared_ptr<bonsai::cli::LabeledData> view_train_;
    nb::object                                base_ = nb::none();
    std::optional<uint32_t>                   device_id_;
    bonsai::BinMapperConfig                   bin_cfg_;
};

// sync: readers are const and may run concurrently because the bindings
// release the gil, so the cache takes a lock. A refused pack caches too, so a
// host with no device pays one refusal per epoch rather than one per call.
class DevicePlanCache
{
  public:
    std::shared_ptr<bonsai::CudaPredictPlan const>
    predict(bonsai::DevicePlanInput const &in, size_t output,
            bonsai::BinMappers const &mappers) const
    {
        std::scoped_lock const lock(mutex_);
        return slot(predict_, output)
            .get(in.epoch,
                 [&]
                 {
                     return bonsai::cuda_predict_plan(in.trees, mappers,
                                                      in.learning_rate, in.init_score);
                 });
    }

    std::shared_ptr<bonsai::CudaShapPlan const>
    shap(bonsai::DevicePlanInput const &in, size_t output,
         bonsai::BinMappers const &mappers) const
    {
        std::scoped_lock const lock(mutex_);
        return slot(shap_, output)
            .get(in.epoch,
                 [&]
                 {
                     return bonsai::cuda_shap_plan(in.trees, mappers, in.learning_rate,
                                                   in.init_score);
                 });
    }

  private:
    template <typename Plan> struct Slot
    {
        std::shared_ptr<Plan const> plan;
        uint64_t                    epoch = 0;

        template <typename Pack> std::shared_ptr<Plan const> get(uint64_t at, Pack pack)
        {
            if (epoch != at)
            {
                plan  = pack();
                epoch = at;
            }
            return plan;
        }
    };

    template <typename Plan>
    static Slot<Plan> &slot(std::vector<Slot<Plan>> &slots, size_t output)
    {
        if (slots.size() <= output)
        {
            slots.resize(output + 1);
        }
        return slots[output];
    }

    mutable std::mutex                                 mutex_;
    mutable std::vector<Slot<bonsai::CudaPredictPlan>> predict_;
    mutable std::vector<Slot<bonsai::CudaShapPlan>>    shap_;
};

class Model
{
  public:
    Model(std::unique_ptr<bonsai::IBooster> booster, bonsai::BinMappers mappers,
          bonsai::Config cfg, std::vector<float> eval_history = {})
        : booster_(std::move(booster)), mappers_(std::move(mappers)),
          cfg_(std::move(cfg)), eval_history_(std::move(eval_history))
    {
    }

    std::vector<float> const &eval_history() const
    {
        return eval_history_;
    }

    void check_width(array_2d const &X, char const *method) const
    {
        bonsai::require_n_features(X.shape(1), mappers_.size(),
                                   std::format("the matrix passed to {}", method));
    }

    nb::ndarray<nb::numpy, float> predict(array_2d const &X,
                                          size_t          num_iteration = 0) const
    {
        check_width(X, "predict");
        return prediction_columns(X.shape(0),
                                  [&](std::vector<float> &out)
                                  {
                                      booster_->predict_at(as_view(X), out,
                                                           num_iteration);
                                      apply_link_inverse(out);
                                  });
    }

    using HostRows = std::optional<std::reference_wrapper<array_2d const>>;

    HostRows raw_rows(Dataset const &ds, char const *method) const
    {
        if (mappers_.same_cuts(ds.loaded().mappers))
        {
            return std::nullopt;
        }
        if (ds.is_view())
        {
            ds.refuse_view(method,
                           "was binned with different cut points than this model's, "
                           "so the only route left reads the raw rows its parent "
                           "retained, which are the parent's rows");
        }
        if (!ds.has_host_matrix())
        {
            throw std::invalid_argument(
                std::format("this Dataset was binned with different cut points than "
                            "this model's and was built from device-resident (DLPack) "
                            "input, so {} has neither bins it can route nor raw rows "
                            "to read. Build the Dataset with reference= the training "
                            "dataset, or pass X as a host array.",
                            method));
        }
        return ds.host_matrix(method);
    }

    nb::ndarray<nb::numpy, float> predict(Dataset const &ds,
                                          size_t         num_iteration = 0) const
    {
        auto const raw = raw_rows(ds, "predict");
        return raw ? predict(raw->get(), num_iteration)
                   : prediction_columns(
                         ds.n_rows(),
                         [&](std::vector<float> &out)
                         {
                             if (!predict_on_device(ds, out, num_iteration))
                             {
                                 booster_->predict_at_binned(ds.bins(), out,
                                                             num_iteration);
                             }
                             apply_link_inverse(out);
                         });
    }

    nb::ndarray<nb::numpy, double> predict_proba(array_2d const &X) const
    {
        check_width(X, "predict_proba");
        require_proba_objective();
        return proba_columns(
            X.shape(0),
            [&](std::span<double> out) { booster_->predict_proba(as_view(X), out); },
            [&](bonsai::floats_out margins)
            { booster_->predict_at(as_view(X), margins, 0); });
    }

    nb::ndarray<nb::numpy, double> predict_proba(Dataset const &ds) const
    {
        require_proba_objective();
        auto const raw = raw_rows(ds, "predict_proba");
        return raw ? predict_proba(raw->get())
                   : proba_columns(
                         ds.n_rows(), [&](std::span<double> out)
                         { booster_->predict_proba_binned(ds.bins(), out); },
                         [&](bonsai::floats_out margins)
                         { booster_->predict_at_binned(ds.bins(), margins, 0); });
    }

    nb::ndarray<nb::numpy, float> staged_predict(array_2d const &X) const
    {
        check_width(X, "staged_predict");
        return staged_columns(X.shape(0), [&](std::vector<float> &out)
                              { booster_->predict_staged(as_view(X), out); });
    }

    nb::ndarray<nb::numpy, float> staged_predict(Dataset const &ds) const
    {
        auto const raw = raw_rows(ds, "staged_predict");
        return raw ? staged_predict(raw->get())
                   : staged_columns(
                         ds.n_rows(), [&](std::vector<float> &out)
                         { booster_->predict_staged_binned(ds.bins(), out); });
    }

    nb::ndarray<nb::numpy, uint32_t> predict_leaf(array_2d const &X) const
    {
        check_width(X, "predict_leaf");
        return emit<bonsai::node_id_t>(
            {X.shape(0), booster_->n_trees()}, [&](std::vector<bonsai::node_id_t> &out)
            { booster_->predict_leaf(as_view(X), std::span<bonsai::node_id_t>{out}); });
    }

    nb::ndarray<nb::numpy, uint32_t> predict_leaf(Dataset const &ds) const
    {
        auto const raw = raw_rows(ds, "predict_leaf");
        return raw ? predict_leaf(raw->get())
                   : emit<bonsai::node_id_t>({ds.n_rows(), booster_->n_trees()},
                                             [&](std::vector<bonsai::node_id_t> &out)
                                             {
                                                 booster_->predict_leaf_binned(
                                                     ds.bins(),
                                                     std::span<bonsai::node_id_t>{out});
                                             });
    }

    std::string dump() const
    {
        return booster_->dump(mappers_.feature_names());
    }

    nb::ndarray<nb::numpy, double> pred_contribs(array_2d const &X) const
    {
        check_width(X, "pred_contribs");
        return contrib_columns(X.shape(0), X.shape(1),
                               [&](std::vector<double> &out)
                               {
                                   booster_->pred_contribs(
                                       as_view(X), std::span<double>{out}, X.shape(1));
                               });
    }

    nb::ndarray<nb::numpy, double> pred_contribs(Dataset const &ds) const
    {
        auto const raw = raw_rows(ds, "pred_contribs");
        return raw ? pred_contribs(raw->get())
                   : contrib_columns(
                         ds.n_rows(), ds.n_features(),
                         [&](std::vector<double> &out)
                         {
                             if (!contribs_on_device(ds, std::span<double>{out}))
                             {
                                 booster_->pred_contribs_binned(ds.bins(),
                                                                std::span<double>{out},
                                                                ds.n_features());
                             }
                         });
    }

    void save(std::string const &path) const
    {
        bonsai::io::save_booster(*booster_, path, mappers_, cfg_);
    }

    std::vector<uint8_t> save_bytes() const
    {
        return bonsai::io::save_booster_bytes(*booster_, mappers_, cfg_);
    }

    nb::ndarray<nb::numpy, double> feature_importance(std::string const &type) const
    {
        bonsai::ImportanceType const t = [&]
        {
            if (type == "gain")
            {
                return bonsai::ImportanceType::gain;
            }
            if (type == "split")
            {
                return bonsai::ImportanceType::split;
            }
            throw std::invalid_argument("importance type must be 'gain' or 'split'");
        }();
        auto out =
            std::make_unique<std::vector<double>>(booster_->feature_importance(t));
        out->resize(std::max(out->size(), mappers_.size()), 0.0);
        size_t const n = out->size();
        return to_numpy(std::move(out), {n});
    }

    size_t n_iters() const
    {
        return booster_->n_iters();
    }

    std::string config_toml() const
    {
        return bonsai::config::dump_toml(cfg_);
    }

    std::string objective_name() const
    {
        return cfg_.dispatch.objective_name;
    }

    size_t n_classes() const
    {
        return cfg_.dispatch.objective_name == "softmax" ? cfg_.objective.n_classes : 0;
    }

    size_t n_targets() const
    {
        return cfg_.objective.n_targets;
    }

    std::vector<std::string> feature_names() const
    {
        auto const names = mappers_.feature_names();
        return {names.begin(), names.end()};
    }

  private:
    void require_proba_objective() const
    {
        if (booster_->score_width() == 1 && cfg_.dispatch.objective_name != "logloss")
        {
            throw std::invalid_argument(
                std::format("predict_proba is only defined for classification "
                            "objectives (logloss/softmax); this model was trained "
                            "with '{}'",
                            cfg_.dispatch.objective_name));
        }
    }

    void apply_link_inverse(bonsai::floats_out scores) const
    {
        bonsai::apply_link_inverse_by_name(cfg_.dispatch.objective_name, scores);
    }

    template <typename ProbaFn, typename MarginFn>
    nb::ndarray<nb::numpy, double> proba_columns(size_t n, ProbaFn &&proba,
                                                 MarginFn &&margin) const
    {
        size_t const w    = booster_->score_width();
        auto const   fill = [&](std::vector<double> &out)
        {
            if (w > 1)
            {
                proba(std::span<double>{out});
                return;
            }
            std::vector<float> margins(n, 0.0F);
            margin(bonsai::floats_out{margins});
            apply_link_inverse(margins);
            std::ranges::copy(margins, out.begin());
        };
        return w > 1 ? emit<double>({n, w}, fill) : emit<double>({n}, fill);
    }

    template <typename Fill>
    nb::ndarray<nb::numpy, float> prediction_columns(size_t n, Fill &&fill) const
    {
        size_t const w = booster_->prediction_width();
        return w > 1 ? emit<float>({n, w}, fill) : emit<float>({n}, fill);
    }

    template <typename StagedFn>
    nb::ndarray<nb::numpy, float> staged_columns(size_t n, StagedFn &&staged) const
    {
        size_t const k      = booster_->n_iters();
        size_t const w      = booster_->prediction_width();
        size_t const stride = n * w;
        auto const   fill   = [&](std::vector<float> &out)
        {
            staged(out);
            for (size_t t = 0; t < k; ++t)
            {
                apply_link_inverse(std::span{out}.subspan(t * stride, stride));
            }
        };
        return w > 1 ? emit<float>({k, n, w}, fill) : emit<float>({k, n}, fill);
    }

    template <typename Fill>
    nb::ndarray<nb::numpy, double> contrib_columns(size_t n, size_t n_features,
                                                   Fill &&fill) const
    {
        size_t const width = booster_->score_width();
        return width > 1 ? emit<double>({n, width, n_features + 1}, fill)
                         : emit<double>({n, n_features + 1}, fill);
    }

    struct DeviceReady
    {
        std::shared_ptr<bonsai::IngestPlane const> plane;
        size_t                                     n_rows;
        size_t                                     n_features;
        std::vector<bonsai::row_id_t>              rows;
    };

    std::optional<DeviceReady> device_ready(Dataset const &ds) const
    {
        auto const &bins  = ds.bins();
        auto const  plane = bins.ingest_plane();
        if (!plane || booster_->device_plan_input(0).trees.empty())
        {
            return std::nullopt;
        }
        auto const &view = bins.row_view();
        return DeviceReady{plane, bins.plane_n_rows(), bins.n_features(),
                           view.is_identity() ? std::vector<bonsai::row_id_t>{}
                                              : view.materialize()};
    }

    template <typename Scalar, typename Walk>
    bool walk_outputs_on_device(DeviceReady const &ready, size_t width, size_t cells,
                                std::span<Scalar> out, Walk const &walk) const
    {
        if (width == 1)
        {
            return walk(0, out);
        }
        size_t const positions = ready.rows.empty() ? ready.n_rows : ready.rows.size();
        std::vector<Scalar> column(positions * cells);
        auto const          block = std::mdspan(out.data(), positions, width, cells);
        auto const          col   = std::mdspan(column.data(), positions, cells);
        for (size_t k = 0; k < width; ++k)
        {
            if (!walk(k, std::span<Scalar>{column}))
            {
                return false;
            }
            for (size_t i = 0; i < positions; ++i)
            {
                for (size_t c = 0; c < cells; ++c)
                {
                    block[i, k, c] = col[i, c];
                }
            }
        }
        return true;
    }

    bool predict_on_device(Dataset const &ds, std::vector<float> &out,
                           size_t num_iteration) const
    {
        auto const ready = device_ready(ds);
        if (!ready || !booster_->device_plan_available(num_iteration))
        {
            return false;
        }
        return walk_outputs_on_device<float>(
            *ready, booster_->prediction_width(), 1, std::span<float>{out},
            [&](size_t k, std::span<float> column)
            {
                auto const plan =
                    plan_cache_->predict(booster_->device_plan_input(k), k, mappers_);
                return plan && bonsai::cuda_predict(*plan, *ready->plane, ready->n_rows,
                                                    ready->n_features, ready->rows,
                                                    num_iteration, column);
            });
    }

    bool contribs_on_device(Dataset const &ds, std::span<double> out) const
    {
        auto const ready = device_ready(ds);
        if (!ready)
        {
            return false;
        }
        return walk_outputs_on_device<double>(
            *ready, booster_->score_width(), ready->n_features + 1, out,
            [&](size_t k, std::span<double> column)
            {
                auto const plan =
                    plan_cache_->shap(booster_->device_plan_input(k), k, mappers_);
                return plan && bonsai::cuda_pred_contribs(
                                   *plan, *ready->plane, ready->n_rows,
                                   ready->n_features, ready->rows, column);
            });
    }

    std::unique_ptr<bonsai::IBooster> booster_;
    bonsai::BinMappers                mappers_;
    bonsai::Config                    cfg_;
    std::vector<float>                eval_history_;
    std::shared_ptr<DevicePlanCache>  plan_cache_ = std::make_shared<DevicePlanCache>();
};

using EvalSet = std::variant<std::pair<array_2d, array_1d>, Dataset const *>;

void check_eval_labels(bonsai::floats_view labels, bonsai::Config const &cfg)
{
    auto const kind = bonsai::task_kind_by_name(cfg.dispatch.objective_name);
    if (kind == bonsai::TaskKind::regression)
    {
        return;
    }
    auto const n_classes =
        kind == bonsai::TaskKind::binary_classification ? 2U : cfg.objective.n_classes;
    float const top = static_cast<float>(n_classes - 1);
    for (float const label : labels)
    {
        if (label >= 0.0F && label <= top && label == std::floor(label))
        {
            continue;
        }
        throw std::invalid_argument(
            std::format("eval_set label {} is not one of the encoded class ids 0..{} "
                        "this objective scores against. A Dataset is built before "
                        "fit has seen the classes, so encode its labels first "
                        "(np.searchsorted(clf.classes_, y_valid)) or pass "
                        "eval_set=(X_valid, y_valid).",
                        label, n_classes - 1));
    }
}

void check_eval_dataset_matches_fit(Dataset const &dataset, bonsai::Config const &cfg,
                                    bonsai::BinMappers const &mappers)
{
    if (dataset.n_targets() != cfg.objective.n_targets)
    {
        throw std::invalid_argument(
            std::format("eval_set carries {} target{} per row and this fit trains {}",
                        dataset.n_targets(), dataset.n_targets() == 1 ? "" : "s",
                        cfg.objective.n_targets));
    }
    if (!mappers.same_cuts(dataset.loaded().mappers))
    {
        throw std::invalid_argument(
            "the eval_set Dataset was binned with different cut points than this "
            "fit's training data, so its bins name different splits. Build it "
            "against the training data: bonsai.Dataset(X_valid, y_valid, "
            "reference=train_dataset).");
    }
    if (!dataset.bins().weights().empty())
    {
        throw std::invalid_argument(
            "the eval_set Dataset carries sample weights, which the validation "
            "loss does not apply: it is the unweighted metric. Drop the weight "
            "argument from the eval-set Dataset rather than have it ignored.");
    }
}

bonsai::cli::ValidationRef
resolve_eval_dataset(Dataset const &dataset, bonsai::Config const &cfg, bool warm_start)
{
    if (!dataset.has_host_matrix() && (warm_start || !dataset.bins().bins_are_u8()))
    {
        throw std::invalid_argument(
            "this eval_set Dataset was built from device-resident (DLPack) input "
            "and kept no host matrix, but this fit scores it from raw rows (an "
            "init_model warm start, or bins above 255 that have no row-major "
            "mirror). Pass eval_set=(X_valid, y_valid), or build the Dataset "
            "from a host array.");
    }
    if (!dataset.is_view())
    {
        if (warm_start || !dataset.bins().bins_are_u8())
        {
            dataset.stage_raw_rows();
        }
        check_eval_labels(dataset.train_data().plane_labels(), cfg);
        return std::cref(dataset.train_data());
    }
    if (warm_start)
    {
        dataset.refuse_view("eval_set", "seeds an init_model warm start from raw "
                                        "rows, which are its parent's");
    }
    if (!dataset.bins().bins_are_u8())
    {
        dataset.refuse_view("eval_set",
                            "carries more than 255 bins, which have no row-major "
                            "mirror for the binned walk to route, leaving only the "
                            "raw rows its parent retained");
    }
    check_eval_labels(dataset.row_view().gather(dataset.train_data().plane_labels(),
                                                dataset.n_targets()),
                      cfg);
    return std::cref(dataset.train_data());
}

bonsai::cli::ValidationRef
resolve_eval_set(std::optional<EvalSet> const &eval_set, bonsai::Config const &cfg,
                 bonsai::BinMappers const &mappers, bool warm_start,
                 std::optional<bonsai::cli::LabeledData> &owned)
{
    if (!eval_set)
    {
        return std::nullopt;
    }
    if (auto const *const arrays =
            std::get_if<std::pair<array_2d, array_1d>>(&*eval_set))
    {
        bonsai::require_n_features(arrays->first.shape(1), mappers.size(),
                                   "the matrix passed as eval_set");
        owned = make_validation_labeled(arrays->first, arrays->second,
                                        cfg.objective.n_targets);
        check_eval_labels(owned->labels, cfg);
        return std::cref(*owned);
    }
    Dataset const &dataset = *std::get<Dataset const *>(*eval_set);
    check_eval_dataset_matches_fit(dataset, cfg, mappers);
    return resolve_eval_dataset(dataset, cfg, warm_start);
}

using ConfigPairs = std::vector<std::pair<std::string, std::string>>;

std::string config_str(nb::handle value)
{
    if (nb::isinstance<nb::bool_>(value))
    {
        return nb::cast<bool>(value) ? "true" : "false";
    }
    if (nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value))
    {
        std::string joined;
        bool        first = true;
        for (nb::handle item : nb::borrow<nb::object>(value))
        {
            if (!first)
            {
                joined += ',';
            }
            joined += nb::cast<std::string>(nb::str(item));
            first = false;
        }
        return joined;
    }
    return nb::cast<std::string>(nb::str(value));
}

constexpr std::string_view k_interaction_key = "tree.interaction_constraints";

std::string interaction_group_str(nb::handle group)
{
    if (nb::isinstance<nb::list>(group) || nb::isinstance<nb::tuple>(group))
    {
        std::string members;
        for (nb::handle member : nb::borrow<nb::object>(group))
        {
            members += members.empty() ? "" : "+";
            members += nb::cast<std::string>(nb::str(member));
        }
        return members;
    }
    std::string text = nb::cast<std::string>(nb::str(group));
    std::ranges::replace(text, ',', '+');
    return text;
}

std::string interaction_groups_str(nb::handle value)
{
    if (!nb::isinstance<nb::list>(value) && !nb::isinstance<nb::tuple>(value))
    {
        return config_str(value);
    }
    std::string joined;
    for (nb::handle group : nb::borrow<nb::object>(value))
    {
        joined += joined.empty() ? "" : ",";
        joined += interaction_group_str(group);
    }
    return joined;
}

using ParamItems = std::vector<std::pair<std::string, nb::object>>;

ParamItems items_from_params(nb::object params)
{
    if (params.is_none())
    {
        return {};
    }
    if (nb::hasattr(params, "to_dict"))
    {
        if (nb::object const to_dict = params.attr("to_dict");
            PyCallable_Check(to_dict.ptr()) != 0)
        {
            params = to_dict();
        }
    }
    if (!nb::hasattr(params, "items"))
    {
        throw nb::type_error(
            std::format(
                "params must be a bonsai.Params, a mapping of dotted keys, or "
                "None; got {}. For legacy (key, value) pairs, pass dict(pairs).",
                nb::cast<std::string>(nb::str(params.type().attr("__name__"))))
                .c_str());
    }
    ParamItems       out;
    nb::object const items = params.attr("items")();
    for (nb::handle item : items)
    {
        nb::object const entry = nb::borrow<nb::object>(item);
        nb::object const key   = entry[0];
        if (!nb::isinstance<nb::str>(key))
        {
            throw nb::type_error(
                std::format("params keys must be dotted config keys (str); got {}",
                            nb::cast<std::string>(nb::str(key.type().attr("__name__"))))
                    .c_str());
        }
        out.emplace_back(nb::cast<std::string>(key), nb::object(entry[1]));
    }
    return out;
}

std::vector<std::string> stated_keys(ParamItems const &items)
{
    return items | std::views::keys | std::ranges::to<std::vector<std::string>>();
}

ConfigPairs render_params(ParamItems const &items)
{
    ConfigPairs pairs;
    pairs.reserve(items.size());
    for (auto const &[key, value] : items)
    {
        pairs.emplace_back(key, key == k_interaction_key ? interaction_groups_str(value)
                                                         : config_str(value));
    }
    return pairs;
}

constexpr std::string_view k_monotone_key = "tree.monotone_constraints";

nb::object take_named_monotone(ParamItems &items)
{
    for (auto it = items.begin(); it != items.end(); ++it)
    {
        if (it->first != k_monotone_key || !nb::hasattr(it->second, "items"))
        {
            continue;
        }
        nb::object const mapping = it->second;
        items.erase(it);
        return mapping;
    }
    return nb::none();
}

std::vector<int> monotone_from_mapping(nb::handle                   mapping,
                                       std::span<std::string const> names)
{
    std::vector<int>         out(names.size(), 0);
    std::vector<std::string> unknown;
    for (nb::handle item : mapping.attr("items")())
    {
        nb::object const entry = nb::borrow<nb::object>(item);
        auto const       name  = nb::cast<std::string>(nb::str(entry[0]));
        auto const       at    = std::ranges::find(names, name);
        if (at == names.end())
        {
            unknown.push_back(name);
            continue;
        }
        nb::object const value = entry[1];
        if (!nb::isinstance<nb::int_>(value) || std::abs(nb::cast<int>(value)) > 1)
        {
            throw std::invalid_argument(std::format(
                "{}['{}'] must be the int -1, 0, or 1; got {}", k_monotone_key, name,
                nb::cast<std::string>(nb::repr(value))));
        }
        out[static_cast<size_t>(at - names.begin())] = nb::cast<int>(value);
    }
    if (unknown.empty())
    {
        return out;
    }
    std::string listed;
    for (auto const &name : unknown)
    {
        listed += (listed.empty() ? "'" : ", '") + name + "'";
    }
    throw std::invalid_argument(
        std::format("{} names features the training data does not have: {}. It "
                    "carries {} feature names.",
                    k_monotone_key, listed, names.size()));
}

bool put_monotone(ParamItems &items, nb::handle named,
                  std::span<std::string const> names)
{
    if (named.is_none())
    {
        return false;
    }
    items.emplace_back(std::string{k_monotone_key},
                       nb::cast(monotone_from_mapping(named, names)));
    return true;
}

bonsai::Config config_from_params(ConfigPairs const &params)
{
    std::vector<bonsai::config::Override> overrides;
    overrides.reserve(params.size());
    for (auto const &[key, value] : params)
    {
        overrides.push_back({.key = key, .value = value});
    }
    return bonsai::config::resolve("", overrides);
}

template <typename T> char const *py_type_token()
{
    if constexpr (std::is_same_v<T, bool>)
    {
        return "bool";
    }
    else if constexpr (std::is_same_v<T, std::string>)
    {
        return "str";
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        return "float";
    }
    else if constexpr (std::is_same_v<T, std::vector<std::string>>)
    {
        return "list[str]";
    }
    else if constexpr (std::is_same_v<T, std::vector<int>>)
    {
        return "list[int]";
    }
    else
    {
        static_assert(std::is_integral_v<T>, "unmapped config field type");
        return "int";
    }
}

template <typename Sub, typename T>
void append_field(nb::list &fields, Sub const &sub,
                  bonsai::config::internal::Field<Sub, T> const &f)
{
    nb::dict d;
    d["name"]    = std::string{f.leaf};
    d["type"]    = py_type_token<T>();
    d["default"] = nb::cast(sub.*(f.member));
    fields.append(d);
}

template <typename Sec>
void append_section(nb::list &sections, bonsai::Config const &defaults, Sec const &sec)
{
    nb::list fields;
    std::apply([&](auto const &...fs)
               { (..., append_field(fields, defaults.*(sec.sub), fs)); }, sec.fields);
    nb::dict s;
    s["section"] = std::string{sec.name};
    s["fields"]  = fields;
    sections.append(s);
}

nb::list params_schema()
{
    bonsai::Config const defaults{};
    nb::list             sections;
    std::apply([&](auto const &...secs)
               { (..., append_section(sections, defaults, secs)); },
               bonsai::config::internal::all_sections);
    return sections;
}

std::optional<bonsai::io::LoadedBooster>
load_init(std::optional<std::string> const &init_model)
{
    if (!init_model)
    {
        return std::nullopt;
    }
    return bonsai::io::load_booster(*init_model);
}

bonsai::Config reconcile_init(bonsai::Config                                  cfg,
                              std::optional<bonsai::io::LoadedBooster> const &init,
                              ParamItems const                               &items)
{
    if (!init)
    {
        return cfg;
    }
    return bonsai::cli::reconcile_warm_start(std::move(cfg), init->cfg,
                                             stated_keys(items));
}

bool names_its_columns(std::span<std::string const> names)
{
    return !std::ranges::equal(names,
                               bonsai::detail::numbered_feature_names(names.size()));
}

void require_model_names(std::span<std::string const> fitted,
                         std::span<std::string const> given)
{
    if (!names_its_columns(fitted) || !names_its_columns(given))
    {
        return;
    }
    auto const [model_name, dataset_name] = std::ranges::mismatch(fitted, given);
    if (model_name == fitted.end())
    {
        return;
    }
    throw std::invalid_argument(
        std::format("init_model names column {} '{}' and the dataset names it '{}'; a "
                    "warm start needs the model's columns in the model's order",
                    model_name - fitted.begin(), *model_name, *dataset_name));
}

void require_model_columns(bonsai::BinMappers const &model,
                           bonsai::BinMappers const &dataset)
{
    if (!model.same_cuts(dataset))
    {
        throw std::invalid_argument(
            "init_model's cuts disagree with the dataset's; a warm start "
            "needs the dataset binned with the model's own cuts");
    }
    require_model_names(model.feature_names(), dataset.feature_names());
}

void adopt_label_width(bonsai::Config &cfg, size_t width)
{
    if (cfg.objective.n_targets == 1)
    {
        cfg.objective.n_targets = static_cast<uint32_t>(width);
    }
}

void require_label_width(bonsai::Config const &cfg, size_t width)
{
    if (cfg.objective.n_targets != width)
    {
        throw std::invalid_argument(
            std::format("objective.n_targets is {} and y carries {} target{} per row",
                        cfg.objective.n_targets, width, width == 1 ? "" : "s"));
    }
}

void require_built_in_metrics(std::string_view                key,
                              std::vector<std::string> const &names,
                              bonsai::TaskKind                task)
{
    for (auto const &name : names)
    {
        try
        {
            bonsai::resolve_metric_for_task(name, task);
        }
        catch (std::runtime_error const &e)
        {
            throw std::invalid_argument(std::format("{}: {}", key, e.what()));
        }
    }
}

void require_built_in_metrics(bonsai::Config const &cfg)
{
    auto const task = bonsai::task_kind_by_name(cfg.dispatch.objective_name);
    require_built_in_metrics("metrics.fit", cfg.metrics.fit, task);
    require_built_in_metrics("metrics.eval", cfg.metrics.eval, task);
}

Model run_fit(bonsai::Config cfg, bonsai::cli::LabeledData const &train,
              bonsai::BinMappers mappers, std::optional<EvalSet> const &eval_set,
              std::optional<bonsai::io::LoadedBooster> init)
{
    require_built_in_metrics(cfg);
    size_t const width = train.dataset.n_targets();
    if (!init)
    {
        adopt_label_width(cfg, width);
    }
    require_label_width(cfg, width);
    std::optional<bonsai::cli::LabeledData> owned;
    bonsai::cli::ValidationRef const        validation =
        resolve_eval_set(eval_set, cfg, mappers, init.has_value(), owned);
    std::vector<float> history;
    auto               initial = init ? std::move(init->booster) : nullptr;
    auto               booster = bonsai::cli::train_with_progress(
        cfg, train, validation, {}, std::move(initial), std::ref(history));
    return Model{std::move(booster), std::move(mappers), std::move(cfg),
                 std::move(history)};
}

Model train(nb::object const &params, nb::handle X, nb::handle y,
            std::optional<EvalSet> const     &eval_set,
            std::optional<std::string> const &init_model, nb::handle sample_weight,
            std::optional<std::vector<std::string>> const &feature_names)
{
    if (feature_names && init_model)
    {
        throw std::invalid_argument(
            "feature_names cannot be given with init_model: a warm start keeps "
            "the loaded model's feature names");
    }
    ParamItems           items          = items_from_params(params);
    nb::object const     named_monotone = take_named_monotone(items);
    bonsai::Config const placement      = config_from_params(render_params(items));
    bonsai::parallel::set_n_threads(placement.parallel.n_threads);
    bonsai::parallel::FitPlace const placed;

    auto const [xarg, yarg, warg] = resolve_inputs(
        X, y, sample_weight, placement.parallel.device_id, "sample_weight", "");
    auto                     init = load_init(init_model);
    std::vector<std::string> names =
        resolve_feature_names(xarg.n_features, feature_names);
    put_monotone(items, named_monotone,
                 init ? init->mappers.feature_names()
                      : std::span<std::string const>{names});
    bonsai::Config cfg =
        reconcile_init(config_from_params(render_params(items)), init, items);

    nb::gil_scoped_release release;

    if (init)
    {
        bonsai::require_n_features(xarg.n_features, init->mappers.size(),
                                   "the matrix passed to fit(init_model=...)");
    }
    bool const on_device = bonsai::grower_runs_on_device(cfg.dispatch.grower_name);
    bonsai::floats_view const wview = warg ? warg->view() : bonsai::floats_view{};
    auto                      loaded =
        ingest_training(xarg, yarg.view(), wview, cfg, on_device,
                        init ? std::optional{std::move(init->mappers)} : std::nullopt,
                        std::move(names));
    return run_fit(std::move(cfg), loaded.train, std::move(loaded.mappers), eval_set,
                   std::move(init));
}

Model train_dataset(nb::object const &params, Dataset const &dataset,
                    std::optional<EvalSet> const     &eval_set,
                    std::optional<std::string> const &init_model)
{
    ParamItems       items = items_from_params(params);
    nb::object const named = take_named_monotone(items);
    put_monotone(items, named, dataset.loaded().mappers.feature_names());
    for (auto const &[key, value] : items)
    {
        if (key.starts_with("bin_mapper."))
        {
            throw std::invalid_argument(
                "bin_mapper.* is fixed when training from a prebuilt Dataset; set "
                "max_bin/n_samples/seed/min_data_in_bin at Dataset construction "
                "instead");
        }
    }
    bonsai::Config cfg = config_from_params(render_params(items));
    if (auto const resident = dataset.device_id();
        resident && *resident != cfg.parallel.device_id)
    {
        throw std::invalid_argument(std::format(
            "this Dataset is binned on CUDA device {}; parallel.device_id={} would "
            "train on another device. Train with device_id={} or rebuild the Dataset "
            "on that device.",
            *resident, cfg.parallel.device_id, *resident));
    }
    bonsai::parallel::set_n_threads(cfg.parallel.n_threads);
    bonsai::parallel::FitPlace const placed;
    auto                             init = load_init(init_model);
    if (init)
    {
        require_model_columns(init->mappers, dataset.loaded().mappers);
    }
    cfg            = reconcile_init(std::move(cfg), init, items);
    cfg.bin_mapper = dataset.bin_config();
    nb::gil_scoped_release release;
    return run_fit(std::move(cfg), dataset.train_data(), dataset.loaded().mappers,
                   eval_set, std::move(init));
}

Model load(std::string const &path)
{
    auto loaded = bonsai::io::load_booster(path);
    return Model{std::move(loaded.booster), std::move(loaded.mappers),
                 std::move(loaded.cfg)};
}

std::string dataset_repr(Dataset const &d)
{
    std::string const view =
        d.is_view()
            ? std::format(", view: {}, density {:.2f}, shares parent plane",
                          view_shape_phrase(d.row_view()), d.row_view().density())
            : "";
    return std::format("Dataset({} x {}, {}{})", d.n_rows(), d.n_features(), d.device(),
                       view);
}

constexpr std::string_view k_params_sig =
    "params: bonsai.params.Params | collections.abc.Mapping[str, object] | None";

constexpr std::string_view k_eval_and_init_sig =
    "eval_set: tuple[Annotated[NDArray[numpy.float32], dict(shape=(None, None), "
    "order='C', device='cpu', writable=False)], Annotated[NDArray[numpy.float32], "
    "dict(shape=(None,), order='C', device='cpu', writable=False)]] | Dataset | "
    "None = None, init_model: str | None = None";

} // namespace

NB_MODULE(_bonsai, m)
{
    m.doc() = "bonsai gradient-boosted trees (native module)";

    nb::class_<Model>(m, "Model", "A trained booster: predict, explain, save.")
        .def("predict",
             nb::overload_cast<array_2d const &, size_t>(&Model::predict, nb::const_),
             nb::arg("X"), nb::arg("num_iteration") = 0,
             "Predict on the response scale (the objective's link inverse "
             "applied).\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "X : float32 array, shape (n_rows, n_features), or Dataset\n"
             "    Row-major features. A Dataset carrying this model's cuts "
             "routes in bin space (device-resident builds included), "
             "bit-identical to the raw walk; other Datasets read the matrix "
             "they retained.\n"
             "num_iteration : int, default 0\n"
             "    Predict with only the first ``num_iteration`` boosting "
             "rounds; 0 uses all.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "float32 array, shape (n_rows,) or (n_rows, n_targets)\n"
             "    One prediction per row; a multi-target model returns one "
             "column per target. A softmax model returns the argmax class id "
             "of each row; ``predict_proba`` gives the probabilities.")
        .def("predict",
             nb::overload_cast<Dataset const &, size_t>(&Model::predict, nb::const_),
             nb::arg("X"), nb::arg("num_iteration") = 0)
        .def("predict_proba",
             nb::overload_cast<array_2d const &>(&Model::predict_proba, nb::const_),
             nb::arg("X"),
             "Per-class probabilities for classification models.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "X : float32 array, shape (n_rows, n_features), or Dataset\n"
             "    Row-major features; a Dataset with this model's cuts "
             "routes in bin space, others read the matrix they retained.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "float64 array\n"
             "    Softmax models return ``(n_rows, n_classes)``, a row-wise "
             "softmax of the class logits; logloss returns ``(n_rows,)`` with "
             "P(class 1) via the link inverse.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    For non-classification objectives: the mse link inverse is "
             "the identity, so raw margins would be silently mislabeled as "
             "probabilities.")
        .def("predict_proba",
             nb::overload_cast<Dataset const &>(&Model::predict_proba, nb::const_),
             nb::arg("X"))
        .def("staged_predict",
             nb::overload_cast<array_2d const &>(&Model::staged_predict, nb::const_),
             nb::arg("X"),
             "Predictions after each boosting iteration.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "X : float32 array, shape (n_rows, n_features), or Dataset\n"
             "    Row-major features; a Dataset with this model's cuts "
             "routes in bin space, others read the matrix they retained.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "float32 array, shape (n_iters, n_rows) or (n_iters, n_rows, n_targets)\n"
             "    Entry t is the response-scale prediction using rounds 0..t, "
             "shaped as ``predict`` returns it (argmax class ids for a softmax "
             "model).")
        .def("staged_predict",
             nb::overload_cast<Dataset const &>(&Model::staged_predict, nb::const_),
             nb::arg("X"))
        .def("predict_leaf",
             nb::overload_cast<array_2d const &>(&Model::predict_leaf, nb::const_),
             nb::arg("X"),
             "The leaf each row lands in, one column per tree.\n"
             "\n"
             "Width-1 objectives have one tree per round, so the columns are "
             "the boosting rounds in order. Softmax models grow one tree per "
             "class per round and the columns stay in that order, so column t "
             "is round ``t // n_classes``, class ``t % n_classes``.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "X : float32 array, shape (n_rows, n_features), or Dataset\n"
             "    Row-major features; a Dataset with this model's cuts "
             "routes in bin space, others read the matrix they retained.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "uint32 array, shape (n_rows, n_trees)\n"
             "    Leaf node id per (row, tree).")
        .def("predict_leaf",
             nb::overload_cast<Dataset const &>(&Model::predict_leaf, nb::const_),
             nb::arg("X"))
        .def("dump", &Model::dump,
             "The trees as human-readable text, with feature names.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "str\n"
             "    One block per tree.")
        .def("pred_contribs",
             nb::overload_cast<array_2d const &>(&Model::pred_contribs, nb::const_),
             nb::arg("X"),
             "TreeSHAP feature contributions, last column the bias.\n"
             "\n"
             "Each row sums to the raw (pre-link) prediction exactly.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "X : float32 array, shape (n_rows, n_features), or Dataset\n"
             "    Row-major features; a Dataset with this model's cuts "
             "routes in bin space, others read the matrix they retained.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "float64 array\n"
             "    ``(n_rows, n_features + 1)``; multiclass models return "
             "``(n_rows, n_classes, n_features + 1)`` and multi-target models "
             "``(n_rows, n_targets, n_features + 1)``.")
        .def("pred_contribs",
             nb::overload_cast<Dataset const &>(&Model::pred_contribs, nb::const_),
             nb::arg("X"))
        .def("feature_importance", &Model::feature_importance, nb::arg("type") = "gain",
             "Per-feature importance, padded to the trained feature count.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "type : {'gain', 'split'}, default 'gain'\n"
             "    'gain' is total loss reduction; 'split' is split count.\n"
             "\n"
             "Returns\n"
             "-------\n"
             "float64 array, shape (n_features,)\n"
             "    Importance per feature; features never split score 0.\n"
             "\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    For any other ``type`` string.")
        .def("save", &Model::save, nb::arg("path"),
             "Save the model (MessagePack) with its bin mappers and config.\n"
             "\n"
             "Parameters\n"
             "----------\n"
             "path : str\n"
             "    Output file; ``bonsai.load(path)`` restores the model.")
        .def(
            "__getstate__",
            [](Model const &m)
            {
                auto const bytes = m.save_bytes();
                return nb::bytes(reinterpret_cast<char const *>(bytes.data()),
                                 bytes.size());
            },
            "Pickle support: the same bytes ``save`` writes, so a pickled\n"
            "Model and a saved file restore identically (neither carries\n"
            "the eval history).")
        .def("__setstate__",
             [](Model &m, nb::bytes const &state)
             {
                 auto const *const first =
                     reinterpret_cast<uint8_t const *>(state.c_str());
                 std::vector<uint8_t> const bytes(first, first + state.size());
                 auto loaded = bonsai::io::load_booster_bytes(bytes);
                 new (&m) Model{std::move(loaded.booster), std::move(loaded.mappers),
                                std::move(loaded.cfg)};
             })
        .def_prop_ro("n_iters", &Model::n_iters, "Boosting rounds this model carries.")
        .def_prop_ro("eval_history", &Model::eval_history,
                     "Per-round valid loss from fit (objective's own eval "
                     "metric); empty without an eval set or after load(). "
                     "Indexed by absolute model round: after an init_model "
                     "warm start the pre-existing rounds appear as NaN "
                     "placeholders.")
        .def_prop_ro("config_toml", &Model::config_toml,
                     "The resolved training config, rendered as TOML.")
        .def_prop_ro("objective_name", &Model::objective_name,
                     "The objective this model was trained with (e.g. mse, "
                     "logloss, softmax).")
        .def_prop_ro("n_targets", &Model::n_targets,
                     "Targets per row of a multi-target regression; 1 otherwise.")
        .def_prop_ro("n_classes", &Model::n_classes,
                     "Class count for softmax models; 0 for every other "
                     "objective (including binary logloss).")
        .def_prop_ro("feature_names", &Model::feature_names,
                     "One name per feature, in column order: the names the fit "
                     "was given, or the synthesized ``f0``..``fN``. Survives "
                     "save/load, and its length is the model's feature count.")
        .def("__repr__",
             [](Model const &mo)
             {
                 return std::format("Model(objective='{}', n_iters={})",
                                    mo.objective_name(), mo.n_iters());
             });

    constexpr bonsai::ParallelConfig k_parallel_defaults{};
    nb::class_<Dataset>(m, "Dataset", "A pre-binned dataset, reusable across fits.")
        .def(
            nb::init<nb::handle, nb::handle, nb::handle, std::optional<int>,
                     std::optional<size_t>, std::optional<uint64_t>, std::optional<int>,
                     std::optional<std::map<size_t, array_1d>> const &,
                     std::optional<std::string> const &, std::optional<uint32_t>,
                     uint32_t, Dataset const *,
                     std::optional<std::vector<std::string>> const &, bool>(),
            nb::arg("X"), nb::arg("y"), nb::arg("weight") = nb::none(),
            nb::arg("max_bin") = nb::none(), nb::arg("n_samples") = nb::none(),
            nb::arg("seed") = nb::none(), nb::arg("min_data_in_bin") = nb::none(),
            nb::arg("bin_edges") = nb::none(), nb::arg("device") = nb::none(),
            nb::arg("device_id")        = nb::none(),
            nb::arg("n_threads")        = k_parallel_defaults.n_threads,
            nb::arg("reference").none() = nb::none(),
            nb::arg("feature_names") = nb::none(), nb::arg("release_memory") = false,
            "A pre-binned dataset: bins X once at construction.\n"
            "\n"
            "Reused across ``train(params, dataset)`` calls (hyperparameter "
            "search / CV), skipping the per-fit bin pass. All bin_mapper "
            "settings are fixed here.\n"
            "\n"
            "Parameters\n"
            "----------\n"
            "X : float32 array, shape (n_rows, n_features)\n"
            "    Row-major features, at least one row and one column; any DLPack "
            "producer. A device-resident X (cupy, torch, jax) is binned on the GPU in "
            "place, with no host round trip.\n"
            "y : float32 array, shape (n_rows,) or (n_rows, n_targets)\n"
            "    Labels, one per row or a row of targets per row, all finite. "
            "May be device-resident; downloaded once, labels stay on the host.\n"
            "weight : float32 array, shape (n_rows,), optional\n"
            "    Per-row weights, finite and >= 0; the same device rules as ``y``.\n"
            "max_bin, n_samples, seed, min_data_in_bin : optional\n"
            "    Bin-mapper settings, fixed at construction. Unset means the "
            "library default, or the reference's value in the ``reference=`` "
            "form.\n"
            "bin_edges : dict of {int: float32 array}, optional\n"
            "    Column index to its explicit interior cut points (strictly "
            "increasing; k edges give k+1 bins). Listed columns skip quantile "
            "fitting, and the edges travel inside the model artifact, so "
            "predict/save/load work on raw values with no external "
            "transform.\n"
            "device : {'cpu', 'cuda'}, optional\n"
            "    Defaults to where X already is, or to the reference's device "
            "in the ``reference=`` form (an explicit ``'cpu'`` overrides it). "
            "``'cuda'`` bins on the GPU "
            "and keeps the matrix resident there, so every cuda_* fit adopts "
            "it with no upload (a sweep uploads once, not once per fit); it "
            "raises without a CUDA build and a visible device, and a later "
            "``parallel.device_id`` that disagrees with ``device_id`` raises "
            "rather than migrating. A device-binned Dataset handed to a CPU "
            "grower materializes host bins once, on first use.\n"
            "device_id : int, optional\n"
            "    CUDA device the binned matrix lives on. Unset means the "
            "reference's device in the ``reference=`` form, else 0.\n"
            "n_threads : int, default 0\n"
            "    Sizes the binning pass (0 = auto), the way "
            "``parallel.n_threads`` sizes a fit.\n"
            "reference : Dataset, optional\n"
            "    Bin with this dataset's cut points instead of fitting our "
            "own, which is what a validation set needs: the result can be "
            "handed to ``train(..., eval_set=valid_dataset)`` and every fit "
            "routes it in bin space with no per-fit bin pass. Binning "
            "settings are inherited from the reference when left unset; "
            "setting one to a different value raises, as ``bin_edges`` and "
            "``feature_names`` do at all. ``device`` and ``device_id`` are "
            "inherited the same "
            "way, so a validation set lands beside its training set unless "
            "placed explicitly.\n"
            "feature_names : sequence of str, optional\n"
            "    One name per column, carried into the model: ``dump`` prints "
            "them and ``tree.monotone_constraints`` may be keyed by them. "
            "Unset, the columns get ``f0``..``fN``. Names must number the "
            "columns exactly and be unique, and cannot be given with "
            "``reference=``, which already names them. From pandas, "
            "``Dataset(df.values, y, feature_names=df.columns)``.\n"
            "release_memory : bool, default False\n"
            "    A device build leaves its freed copy of a host ``X``, four "
            "bytes a value against the one the Dataset keeps, pooled for the "
            "next build. True returns it to the driver when the build ends, "
            "with every other pooled byte nothing is using: the process then "
            "holds what is in use, and the next build and fit reserve again.")
        .def("__reduce__",
             [](Dataset const &) -> nb::object
             {
                 throw std::runtime_error(
                     "Dataset is not picklable: it holds binned columns (device "
                     "memory under device=\"cuda\") that no artifact carries. "
                     "Rebuild it from X and y in the target process, or pickle "
                     "the trained Model instead.");
             })
        .def_prop_ro("device", &Dataset::device,
                     "Where the binned columns live: \"cuda\" for a "
                     "device-binned dataset, \"cpu\" otherwise.")
        .def_prop_ro("n_rows", &Dataset::n_rows,
                     "Rows a fit visits: the binned matrix's, or the "
                     "selection's on a view.")
        .def_prop_ro("n_targets", &Dataset::n_targets,
                     "Targets per row: 1 for a vector ``y``, the columns of a 2-D one.")
        .def_prop_ro("n_features", &Dataset::n_features,
                     "Feature columns in the binned matrix.")
        .def_prop_ro("feature_names", &Dataset::feature_names,
                     "One name per column, in column order: the "
                     "``feature_names=`` given here, or the synthesized "
                     "``f0``..``fN``.")
        .def_prop_ro(
            "shape",
            [](Dataset const &d) { return nb::make_tuple(d.n_rows(), d.n_features()); },
            "(n_rows, n_features), the way an array reports it. IDE variable "
            "explorers read it for their size column.")
        .def("__len__", [](Dataset const &d) { return d.n_rows(); })
        .def_prop_ro("base", &Dataset::base,
                     "The Dataset whose binned plane this one selects rows out "
                     "of, or None when it owns its own, the way "
                     "``numpy.ndarray.base`` reads. A chained view names the "
                     "root, not the view it was taken from.")
        .def(
            "subset", [](nb::object self, nb::handle rows, nb::handle columns)
            { return nb::cast<Dataset const &>(self).subset(self, rows, columns); },
            nb::arg("rows") = nb::none(), nb::arg("columns") = nb::none(),
            nb::sig("def subset(self, "
                    "rows: slice | collections.abc.Sequence[int] | "
                    "NDArray[numpy.integer] | NDArray[numpy.bool] | None = None, "
                    "columns: slice | collections.abc.Sequence[int] | "
                    "collections.abc.Sequence[str] | NDArray[numpy.integer] | "
                    "NDArray[numpy.bool] | None = None) -> Dataset"),
            "Select rows and/or columns out of this Dataset.\n"
            "\n"
            "Rows share the parent's binned plane and cost nothing: a view of a "
            "device-resident parent predicts, explains and scores on the device, "
            "in place. Columns rewrite it: the kept columns are gathered into a "
            "plane the result owns, renumbered from zero, which packs them into "
            "full device tiles; rows apply first, so it gathers only survivors. "
            "The raw rows of a parent built from a host array are not copied "
            "with them: the result keeps its selection of that array and "
            "gathers the floats the first time something reads raw rows, which "
            "is ``predict`` under a model of other cut points, or an "
            "``eval_set`` scored under a warm start or above 255 bins. A fit "
            "never does. Leave the array unchanged until then.\n"
            "\n"
            "The result is a Dataset that ``train`` fits on the selected rows, "
            "that ``eval_set`` scores over exactly those rows, and that "
            "``predict`` and its family answer one row per selected row in the "
            "selection's order. Nothing is copied: the bins, the cut points "
            "and the row-major mirror stay with the parent, so k folds cost "
            "one plane rather than k. Selections compose, and positions are "
            "always into the Dataset they are given to.\n"
            "\n"
            "A fit over a view is about the selected rows and no others. It "
            "does not carry the rows left out through each finished tree the "
            "way a subsampled fit carries the rows its draw dropped, since "
            "those rejoin the next tree and a view's never do. So the rows "
            "outside the selection keep stale training scores. Nothing the "
            "view's fit produces reads them, and ``predict`` recomputes from "
            "the trees regardless.\n"
            "\n"
            "A fit over a view is the fit over the same rows binned again with "
            "``reference=``: byte for byte on a device grower, and on a host "
            "grower at one thread. A host fit on more threads can differ in "
            "rounding, since the fill adds a node's gradients in an order that "
            "follows its share of the plane. Two samplers are outside this. "
            "``mvs`` on a device grower takes a view's gradients and draw from "
            "the host and a copy's from the device. Where a view names a row "
            "twice, ``mvs`` weighs it once and ``goss`` scales its copies alike.\n"
            "\n"
            "Parameters\n"
            "----------\n"
            "rows : integer array, slice, or boolean mask\n"
            "    Which rows to keep. The order is kept as given and duplicates "
            "count once each, so a bootstrap draw weighs the way the "
            "materialized copy of it would. Out-of-range and negative indices "
            "raise: row ids index the binned plane and do not wrap.\n"
            "columns : integer array, slice, boolean mask, or feature names\n"
            "    Which features to keep, in the order given. Unlike rows this "
            "copies: the bins are gathered into a new plane, so the result "
            "owns its columns and its ``base`` is None. The gather stays "
            "wherever the parent's bins were: a device-resident parent is "
            "rewritten on the device and the result reports that device, so a "
            "feature-selection loop never round-trips through the host. "
            "Out-of-range, negative and repeated columns raise, and an unknown "
            "name raises KeyError.\n"
            "\n"
            "Returns\n"
            "-------\n"
            "Dataset\n"
            "    With ``rows=`` alone, a view whose ``base`` is the Dataset "
            "that owns the plane. With ``columns=``, a Dataset that owns its "
            "own plane and whose ``base`` is None.")
        .def(
            "reorder", [](nb::object self, nb::handle rows)
            { return nb::cast<Dataset const &>(self).reorder(self, rows); },
            nb::arg("rows") = nb::none(),
            nb::sig("def reorder(self, "
                    "rows: slice | collections.abc.Sequence[int] | "
                    "NDArray[numpy.integer] | None = None) -> Dataset"),
            "The same rows in a different order, laid out that way.\n"
            "\n"
            "Unlike ``subset(rows=)``, which describes an order and leaves the "
            "bins where they are, this rewrites the plane so the order is the "
            "storage. That is worth doing when the same selections will be fit "
            "repeatedly: a scattered fold costs a gather on every histogram "
            "fill of every tree, while a fold laid out contiguously is a range "
            "the fill reads as a subspan and the device reads fully "
            "coalesced.\n"
            "\n"
            "The usual arrangement is to sort rows into group order once, "
            "after which each fold is a slice::\n"
            "\n"
            "    order = np.argsort(groups, kind=\"stable\")\n"
            "    ds = bonsai.Dataset(X, y).reorder(rows=order)\n"
            "    fold = ds.subset(rows=slice(0, n_first_group))\n"
            "\n"
            "The result is an ordinary Dataset in the new order: row i is the "
            "row ``rows[i]`` named, and labels, predictions and contributions "
            "all follow that order, the way ``X[order]`` would. Nothing is "
            "un-permuted behind the caller's back, because the contiguity is "
            "the thing being bought and hiding it would put it out of "
            "reach.\n"
            "\n"
            "Parameters\n"
            "----------\n"
            "rows : integer array or slice\n"
            "    A permutation of this Dataset's rows: every row exactly once. "
            "To keep only some of them, use ``subset(rows=...)``.\n"
            "\n"
            "Returns\n"
            "-------\n"
            "Dataset\n"
            "    A Dataset that owns its own plane; its ``base`` is None.")
        .def(
            "with_labels", [](Dataset const &self, nb::handle y, nb::handle weight)
            { return self.with_labels(y, weight); }, nb::arg("y"),
            nb::arg("weight").none() = nb::ellipsis(),
            nb::sig("def with_labels(self, y: object, "
                    "weight: object | None = ...) -> Dataset"),
            "The same binned features under other labels, and other weights "
            "when given.\n"
            "\n"
            "Nothing is binned or copied: the result shares this Dataset's "
            "plane, cut points and feature names and keeps them alive, on the "
            "host or the device, so several targets or weightings over one "
            "matrix hold one plane. A fit on it is the fit ``Dataset(X, y, "
            "weight=w, reference=self)`` gives, and it composes with ``subset`` "
            "and ``reorder`` in either order (a row view fits as ``subset`` "
            "states)::\n"
            "\n"
            "    other = base.with_labels(y_b)                # weights kept\n"
            "    plain = base.with_labels(y_b, weight=None)   # unweighted\n"
            "    fold = base.with_labels(y_c, weight=w_c).subset(rows=rows)\n"
            "\n"
            "Parameters\n"
            "----------\n"
            "y : float32 array, shape (n_rows,) or (n_rows, n_targets)\n"
            "    Labels in this Dataset's row order, a view's own order on a "
            "view, under the constructor's rules. The target count may change.\n"
            "weight : float32 array, shape (n_rows,), or None, optional\n"
            "    Left out, this Dataset's weights are kept. An array replaces "
            "them under the constructor's rules; ``None`` clears them.\n"
            "\n"
            "Returns\n"
            "-------\n"
            "Dataset\n"
            "    Over the same rows, with the same ``base``.\n"
            "\n"
            "Raises\n"
            "------\n"
            "ValueError\n"
            "    As the constructor raises, or when a view selects a row twice "
            "and is given two values for it.")
        .def("__repr__", &dataset_repr);

    m.def("train", &train_dataset, nb::arg("params").none(), nb::arg("dataset"),
          nb::arg("eval_set") = nb::none(), nb::arg("init_model") = nb::none(),
          nb::sig(std::format("def train({}, dataset: Dataset, {}) -> Model",
                              k_params_sig, k_eval_and_init_sig)
                      .c_str()),
          "Train on a prebuilt Dataset, reusing its binning across calls.\n"
          "\n"
          "Parameters\n"
          "----------\n"
          "params : Params, Mapping, or None\n"
          "    Overrides over the library defaults: a ``bonsai.Params``, a "
          "``{'tree.max_depth': 8}`` dotted-key mapping, or ``None`` for no "
          "overrides. A TOML base composes here too, "
          "``Params.from_toml(path) | overrides``. ``bin_mapper.*`` overrides "
          "are rejected: binning is fixed by the Dataset.\n"
          "\n"
          "    ``tree.monotone_constraints`` also takes a mapping keyed by "
          "feature name, ``{'age': 1, 'debt': -1}``, resolved against the "
          "Dataset's ``feature_names``. Features the mapping leaves out are "
          "free (0); a name the data does not carry raises.\n"
          "dataset : Dataset\n"
          "    The pre-binned training data.\n"
          "eval_set : tuple of (Xv, yv), Dataset, or None\n"
          "    Enables per-iteration eval and early stopping; ``yv`` is 1-D (a "
          "K-target fit flattens its (n_rows, K) labels row-major). Arrays are "
          "binned by the fit itself once its rounds have paid for the pass; a "
          "Dataset built with ``reference=`` this one is binned once.\n"
          "init_model : str, optional\n"
          "    Continue training from this saved model (warm start). The fit "
          "owns its rounds, early stopping, logging, data, metrics, and "
          "parallel keys; any other key must equal the loaded model's.\n"
          "\n"
          "Returns\n"
          "-------\n"
          "Model\n"
          "    The trained booster.");
    m.def("train", &train, nb::arg("params").none(), nb::arg("X"), nb::arg("y"),
          nb::arg("eval_set") = nb::none(), nb::arg("init_model") = nb::none(),
          nb::arg("sample_weight") = nb::none(), nb::arg("feature_names") = nb::none(),
          nb::sig(std::format("def train({}, X: object, y: object, {}, "
                              "sample_weight: object | None = None, feature_names: "
                              "collections.abc.Sequence[str] | None = None) -> Model",
                              k_params_sig, k_eval_and_init_sig)
                      .c_str()),
          "Train a booster on row-major float32 features.\n"
          "\n"
          "Parameters\n"
          "----------\n"
          "params : Params, Mapping, or None\n"
          "    Overrides over the library defaults: a ``bonsai.Params``, a "
          "``{'tree.max_depth': 8}`` dotted-key mapping, or ``None`` for no "
          "overrides. A TOML base composes here too, "
          "``Params.from_toml(path) | overrides``.\n"
          "\n"
          "    ``tree.monotone_constraints`` also takes a mapping keyed by "
          "feature name, ``{'age': 1, 'debt': -1}``, resolved against this "
          "data's feature names. Features the mapping leaves out are free "
          "(0); a name the data does not carry raises.\n"
          "X : float32 array, shape (n_rows, n_features)\n"
          "    Row-major features, at least one row and one column. May be a CUDA "
          "array supporting DLPack (cupy, torch, jax): X is then binned on the GPU in "
          "place, with no host round trip. The columns are named by ``feature_names``, "
          "or ``f0``..``fN`` when it is unset.\n"
          "y : float32 array, shape (n_rows,) or (n_rows, n_targets)\n"
          "    Labels, or one row of regression targets per row, all finite; a "
          "device-resident y is downloaded once.\n"
          "eval_set : tuple of (Xv, yv), Dataset, or None\n"
          "    Host arrays, or a Dataset binned with this fit's cut points. "
          "``yv`` is 1-D (a K-target fit flattens its (n_rows, K) labels "
          "row-major). A ``cuda_`` grower scores it on the device when the "
          "objective has a device form; otherwise the host scores it.\n"
          "init_model : str, optional\n"
          "    Continue training from this saved model (warm start). The fit "
          "owns its rounds, early stopping, logging, data, metrics, and "
          "parallel keys; any other key must equal the loaded model's.\n"
          "sample_weight : float32 array, shape (n_rows,), optional\n"
          "    Per-row weights, finite and non-negative, at least one positive. "
          "Each scales its row's gradient and hessian and counts the row in the base "
          "score and renewed leaves. A device-resident vector is downloaded once.\n"
          "feature_names : sequence of str, optional\n"
          "    One name per column, carried into the model: ``dump`` prints "
          "them and ``tree.monotone_constraints`` may be keyed by them. Unset, "
          "the columns get ``f0``..``fN``. Names must number the columns "
          "exactly and be unique. Giving them with ``init_model`` raises, "
          "because a warm start keeps the loaded model's names.\n"
          "\n"
          "Returns\n"
          "-------\n"
          "Model\n"
          "    The trained booster.");
    m.def("load", &load, nb::arg("path"),
          "Load a model saved by ``Model.save``.\n"
          "\n"
          "Parameters\n"
          "----------\n"
          "path : str\n"
          "    A ``.msgpack`` model file.\n"
          "\n"
          "Returns\n"
          "-------\n"
          "Model\n"
          "    The restored booster, with its bin mappers and config.");

    m.def(
        "default_config_toml", [] { return bonsai::config::dump_toml({}); },
        "The library's default config, rendered as TOML.");
    m.def("cuda_available", &bonsai::cuda_available,
          "True when the binary carries the CUDA backend and a usable device "
          "is present (cuda_* growers can train).");
    m.def(
        "_cuda_memory",
        [](uint32_t device_id)
        {
            bonsai::DeviceMemory const held = bonsai::cuda_memory(device_id);
            return std::pair{held.allocated, held.reserved};
        },
        nb::arg("device_id") = 0,
        "(allocated, reserved) bytes of this process's pool on a device.");
    m.def(
        "_cuda_empty_cache", [](uint32_t device_id)
        { bonsai::cuda_empty_cache(device_id); }, nb::arg("device_id") = 0,
        "Return every pooled block no live buffer uses to the driver (tests).");
    m.def(
        "_n_threads", [] { return bonsai::parallel::n_threads(); },
        "Worker count in effect for the process, as the last train or "
        "Dataset call left it (diagnostics).");
    m.def(
        "_params_from_toml",
        [](std::string const &text)
        {
            nb::dict out;
            for (auto const &[key, value] : bonsai::config::typed_overrides(text))
            {
                out[nb::str(key.c_str())] =
                    std::visit([](auto const &v) { return nb::cast(v); }, value);
            }
            return out;
        },
        nb::arg("text"),
        "The dotted keys a TOML config text explicitly sets, with typed "
        "values: only the stated keys, never the resolved whole. Feeds "
        "Params.from_toml/from_model; not public API.");
    m.def("_params_schema", &params_schema,
          "The config section registry as data: [{'section', 'fields': "
          "[{'name', 'type', 'default'}]}] in registry order. Feeds the "
          "build-time bonsai/_params.py generator; not public API.");
} // namespace nb
