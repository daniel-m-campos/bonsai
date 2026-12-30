#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "bonsai/bin_mapper.hpp"
#include "bonsai/bin_mappers.hpp"
#include "bonsai/booster.hpp"
#include "bonsai/config/bin_mapper_config.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/config/data_config.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/io/model.hpp"
#include "bonsai/registry/make_booster.hpp"
#include "bonsai/types.hpp"
#include "test_grower_helpers.hpp"

using namespace bonsai; // NOLINT
using test::build;

namespace
{

std::vector<float> linspace(float lo, float hi, size_t n)
{
    std::vector<float> v;
    v.reserve(n);
    float const step = (hi - lo) / static_cast<float>(n - 1);
    for (size_t i = 0; i < n; ++i)
    {
        v.push_back(lo + (step * static_cast<float>(i)));
    }
    return v;
}

// A dataset's binned columns, copied out; exactly one width is populated,
// as Dataset::from_bins expects them back.
struct Bins
{
    std::vector<std::vector<uint8_t>>  u8;
    std::vector<std::vector<uint16_t>> u16;
};

Bins bins_of(Dataset const &ds)
{
    Bins out;
    out.u8.resize(ds.bins_are_u8() ? ds.n_features() : 0);
    out.u16.resize(ds.bins_are_u8() ? 0 : ds.n_features());
    for (size_t f = 0; f < ds.n_features(); ++f)
    {
        ds.visit_bins(f,
                      [&](auto col)
                      {
                          using T =
                              std::remove_const_t<typename decltype(col)::element_type>;
                          if constexpr (std::is_same_v<T, uint8_t>)
                          {
                              out.u8[f].assign(col.begin(), col.end());
                          }
                          else
                          {
                              out.u16[f].assign(col.begin(), col.end());
                          }
                      });
    }
    return out;
}

detail::ColumnBatch two_feature_batch(size_t n)
{
    std::vector<float> labels;
    labels.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
        labels.push_back(static_cast<float>(i % 3));
    }
    return detail::ColumnBatch{
        .features      = {linspace(0.0F, 1.0F, n), linspace(-3.0F, 3.0F, n)},
        .labels        = std::move(labels),
        .weights       = {},
        .feature_names = {"a", "b"},
    };
}

Config from_bins_cfg()
{
    Config cfg{};
    cfg.tree_config.min_data_in_leaf = 0;
    cfg.tree_config.min_child_hess   = 0.0F;
    cfg.tree_config.max_depth        = 3;
    cfg.booster_config.learning_rate = 0.3F;
    return cfg;
}

// The model five rounds fit on `ds`, in the on-disk format, so "same model"
// is literal.
std::vector<uint8_t> model_bytes(Dataset const &ds, BinMappers const &mappers)
{
    Config const cfg     = from_bins_cfg();
    auto const   booster = make_booster(cfg);
    for (int i = 0; i < 5; ++i)
    {
        booster->update_one_iter(ds);
    }
    return io::save_booster_bytes(*booster, mappers, cfg);
}

// Four rows of one feature under alternating labels.
detail::ColumnBatch alternating_batch(std::vector<float> weights = {})
{
    return detail::ColumnBatch{
        .features      = {linspace(0.0F, 1.0F, 4)},
        .labels        = {0.0F, 1.0F, 0.0F, 1.0F},
        .weights       = std::move(weights),
        .feature_names = {"a"},
    };
}

std::vector<row_id_t> every_nth_row(row_id_t n_rows, row_id_t step)
{
    std::vector<row_id_t> ids;
    for (row_id_t r = 0; r < n_rows; r += step)
    {
        ids.push_back(r);
    }
    return ids;
}

// Every bin of `ds`, read both ways a caller can, against the same cell of
// `parent`.
void require_same_bins(Dataset const &ds, Dataset const &parent)
{
    for (size_t f = 0; f < ds.n_features(); ++f)
    {
        REQUIRE(ds.visit_bins(f, [](auto col) { return col.size(); }) ==
                ds.plane_n_rows());
        for (size_t r = 0; r < ds.plane_n_rows(); ++r)
        {
            REQUIRE(ds.bin_at(f, r) == parent.bin_at(f, r));
            REQUIRE(ds.visit_bins(f, [r](auto col) { return bin_id_t{col[r]}; }) ==
                    parent.bin_at(f, r));
        }
    }
}

} // namespace

TEST_CASE(
    "Dataset: bin produces column-major bin_id storage matching mapper transforms",
    "[dataset][basic]")
{
    auto const [mappers, ds, batch] = build(detail::ColumnBatch{
        .features      = {{0.1F, 0.4F, 0.7F, 0.9F}, {-2.0F, -1.0F, 0.0F, 1.0F}},
        .labels        = {0.0F, 1.0F, 0.0F, 1.0F},
        .weights       = {},
        .feature_names = {"a", "b"},
    });

    REQUIRE(ds.n_features() == 2);
    REQUIRE(ds.plane_n_rows() == 4);
    for (size_t f = 0; f < ds.n_features(); ++f)
    {
        REQUIRE(ds.visit_bins(f, [](auto bins) { return bins.size(); }) ==
                ds.plane_n_rows());
        for (size_t r = 0; r < ds.plane_n_rows(); ++r)
        {
            CHECK(ds.bin_at(f, r) == ds.mappers()[f].transform(batch.features[f][r]));
        }
    }
}

TEST_CASE("Dataset: n_rows / n_features / n_bins accessors", "[dataset][accessors]")
{
    Dataset const ds = build(two_feature_batch(8)).ds;

    CHECK(ds.plane_n_rows() == 8);
    CHECK(ds.n_features() == 2);
    for (size_t f = 0; f < ds.n_features(); ++f)
    {
        CHECK(ds.n_bins(f) == ds.mappers()[f].n_bins());
    }
}

TEST_CASE("Dataset: labels pass through, weights empty when uniform",
          "[dataset][labels]")
{
    Dataset const ds = build(alternating_batch()).ds;

    auto lab = ds.labels();
    REQUIRE(lab.size() == 4);
    CHECK(lab[0] == 0.0F);
    CHECK(lab[1] == 1.0F);
    CHECK(ds.weights().empty());
}

TEST_CASE("Dataset: weights pass through when provided", "[dataset][weights]")
{
    Dataset const ds = build(alternating_batch({0.5F, 1.0F, 2.0F, 1.5F})).ds;

    auto w = ds.weights();
    REQUIRE(w.size() == 4);
    CHECK(w[0] == 0.5F);
    CHECK(w[3] == 1.5F);
}

TEST_CASE("Dataset: NaN row routes to missing bin (last bin)", "[dataset][missing]")
{
    auto const    nan = std::numeric_limits<float>::quiet_NaN();
    Dataset const ds  = build(detail::ColumnBatch{
                                  .features      = {{0.1F, 0.5F, nan, 0.9F}},
                                  .labels        = {0.0F, 0.0F, 0.0F, 0.0F},
                                  .weights       = {},
                                  .feature_names = {"a"},
                             })
                           .ds;

    REQUIRE(ds.visit_bins(0, [](auto bins) { return bins.size(); }) == 4);
    CHECK(ds.bin_at(0, 2) == ds.n_bins(0) - 1);
}

TEST_CASE("row-major fit and bin match the ColumnBatch overloads exactly", "[dataset]")
{
    size_t const n = 999;
    size_t const f = 7;
    // Deterministic values with ties and a NaN sprinkled in.
    std::vector<float> row_major(n * f);
    for (size_t i = 0; i < row_major.size(); ++i)
    {
        row_major[i] = static_cast<float>((i * 2654435761U) % 10007) / 997.0F;
    }
    row_major[123] = std::numeric_limits<float>::quiet_NaN();

    detail::ColumnBatch batch;
    batch.features.assign(f, std::vector<float>(n));
    std::vector<float> labels(n);
    for (size_t r = 0; r < n; ++r)
    {
        labels[r] = static_cast<float>(r % 13);
        for (size_t c = 0; c < f; ++c)
        {
            batch.features[c][r] = row_major[(r * f) + c];
        }
    }
    batch.labels = labels;
    for (size_t c = 0; c < f; ++c)
    {
        batch.feature_names.push_back("f" + std::to_string(c));
    }

    BinMapperConfig cfg;
    auto const      view = features_view{row_major.data(), n, f};
    auto const      a    = BinMappers::fit(batch, cfg);
    auto const      b    = BinMappers::fit(
        view, {batch.feature_names.begin(), batch.feature_names.end()}, cfg);
    REQUIRE(a.size() == b.size());
    for (size_t c = 0; c < f; ++c)
    {
        auto const ca = a[c].cuts();
        auto const cb = b[c].cuts();
        REQUIRE(std::vector<float>(ca.begin(), ca.end()) ==
                std::vector<float>(cb.begin(), cb.end()));
    }

    DataConfig dc;
    auto const da = Dataset::bin(batch, a, dc);
    auto const db = Dataset::bin(view, labels, a, dc);
    REQUIRE(da.plane_n_rows() == db.plane_n_rows());
    for (size_t c = 0; c < f; ++c)
    {
        REQUIRE(da.bins_are_u8() == db.bins_are_u8());
        for (size_t r = 0; r < da.plane_n_rows(); ++r)
        {
            REQUIRE(da.bin_at(c, r) == db.bin_at(c, r));
        }
    }
}

TEST_CASE("Dataset: from_bins mints its own lazy caches", "[dataset][from_bins]")
{
    auto const [mappers, parent, batch] = build(two_feature_batch(16));
    REQUIRE(parent.bins_are_u8());

    // Mint the parent's mirror first: a shared row_major_ would already hold
    // the parent's bins by the time the child asks for its own.
    auto const parent_mirror = parent.mirror().bins();
    REQUIRE(parent_mirror.size() == parent.plane_n_rows() * parent.n_features());

    Bins shifted = bins_of(parent);
    for (size_t f = 0; f < parent.n_features(); ++f)
    {
        for (auto &bin : shifted.u8[f])
        {
            bin = static_cast<uint8_t>((bin + 1) % parent.n_bins(f));
        }
    }
    Dataset const child =
        Dataset::from_bins(BinColumns{shifted.u8}, mappers, batch.labels);
    auto const child_mirror = child.mirror().bins();
    REQUIRE(child_mirror.size() == parent_mirror.size());

    Bins const    same = bins_of(parent);
    Dataset const twin = Dataset::from_bins(BinColumns{same.u8}, mappers, batch.labels);
    auto const    twin_mirror = twin.mirror().bins();
    REQUIRE(twin_mirror.size() == parent_mirror.size());

    for (size_t f = 0; f < parent.n_features(); ++f)
    {
        for (size_t r = 0; r < parent.plane_n_rows(); ++r)
        {
            auto const want =
                static_cast<bin_id_t>((parent.bin_at(f, r) + 1) % parent.n_bins(f));
            CHECK(child.bin_at(f, r) == want);
            CHECK(child_mirror[child.mirror().index(r, f)] == want);
            // The parent keeps its own, and a second child gets its own.
            CHECK(parent_mirror[parent.mirror().index(r, f)] == parent.bin_at(f, r));
            CHECK(twin.bin_at(f, r) == parent.bin_at(f, r));
            CHECK(twin_mirror[twin.mirror().index(r, f)] == parent.bin_at(f, r));
        }
    }
}

TEST_CASE("Dataset: from_bins returns the u8 bins it was handed",
          "[dataset][from_bins]")
{
    auto const [mappers, parent, batch] =
        build(two_feature_batch(64), BinMapperConfig{.max_bin = 8});
    REQUIRE(parent.bins_are_u8());

    Bins const    bins = bins_of(parent);
    Dataset const ds   = Dataset::from_bins(BinColumns{bins.u8}, mappers, batch.labels);

    CHECK(ds.bins_are_u8());
    CHECK(ds.plane_n_rows() == parent.plane_n_rows());
    CHECK(ds.n_features() == parent.n_features());
    CHECK(ds.view_n_rows() == parent.plane_n_rows());
    require_same_bins(ds, parent);
}

TEST_CASE("Dataset: from_bins returns the u16 bins it was handed",
          "[dataset][from_bins]")
{
    auto const [mappers, parent, batch] =
        build(two_feature_batch(600), BinMapperConfig{.max_bin = 2048});
    REQUIRE_FALSE(parent.bins_are_u8());

    Bins const    bins = bins_of(parent);
    Dataset const ds = Dataset::from_bins(BinColumns{bins.u16}, mappers, batch.labels);

    CHECK_FALSE(ds.bins_are_u8());
    CHECK(ds.plane_n_rows() == parent.plane_n_rows());
    CHECK(ds.n_features() == parent.n_features());
    // u16 bins have no row-major mirror, on either dataset.
    CHECK(ds.mirror().bins().empty());
    require_same_bins(ds, parent);
}

TEST_CASE("Dataset: from_bins reads its cuts off the mappers it was given",
          "[dataset][from_bins]")
{
    auto const [mappers, parent, batch] = build(two_feature_batch(32));

    Bins const       bins = bins_of(parent);
    BinMappers const kept =
        BinMappers::from_mappers(std::vector<BinMapper>{mappers[1]}, {"b"});
    Dataset const ds = Dataset::from_bins(
        BinColumns{std::vector<std::vector<uint8_t>>{bins.u8[1]}}, kept, batch.labels);

    CHECK(ds.n_features() == 1);
    CHECK(ds.n_bins(0) == parent.n_bins(1));
    auto const names = ds.mappers().feature_names();
    REQUIRE(names.size() == 1);
    CHECK(names[0] == "b");
    CHECK(std::vector<float>(ds.cuts(0).begin(), ds.cuts(0).end()) ==
          std::vector<float>(parent.cuts(1).begin(), parent.cuts(1).end()));
    CHECK(ds.mappers().same_cuts(kept));
    CHECK_FALSE(ds.mappers().same_cuts(mappers));
}

TEST_CASE("Dataset: from_bins carries labels and weights", "[dataset][from_bins]")
{
    auto const [mappers, parent, batch] =
        build(alternating_batch({0.5F, 1.0F, 2.0F, 1.5F}));
    Bins const    bins = bins_of(parent);
    Dataset const ds =
        Dataset::from_bins(BinColumns{bins.u8}, mappers, batch.labels, batch.weights);

    REQUIRE(ds.labels().size() == 4);
    CHECK(ds.labels()[1] == 1.0F);
    REQUIRE(ds.weights().size() == 4);
    CHECK(ds.weights()[0] == 0.5F);
    CHECK(ds.weights()[3] == 1.5F);
    CHECK(ds.plane_n_rows() == 4);
    CHECK(ds.n_features() == 1);

    // No weights is the uniform case, as every other factory reports it.
    Dataset const unweighted =
        Dataset::from_bins(BinColumns{bins.u8}, mappers, batch.labels);
    CHECK(unweighted.weights().empty());
}

TEST_CASE("Dataset: from_bins refuses columns that do not describe its rows",
          "[dataset][from_bins]")
{
    auto const [mappers, parent, batch] = build(two_feature_batch(16));
    Bins const bins                     = bins_of(parent);

    SECTION("a column shorter than the label vector")
    {
        auto short_bins = bins.u8;
        short_bins[1].pop_back();
        CHECK_THROWS_AS(
            Dataset::from_bins(BinColumns{short_bins}, mappers, batch.labels),
            std::invalid_argument);
        CHECK_THROWS_WITH(
            Dataset::from_bins(BinColumns{short_bins}, mappers, batch.labels),
            Catch::Matchers::ContainsSubstring("column 1") &&
                Catch::Matchers::ContainsSubstring("15") &&
                Catch::Matchers::ContainsSubstring("16 rows"));
    }

    SECTION("fewer mappers than columns")
    {
        BinMappers const one =
            BinMappers::from_mappers(std::vector<BinMapper>{mappers[0]}, {"a"});
        CHECK_THROWS_AS(Dataset::from_bins(BinColumns{bins.u8}, one, batch.labels),
                        std::invalid_argument);
        CHECK_THROWS_WITH(Dataset::from_bins(BinColumns{bins.u8}, one, batch.labels),
                          Catch::Matchers::ContainsSubstring("1 bin mapper") &&
                              Catch::Matchers::ContainsSubstring("2 binned columns"));
    }

    SECTION("no columns at all")
    {
        // The old "u16 bins under a u8 declaration" case is gone with the
        // flag: the variant holds one alternative, so a width disagreeing
        // with its own storage cannot be expressed, only emptiness can.
        CHECK_THROWS_AS(Dataset::from_bins(BinColumns{}, mappers, batch.labels),
                        std::invalid_argument);
        CHECK_THROWS_WITH(Dataset::from_bins(BinColumns{}, mappers, batch.labels),
                          Catch::Matchers::ContainsSubstring("no binned columns"));
    }
}

TEST_CASE("Dataset: a from_bins dataset trains to the same model bytes",
          "[dataset][from_bins]")
{
    auto const [mappers, raw, batch] = build(two_feature_batch(256));
    Bins const    bins               = bins_of(raw);
    Dataset const rebound =
        Dataset::from_bins(BinColumns{bins.u8}, mappers, batch.labels);

    CHECK(model_bytes(raw, mappers) == model_bytes(rebound, mappers));
}

namespace
{

// Four features whose BINS differ row for row, which two monotone ramps
// would not: any strictly increasing column bins to the same ids as any
// other, so a gathered column that came from the wrong place would compare
// equal to the right one and every value check would pass vacuously.
detail::ColumnBatch four_feature_batch(size_t n)
{
    std::vector<float> labels;
    std::vector<float> down;
    std::vector<float> saw;
    std::vector<float> fold;
    labels.reserve(n);
    down.reserve(n);
    saw.reserve(n);
    fold.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
        auto const x = static_cast<float>(i);
        labels.push_back(static_cast<float>(i % 5));
        down.push_back(-x);                       // reversed order
        saw.push_back(static_cast<float>(i % 7)); // repeats, 7 levels
        fold.push_back(std::abs(x - (static_cast<float>(n) / 2.0F))); // v-shaped
    }
    return detail::ColumnBatch{
        .features      = {linspace(0.0F, 1.0F, n), std::move(down), std::move(saw),
                          std::move(fold)},
        .labels        = std::move(labels),
        .weights       = {},
        .feature_names = {"a", "b", "c", "d"},
    };
}

} // namespace

TEST_CASE("Dataset: select_features gathers the kept columns, renumbered",
          "[dataset][select_features]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(64));

    std::vector<feature_id_t> const keep{2, 0};
    Dataset const                   sub = full.select_features(keep);

    REQUIRE(sub.n_features() == 2);
    CHECK(sub.plane_n_rows() == full.plane_n_rows());
    CHECK(sub.view_n_rows() == full.plane_n_rows());
    // Names travel with the columns and land in the order asked for.
    REQUIRE(sub.mappers().feature_names().size() == 2);
    CHECK(sub.mappers().feature_names()[0] == "c");
    CHECK(sub.mappers().feature_names()[1] == "a");
    // Feature k of the subset holds the bins of feature keep[k] of the parent.
    for (size_t k = 0; k < keep.size(); ++k)
    {
        for (size_t r = 0; r < full.plane_n_rows(); ++r)
        {
            CHECK(sub.bin_at(k, r) == full.bin_at(keep[k], r));
        }
        CHECK(sub.n_bins(k) == full.n_bins(keep[k]));
    }
    // The two kept columns disagree somewhere, so the checks above are a
    // claim about which column landed where and not about all columns
    // happening to bin alike.
    bool differs = false;
    for (size_t r = 0; r < sub.plane_n_rows(); ++r)
    {
        differs |= sub.bin_at(0, r) != sub.bin_at(1, r);
    }
    CHECK(differs);
}

TEST_CASE("Dataset: a gathered column equals one binned from its own matrix",
          "[dataset][select_features]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(128));

    // The same two columns taken the long way: a matrix of just those
    // features, binned under the cuts the parent already fit. Identical bins
    // are the claim that gathering does not disturb the binning.
    detail::ColumnBatch const two{
        .features      = {batch.features[3], batch.features[1]},
        .labels        = batch.labels,
        .weights       = {},
        .feature_names = {"d", "b"},
    };
    BinMappers const two_mappers = BinMappers::from_mappers(
        std::vector<BinMapper>{mappers[3], mappers[1]}, {"d", "b"});
    Dataset const direct = Dataset::bin(two, two_mappers, {});

    std::vector<feature_id_t> const keep{3, 1};
    Dataset const                   sub = full.select_features(keep);

    CHECK(model_bytes(sub, two_mappers) == model_bytes(direct, two_mappers));
}

TEST_CASE("Dataset: keeping every feature in order is the same dataset",
          "[dataset][select_features]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(96));
    Dataset const same = full.select_features(std::vector<feature_id_t>{0, 1, 2, 3});

    CHECK(model_bytes(full, mappers) == model_bytes(same, mappers));
}

TEST_CASE("Dataset: a column selection serves its own bins, not the parent's",
          "[dataset][select_features][aliasing]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(64));
    Dataset const sub = full.select_features(std::vector<feature_id_t>{2});

    // cols_ and row_major_ are shared_ptr members shared across Dataset
    // copies by design. A selection built by copying the parent would serve
    // the parent's four columns here, and feature 0 would read "a" not "c".
    REQUIRE(sub.n_features() == 1);
    bool differs = false;
    for (size_t r = 0; r < full.plane_n_rows(); ++r)
    {
        CHECK(sub.bin_at(0, r) == full.bin_at(2, r));
        differs |= full.bin_at(0, r) != full.bin_at(2, r);
    }
    CHECK(differs); // the two columns really do disagree somewhere

    // The row-major mirror is minted per dataset and must be the subset's
    // own: one feature wide, not the parent's four.
    auto const mirror = sub.mirror().bins();
    REQUIRE(!mirror.empty());
    for (size_t r = 0; r < sub.plane_n_rows(); ++r)
    {
        CHECK(mirror[sub.mirror().index(r, 0)] == full.bin_at(2, r));
    }
}

TEST_CASE("Dataset: a column rewrite spends the row view instead of carrying it",
          "[dataset][select_features][views]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(64));

    std::vector<row_id_t> const     rows{10, 21, 22, 23, 40, 55};
    std::vector<feature_id_t> const keep{1, 3};
    Dataset const view = full.with_rows(RowView::encode(rows, full.plane_n_rows()));

    // The rewrite mints a plane whatever the rows are, so it gathers only the
    // ones the view names: the result holds them numbered from zero and views
    // nothing.
    Dataset const rows_first = view.select_features(keep);
    REQUIRE(rows_first.plane_n_rows() == rows.size());
    CHECK(rows_first.view_n_rows() == rows.size());
    CHECK(rows_first.row_view().is_identity());
    for (size_t k = 0; k < keep.size(); ++k)
    {
        for (size_t i = 0; i < rows.size(); ++i)
        {
            CHECK(rows_first.bin_at(k, i) == full.bin_at(keep[k], rows[i]));
        }
    }
    // Labels follow the same rows, or the objective would score the wrong
    // ones with no error anywhere.
    for (size_t i = 0; i < rows.size(); ++i)
    {
        CHECK(rows_first.labels()[i] == full.labels()[rows[i]]);
    }

    // The other order views the rewrite instead of materializing, and the two
    // must train the same model: same rows, same columns, same bins.
    Dataset const cols_first = full.select_features(keep).with_rows(
        RowView::encode(rows, full.plane_n_rows()));
    CHECK(cols_first.view_n_rows() == rows.size());
    CHECK(cols_first.plane_n_rows() ==
          full.plane_n_rows()); // a view keeps the plane whole

    BinMappers const kept = BinMappers::from_mappers(
        std::vector<BinMapper>{mappers[1], mappers[3]}, {"b", "d"});
    CHECK(model_bytes(rows_first, kept) == model_bytes(cols_first, kept));
}

TEST_CASE("Dataset: select_features refuses a selection it cannot serve",
          "[dataset][select_features][error]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(32));

    SECTION("no features at all")
    {
        CHECK_THROWS_AS(full.select_features(std::vector<feature_id_t>{}),
                        std::invalid_argument);
        CHECK_THROWS_WITH(full.select_features(std::vector<feature_id_t>{}),
                          Catch::Matchers::ContainsSubstring("no features"));
    }

    SECTION("a feature past the last one")
    {
        CHECK_THROWS_AS(full.select_features(std::vector<feature_id_t>{0, 4}),
                        std::invalid_argument);
        CHECK_THROWS_WITH(full.select_features(std::vector<feature_id_t>{0, 4}),
                          Catch::Matchers::ContainsSubstring("feature 4") &&
                              Catch::Matchers::ContainsSubstring("4 features"));
    }
}

TEST_CASE("Dataset: materialize gathers a view's rows into a plane of its own",
          "[dataset][materialize]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(64));

    // Descending, so the result cannot coincide with the parent's layout.
    std::vector<row_id_t> rows;
    for (size_t i = 0; i < 20; ++i)
    {
        rows.push_back(static_cast<row_id_t>(60 - (i * 3)));
    }
    Dataset const done =
        full.with_rows(RowView::encode(rows, full.plane_n_rows())).materialize();

    REQUIRE(done.plane_n_rows() == rows.size());
    CHECK(done.n_features() == full.n_features());
    // The rows a scattered view had to gather are now a range, which is what
    // materializing is for.
    CHECK(done.row_view().is_identity());
    for (size_t f = 0; f < full.n_features(); ++f)
    {
        for (size_t i = 0; i < rows.size(); ++i)
        {
            CHECK(done.bin_at(f, i) == full.bin_at(f, rows[i]));
        }
    }
    for (size_t i = 0; i < rows.size(); ++i)
    {
        CHECK(done.labels()[i] == full.labels()[rows[i]]);
    }
    CHECK(std::ranges::equal(done.mappers().feature_names(),
                             full.mappers().feature_names()));
}

TEST_CASE("Dataset: materializing a whole dataset in order changes nothing",
          "[dataset][materialize]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(96));
    Dataset const copy                = full.materialize();

    // The identity view gathers every row in order, so the bins are the same
    // bins and the fit takes the same path: byte identity holds here, which it
    // does not for a permutation (a bin sums its rows in list order and float
    // addition is not associative).
    CHECK(model_bytes(full, mappers) == model_bytes(copy, mappers));
}

TEST_CASE("Dataset: a materialized view serves its own bins",
          "[dataset][materialize][aliasing]")
{
    auto const [mappers, full, batch] = build(four_feature_batch(64));

    std::vector<row_id_t> const rows{5, 6, 7, 8};
    Dataset const               done =
        full.with_rows(RowView::encode(rows, full.plane_n_rows())).materialize();

    // cols_ and row_major_ are shared across Dataset copies by design; a
    // materialization that copied the parent would serve 64 rows here.
    REQUIRE(done.plane_n_rows() == 4);
    auto const mirror = done.mirror().bins();
    REQUIRE(mirror.size() == done.plane_n_rows() * done.n_features());
    for (size_t f = 0; f < done.n_features(); ++f)
    {
        for (size_t i = 0; i < rows.size(); ++i)
        {
            CHECK(mirror[done.mirror().index(i, f)] == full.bin_at(f, rows[i]));
        }
    }
}

// INVARIANT: view-narrows-rows-not-plane
// A row view narrows which rows a fit visits and leaves the plane alone:
// view_n_rows() is the selection, plane_n_rows() stays the storage. Every row
// id remains a global id into the plane, which is why grad, hess, labels and
// the row-major mirror stay full length whatever the view selects.
TEST_CASE("Dataset: a view narrows its rows and leaves the plane alone",
          "[dataset][view][invariant]")
{
    Dataset const ds = build(four_feature_batch(512)).ds;

    auto const    ids  = every_nth_row(512, 3);
    Dataset const view = ds.with_rows(RowView::encode(ids, ds.plane_n_rows()));

    CHECK(view.view_n_rows() == ids.size());
    CHECK(view.plane_n_rows() == ds.plane_n_rows());
    CHECK(view.labels().size() == ds.plane_n_rows());
}

TEST_CASE("a view copies nothing, not even its labels", "[dataset][view]")
{
    // Pointer identity, not equality: a deep copy would compare equal and
    // pass a value check while costing 64MB per view at 16M rows, which is
    // the cost a row view exists to avoid.
    detail::ColumnBatch weighted = four_feature_batch(512);
    weighted.weights.assign(512, 1.5F);
    Dataset const ds = build(std::move(weighted)).ds;

    auto const    ids  = every_nth_row(512, 3);
    Dataset const view = ds.with_rows(RowView::encode(ids, ds.plane_n_rows()));

    CHECK(view.labels().data() == ds.labels().data());
    CHECK(view.weights().data() == ds.weights().data());
    CHECK(&view.mappers() == &ds.mappers());
}

TEST_CASE("a rewrite owns its labels rather than sharing them", "[dataset][view]")
{
    // The other half of the contract: select_features gathers, so the result
    // must NOT alias the parent, or freeing the parent would strand it.
    Dataset const                   ds   = build(four_feature_batch(256)).ds;
    std::vector<feature_id_t> const keep = {2, 0};
    Dataset const                   sub  = ds.select_features(keep);

    CHECK(sub.labels().data() != ds.labels().data());
    CHECK(sub.labels().size() == ds.plane_n_rows());
}

// INVARIANT: other-labels-share-the-plane
// with_labels swaps the label block, and the weights when asked, over the
// same BinStore: no bin is copied or read again, the dataset it was made from
// keeps its labels, and the result mints a LabelsId and a FitId, so no cache
// serves it the labels it replaced. A fit on it is the fit a second bin of
// the same matrix under those labels gives, byte for byte.
TEST_CASE("Dataset: other labels share the bin store", "[dataset][labels][invariant]")
{
    size_t const        n        = 256;
    detail::ColumnBatch weighted = four_feature_batch(n);
    weighted.weights.assign(n, 1.5F);
    auto const [mappers, ds, batch] = build(std::move(weighted));
    std::vector<float> const before(ds.labels().begin(), ds.labels().end());

    std::vector<float> other(n);
    std::vector<float> ramp(n);
    for (size_t i = 0; i < n; ++i)
    {
        other[i] = static_cast<float>((i * 3) % 11);
        ramp[i]  = 0.5F + static_cast<float>(i % 4);
    }

    Dataset const relabeled = ds.with_labels(other);

    CHECK(&relabeled.store() == &ds.store());
    CHECK(std::ranges::equal(relabeled.labels(), other));
    CHECK(std::ranges::equal(relabeled.weights(), ds.weights()));
    CHECK(relabeled.labels_identity() != ds.labels_identity());
    CHECK(relabeled.fit_identity() != ds.fit_identity());
    CHECK(std::ranges::equal(ds.labels(), before));

    SECTION("a fit on it is the fit a second bin under those labels gives")
    {
        detail::ColumnBatch again = batch;
        again.labels              = other;
        auto const fitted         = model_bytes(relabeled, mappers);
        CHECK(fitted == model_bytes(Dataset::bin(again, mappers, {}), mappers));
        CHECK(fitted != model_bytes(ds, mappers));
    }

    SECTION("weights given replace the weights, and an empty block clears them")
    {
        Dataset const reweighted = ds.with_labels(other, floats_view{ramp});
        CHECK(std::ranges::equal(reweighted.weights(), ramp));
        CHECK(ds.with_labels(other, floats_view{}).weights().empty());

        detail::ColumnBatch again = batch;
        again.labels              = other;
        again.weights             = ramp;
        CHECK(model_bytes(reweighted, mappers) ==
              model_bytes(Dataset::bin(again, mappers, {}), mappers));
    }

    SECTION("a block of another width changes the target count")
    {
        std::vector<float> const block(n * 3, 1.0F);
        Dataset const            wide = ds.with_labels(block);
        CHECK(wide.n_targets() == 3);
        CHECK(wide.labels().size() == n * 3);
        CHECK(ds.n_targets() == 1);
    }

    SECTION("a block that is not whole rows is refused")
    {
        std::vector<float> const short_block(n - 1, 1.0F);
        REQUIRE_THROWS_WITH(ds.with_labels(short_block),
                            Catch::Matchers::ContainsSubstring("rows x targets"));
        REQUIRE_THROWS_WITH(ds.with_labels({}),
                            Catch::Matchers::ContainsSubstring("rows x targets"));
        REQUIRE_THROWS_WITH(ds.with_labels(other, floats_view{short_block}),
                            Catch::Matchers::ContainsSubstring("one weight per row"));
    }
}

TEST_CASE("Dataset: other labels on a view land on the view's rows",
          "[dataset][labels][view]")
{
    size_t const n                  = 256;
    auto const [mappers, ds, batch] = build(four_feature_batch(n));
    auto const    rows              = every_nth_row(n, 3);
    Dataset const view              = ds.with_rows(RowView::encode(rows, n));

    std::vector<float> whole(n);
    for (size_t i = 0; i < n; ++i)
    {
        whole[i] = static_cast<float>((i * 5) % 13);
    }
    std::vector<float> const given = view.row_view().gather(whole);

    Dataset const relabeled = view.with_labels(given);

    CHECK(&relabeled.store() == &ds.store());
    CHECK(relabeled.view_n_rows() == rows.size());
    CHECK(relabeled.labels().size() == n);
    CHECK(relabeled.row_view().gather(relabeled.labels()) == given);

    SECTION("relabeling then narrowing is narrowing then relabeling")
    {
        Dataset const narrowed =
            ds.with_labels(whole).with_rows(RowView::encode(rows, n));
        CHECK(model_bytes(narrowed, mappers) == model_bytes(relabeled, mappers));
        CHECK(std::ranges::equal(narrowed.materialize().labels(),
                                 relabeled.materialize().labels()));
    }

    SECTION("weights given to a view follow its order")
    {
        std::vector<float> ramp(rows.size());
        for (size_t i = 0; i < ramp.size(); ++i)
        {
            ramp[i] = 1.0F + static_cast<float>(i % 3);
        }
        Dataset const reweighted = view.with_labels(given, floats_view{ramp});
        CHECK(reweighted.weights().size() == n);
        CHECK(reweighted.row_view().gather(reweighted.weights()) == ramp);
    }

    SECTION("a row the view names twice takes one label")
    {
        std::vector<row_id_t> const twice{4, 9, 4};
        Dataset const               bootstrap = ds.with_rows(RowView::encode(twice, n));
        CHECK_NOTHROW(bootstrap.with_labels(std::vector<float>{1.0F, 2.0F, 1.0F}));
        REQUIRE_THROWS_WITH(bootstrap.with_labels(std::vector<float>{1.0F, 2.0F, 3.0F}),
                            Catch::Matchers::ContainsSubstring("more than once"));
    }
}

// The mirror's addressing rule, pinned before it moves anywhere. The
// single-block case is covered above by every mirror-vs-bin_at check; what
// was never covered is a SECOND block, which is the only case where the
// expression does anything but n_rows * fid + row.
namespace
{

// A batch just wide enough to cross the mirror's tile width, so block 1
// exists and is narrower than block 0.
detail::ColumnBatch two_block_batch(size_t n, size_t n_features)
{
    detail::ColumnBatch batch;
    batch.features.assign(n_features, std::vector<float>(n));
    batch.feature_names.resize(n_features);
    for (size_t f = 0; f < n_features; ++f)
    {
        batch.feature_names[f] = "f" + std::to_string(f);
        for (size_t r = 0; r < n; ++r)
        {
            // Distinct per (row, feature) within a byte, so a cell read from
            // the wrong block compares unequal instead of coincidentally
            // matching a neighbor.
            batch.features[f][r] = static_cast<float>((r * 7 + f * 13) % 251);
        }
    }
    batch.labels.assign(n, 0.0F);
    for (size_t r = 0; r < n; ++r)
    {
        batch.labels[r] = static_cast<float>(r % 3);
    }
    return batch;
}

} // namespace

TEST_CASE("the mirror addresses a second column block", "[dataset][mirror]")
{
    size_t const width  = Dataset::mirror_tile_width();
    size_t const nf     = width + 5; // one full block, one 5-wide tail
    size_t const n      = 6;
    auto const   ds     = build(two_block_batch(n, nf)).ds;
    auto const   mirror = ds.mirror().bins();

    REQUIRE(ds.n_features() == nf);
    REQUIRE(mirror.size() == n * nf);
    // Every cell, both blocks, against the column store.
    for (size_t f = 0; f < nf; ++f)
    {
        for (size_t r = 0; r < n; ++r)
        {
            CHECK(mirror[ds.mirror().index(r, f)] == ds.bin_at(f, r));
        }
    }
}

TEST_CASE("the mirror's block layout is what it claims", "[dataset][mirror]")
{
    size_t const width = Dataset::mirror_tile_width();
    size_t const nf    = width + 5;
    size_t const n     = 6;
    auto const   ds    = build(two_block_batch(n, nf)).ds;

    // Block 0 is row-major over `width` columns.
    CHECK(ds.mirror().index(0, 0) == 0);
    CHECK(ds.mirror().index(0, 1) == 1);
    CHECK(ds.mirror().index(1, 0) == width);
    // Block 1 starts after block 0's whole extent and is 5 wide.
    CHECK(ds.mirror().index(0, width) == n * width);
    CHECK(ds.mirror().index(1, width) == (n * width) + 5);
    CHECK(ds.mirror().index(0, width + 4) == (n * width) + 4);
    // Distinct addresses, no overlap between the blocks.
    std::vector<bool> seen(n * nf, false);
    for (size_t f = 0; f < nf; ++f)
    {
        for (size_t r = 0; r < n; ++r)
        {
            size_t const at = ds.mirror().index(r, f);
            REQUIRE(at < seen.size());
            CHECK_FALSE(seen[at]);
            seen[at] = true;
        }
    }
}

TEST_CASE("a view shares its parent's bin store; a rewrite owns one",
          "[dataset][store]")
{
    // The store is the sharing unit: one per binned matrix, shared by every
    // view over it, owned outright by a rewrite. Pointer identity, because
    // identity is what the device cache keys its uploads off.
    Dataset const ds = build(four_feature_batch(256)).ds;

    auto const    ids  = every_nth_row(256, 2);
    Dataset const view = ds.with_rows(RowView::encode(ids, ds.plane_n_rows()));
    CHECK(&view.store() == &ds.store());

    std::vector<feature_id_t> const keep = {2, 0};
    Dataset const                   sub  = ds.select_features(keep);
    CHECK(&sub.store() != &ds.store());
}

// INVARIANT: fit-id-gates-resident-reuse
// A row-narrowed view mints a FitId distinct from its parent's, and a copy
// shares one. Anything caching against a Dataset keys on these tokens, so an
// equal token means "the same fit" with no allocator caveat: the device
// resident state is armed for ONE FitId, and a token that compared equal
// across two different fits would leave the previous fit's labels, scores and
// rows live under the next one.
TEST_CASE("identity tokens: minted, shared by copies, distinct per fit",
          "[dataset][store][invariant]")
{
    // The caches these feed skip work on equality, so the hazard is tokens
    // comparing EQUAL for different things. Addresses fail that under
    // allocator or stack-slot reuse; minted counters cannot.
    auto const [mappers, ds, batch] = build(four_feature_batch(128));

    // A copy is the same fit; a view is a different fit over the same labels.
    Dataset const copy = ds;
    CHECK(copy.fit_identity() == ds.fit_identity());
    CHECK(copy.labels_identity() == ds.labels_identity());

    auto const    ids  = every_nth_row(128, 2);
    Dataset const view = ds.with_rows(RowView::encode(ids, ds.plane_n_rows()));
    CHECK(view.fit_identity() != ds.fit_identity());
    CHECK(view.labels_identity() == ds.labels_identity());

    // A second bin of the same data is a different fit AND different labels,
    // however the allocator placed it.
    Dataset const again = Dataset::bin(batch, mappers, DataConfig{});
    CHECK(again.fit_identity() != ds.fit_identity());
    CHECK(again.labels_identity() != ds.labels_identity());

    // Zero is the never-minted sentinel, so a default token matches nothing.
    CHECK(ds.fit_identity() != FitId{});
    CHECK(ds.labels_identity() != LabelsId{});

    // EVERY factory mints, not just the batch path: the first cut left the
    // matrix and plane paths at LabelsId{0}, which made every device-built
    // dataset share one label key, the exact inheritance the token exists
    // to forbid.
    std::vector<float> flat(128 * 4);
    for (size_t i = 0; i < flat.size(); ++i)
    {
        flat[i] = batch.features[i % 4][i / 4];
    }
    features_view const xv{flat.data(), 128, 4};
    Dataset const via_matrix = Dataset::bin(xv, ds.labels(), mappers, DataConfig{});
    CHECK(via_matrix.labels_identity() != LabelsId{});
    CHECK(via_matrix.fit_identity() != FitId{});
    CHECK(via_matrix.labels_identity() != ds.labels_identity());
}

TEST_CASE("Dataset: binning refuses a width the mappers do not describe",
          "[Dataset][edge]")
{
    detail::ColumnBatch batch;
    batch.features = {{0.0F, 1.0F}, {2.0F, 3.0F}};
    batch.labels   = {0.0F, 1.0F};
    batch.feature_names.assign(2, "f");
    BinMappers const mappers = BinMappers::fit(batch, {});

    detail::ColumnBatch narrow;
    narrow.features = {{0.0F, 1.0F}};
    narrow.labels   = {0.0F, 1.0F};
    narrow.feature_names.assign(1, "f");
    REQUIRE_THROWS_WITH(Dataset::bin(narrow, mappers, {}),
                        Catch::Matchers::ContainsSubstring("columns must match"));
}

// INVARIANT: label-block-rows-by-targets
// The label block is n_rows x n_targets row-major: target k of row r sits at
// r * n_targets + k, and a view gathers whole rows of it, so a rewrite of the
// view's rows carries every target of every selected row in view order. A
// vector y is the block at width 1, which is why every single-target reader
// of labels() is untouched by the width.
TEST_CASE("Dataset: a label block of K targets keeps its width through a view",
          "[dataset][labels]")
{
    size_t const       n       = 16;
    size_t const       k       = 3;
    auto const         batch   = two_feature_batch(n);
    BinMappers const   mappers = BinMappers::fit(batch, BinMapperConfig{});
    std::vector<float> block(n * k);
    for (size_t i = 0; i < block.size(); ++i)
    {
        block[i] = static_cast<float>(i);
    }
    std::vector<float> flat(n * 2);
    for (size_t r = 0; r < n; ++r)
    {
        flat[(r * 2) + 0] = batch.features[0][r];
        flat[(r * 2) + 1] = batch.features[1][r];
    }
    features_view const X{flat.data(), n, 2};

    Dataset const wide = Dataset::bin(X, block, mappers, {});
    CHECK(wide.n_targets() == k);
    CHECK(wide.plane_n_rows() == n);
    CHECK(wide.labels().size() == n * k);

    SECTION("a vector y is width 1 and the rows come from the matrix")
    {
        Dataset const narrow = Dataset::bin(X, batch.labels, mappers, {});
        CHECK(narrow.n_targets() == 1);
        CHECK(narrow.plane_n_rows() == n);
    }

    SECTION("a view gathers whole rows of the block")
    {
        std::vector<row_id_t> const rows{5, 2, 11};
        Dataset const view = wide.with_rows(RowView::encode(rows, n)).materialize();
        REQUIRE(view.n_targets() == k);
        REQUIRE(view.labels().size() == rows.size() * k);
        for (size_t i = 0; i < rows.size(); ++i)
        {
            for (size_t j = 0; j < k; ++j)
            {
                CHECK(view.labels()[(i * k) + j] == block[(rows[i] * k) + j]);
            }
        }
    }

    SECTION("from_bins reads its rows off the columns")
    {
        Bins const    bins    = bins_of(wide);
        Dataset const rebuilt = Dataset::from_bins(BinColumns{bins.u8}, mappers, block);
        CHECK(rebuilt.n_targets() == k);
        CHECK(rebuilt.plane_n_rows() == n);
    }

    SECTION("a block that is not whole rows is refused")
    {
        std::vector<float> ragged(block.begin(), block.end() - 1);
        CHECK_THROWS_AS(Dataset::bin(X, ragged, mappers, {}), std::invalid_argument);
        CHECK_THROWS_WITH(Dataset::bin(X, ragged, mappers, {}),
                          Catch::Matchers::ContainsSubstring("47 labels for 16 rows"));
    }
}
