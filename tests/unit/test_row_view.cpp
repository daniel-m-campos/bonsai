#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/config/bin_mapper_config.hpp"
#include "bonsai/config/tree_config.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/grower.hpp"
#include "bonsai/row_view.hpp"
#include "bonsai/tree.hpp"
#include "bonsai/types.hpp"
#include "test_grower_helpers.hpp"

using namespace bonsai; // NOLINT

namespace
{

std::vector<row_id_t> iota_rows(row_id_t begin, row_id_t end)
{
    std::vector<row_id_t> rows(static_cast<size_t>(end - begin));
    std::iota(rows.begin(), rows.end(), begin);
    return rows;
}

constexpr size_t k_rows     = 400;
constexpr size_t k_features = 4;

struct Plane
{
    Dataset            ds;
    std::vector<float> grad;
    std::vector<float> hess;
};

Plane make_plane()
{
    std::mt19937                          rng(7);
    std::uniform_real_distribution<float> uni(0.0F, 1.0F);
    detail::ColumnBatch                   batch;
    for (size_t j = 0; j < k_features; ++j)
    {
        std::vector<float> column(k_rows);
        for (float &v : column)
        {
            v = uni(rng);
        }
        batch.features.push_back(std::move(column));
        batch.feature_names.push_back("f" + std::to_string(j));
    }
    batch.labels.assign(k_rows, 0.0F);
    BinMappers         mappers = BinMappers::fit(batch, BinMapperConfig{});
    Dataset            ds      = Dataset::bin(batch, mappers, {});
    std::vector<float> grad(k_rows);
    for (size_t i = 0; i < k_rows; ++i)
    {
        grad[i] = batch.features[0][i] - 0.5F + (0.25F * batch.features[1][i]);
    }
    return Plane{.ds   = std::move(ds),
                 .grad = std::move(grad),
                 .hess = std::vector<float>(k_rows, 1.0F)};
}

std::vector<float> narrow(std::span<float const> values, std::span<row_id_t const> rows)
{
    std::vector<float> out;
    out.reserve(rows.size());
    for (row_id_t const r : rows)
    {
        out.push_back(values[r]);
    }
    return out;
}

// Every node field of a tree, floats compared by their bits: two trees match
// here only if the models are identical, not merely close.
std::string tree_bytes(DenseTree const &tree)
{
    std::ostringstream out;
    out << tree.params().depth << ':' << tree.params().n_leaves;
    for (DenseTree::Node const &n : tree.nodes())
    {
        out << '|' << n.feature_id << ','
            << std::bit_cast<uint32_t>(n.threshold_or_value) << ',' << n.left << ','
            << n.right << ',' << int{n.default_left};
    }
    return out.str();
}

TreeConfig fill_config()
{
    return TreeConfig{.min_child_hess   = 0.0F,
                      .lambda_l2        = 1.0F,
                      .feature_fraction = 1.0F,
                      .max_depth        = 4,
                      .min_data_in_leaf = 1};
}

// One tree over the rows `sel` names.
std::string grown(Dataset const &ds, std::span<float const> grad,
                  std::span<float const> hess, RowSelection const &sel)
{
    DepthwiseGrower<> grower{fill_config()};
    return tree_bytes(grower.grow(ds, grad, hess, sel).tree);
}

} // namespace

TEST_CASE("all_rows is the identity in constant time")
{
    RowView const view = RowView::all(1000);
    CHECK(view.form() == RowView::Form::Range);
    CHECK(view.size() == 1000);
    CHECK(view.is_identity());
    CHECK(view.n_runs() == 1);
    CHECK(view.parent_rows() == 1000);
}

TEST_CASE("the encoder run-length encodes into the three forms")
{
    SECTION("one ascending run is a range")
    {
        RowView const view = RowView::encode(iota_rows(100, 900), 1000);
        CHECK(view.form() == RowView::Form::Range);
        CHECK(view.size() == 800);
        CHECK_FALSE(view.is_identity());
    }
    SECTION("the whole ascending run is the identity")
    {
        RowView const view = RowView::encode(iota_rows(0, 1000), 1000);
        CHECK(view.form() == RowView::Form::Range);
        CHECK(view.is_identity());
    }
    SECTION("a range short of the parent is not the identity")
    {
        RowView const view = RowView::encode(iota_rows(0, 999), 1000);
        CHECK(view.form() == RowView::Form::Range);
        CHECK_FALSE(view.is_identity());
    }
    SECTION("a few blocks are segments")
    {
        std::vector<row_id_t> rows = iota_rows(0, 100);
        for (row_id_t r : iota_rows(500, 700))
        {
            rows.push_back(r);
        }
        for (row_id_t r : iota_rows(900, 1000))
        {
            rows.push_back(r);
        }
        RowView const view = RowView::encode(rows, 1000);
        CHECK(view.form() == RowView::Form::Segments);
        CHECK(view.n_runs() == 3);
        CHECK(view.size() == 400);
        CHECK_FALSE(view.is_identity());
    }
    SECTION("every-other-row is a gather, not 500 segments")
    {
        std::vector<row_id_t> rows;
        for (row_id_t r = 0; r < 1000; r += 2)
        {
            rows.push_back(r);
        }
        RowView const view = RowView::encode(rows, 1000);
        CHECK(view.form() == RowView::Form::Gather);
        CHECK(view.size() == 500);
    }
    SECTION("a descending list is a gather that keeps its order")
    {
        std::vector<row_id_t> const rows{9, 7, 5, 3, 1};
        RowView const               view = RowView::encode(rows, 10);
        CHECK(view.form() == RowView::Form::Gather);
        CHECK(view.materialize() == rows);
    }
    SECTION("duplicates stay duplicated")
    {
        std::vector<row_id_t> const rows{0, 0, 1, 1, 2};
        RowView const               view = RowView::encode(rows, 3);
        CHECK(view.size() == 5);
        CHECK_FALSE(view.is_identity());
        CHECK(view.materialize() == rows);
    }
}

TEST_CASE("materialize round-trips every form")
{
    std::vector<std::vector<row_id_t>> const cases{iota_rows(0, 64),
                                                   iota_rows(7, 33),
                                                   {1, 2, 3, 40, 41, 42, 90},
                                                   {5, 1, 99, 4},
                                                   {0, 0, 0}};
    for (auto const &rows : cases)
    {
        RowView const view = RowView::encode(rows, 100);
        CHECK(view.size() == rows.size());
        CHECK(view.materialize() == rows);
    }
}

TEST_CASE("density is the occupancy of the bounding span")
{
    CHECK(RowView::all(100).density() == 1.0);
    CHECK(RowView::encode(iota_rows(10, 20), 100).density() == 1.0);
    // 10 rows spread over a span of 20
    std::vector<row_id_t> rows = iota_rows(0, 5);
    for (row_id_t r : iota_rows(15, 20))
    {
        rows.push_back(r);
    }
    CHECK(RowView::encode(rows, 100).density() == 0.5);
}

TEST_CASE("runs describe the contiguous forms and nothing else")
{
    CHECK(RowView::all(100).runs().size() == 1);
    CHECK(rows_in(RowView::all(100).runs()) == 100);
    RowView const range = RowView::encode(iota_rows(10, 90), 100);
    CHECK(range.runs().size() == 1);
    CHECK(range.runs().front().start == 10);
    CHECK(rows_in(range.runs()) == range.size());
    std::vector<row_id_t> segmented = iota_rows(0, 20);
    for (row_id_t const r : iota_rows(60, 90))
    {
        segmented.push_back(r);
    }
    RowView const segments = RowView::encode(segmented, 100);
    CHECK(segments.runs().size() == 2);
    CHECK(rows_in(segments.runs()) == segments.size());
    // A gather has no contiguity to spend, so it offers no runs and the fill
    // keeps its per-row indirection.
    std::vector<row_id_t> const scattered{9, 7, 5, 3, 1};
    CHECK(RowView::encode(scattered, 100).runs().empty());
}

// A sampler's list leaves most of the plane behind, and the fills gather
// through it: the tree it grows is the tree its rows grow on their own.
TEST_CASE("DepthwiseGrower: a row list grows the tree its rows grow on their own",
          "[grower][rows]")
{
    Plane const           plane = make_plane();
    std::vector<row_id_t> rows;
    SECTION("one contiguous block")
    {
        rows = iota_rows(37, 337);
    }
    SECTION("many short blocks")
    {
        for (row_id_t start = 0; start < static_cast<row_id_t>(k_rows); start += 8)
        {
            for (row_id_t r = start; r < start + 3; ++r)
            {
                rows.push_back(r);
            }
        }
    }

    Dataset const               copy = test::select_rows(plane.ds, rows);
    std::vector<float> const    g    = narrow(plane.grad, rows);
    std::vector<float> const    h    = narrow(plane.hess, rows);
    std::vector<row_id_t> const ids  = iota_rows(0, static_cast<row_id_t>(rows.size()));
    RowSelection const          every_row{ids, {.identity = true}};
    CHECK(grown(plane.ds, plane.grad, plane.hess, rows) ==
          grown(copy, g, h, every_row));
    CHECK(grown(plane.ds, plane.grad, {}, rows) == grown(copy, g, {}, every_row));
}
