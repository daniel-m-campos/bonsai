#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include "bonsai/config/tree_config.hpp"
#include "bonsai/histogram.hpp"
#include "bonsai/monotone.hpp"
#include "bonsai/split.hpp"
#include "bonsai/types.hpp"
#include "test_split_helpers.hpp"

using namespace bonsai;       // NOLINT
using namespace bonsai::test; // NOLINT

namespace
{

struct ParentScan
{
    std::vector<HistCell> prefix;
    HistCell              missing;
    double                real_grad;
    double                real_hess;
    double                parent_score;
};

SplitInput const &populated_front(FrontierInput frontier)
{
    return *std::ranges::find_if(frontier,
                                 [](SplitInput const &p) { return !p.hists.empty(); });
}

ParentScan parent_scan(SplitInput const &parent, feature_id_t fid,
                       TreeConfig const &cfg)
{
    Histogram const &hist    = parent.hists[fid];
    HistCell const   totals  = hist.totals();
    HistCell const  &missing = hist.missing();
    ParentScan       scan{.prefix       = std::vector<HistCell>(hist.prefix_size()),
                          .missing      = missing,
                          .real_grad    = totals.sum_grad - missing.sum_grad,
                          .real_hess    = totals.sum_hess - missing.sum_hess,
                          .parent_score = score(totals.sum_grad, totals.sum_hess,
                                                cfg.lambda_l1, cfg.lambda_l2)};
    hist.fill_prefix(scan.prefix);
    return scan;
}

double children_or_parent(ParentScan const &p, size_t b, bool default_left,
                          TreeConfig const &cfg)
{
    double const left_grad  = p.prefix[b].sum_grad;
    double const left_hess  = p.prefix[b].sum_hess;
    double const right_grad = p.real_grad - left_grad;
    double const right_hess = p.real_hess - left_hess;
    double const grad_left  = left_grad + (default_left ? p.missing.sum_grad : 0.0);
    double const hess_left  = left_hess + (default_left ? p.missing.sum_hess : 0.0);
    double const grad_right = right_grad + (!default_left ? p.missing.sum_grad : 0.0);
    double const hess_right = right_hess + (!default_left ? p.missing.sum_hess : 0.0);
    if (hess_left < cfg.min_child_hess || hess_right < cfg.min_child_hess)
    {
        return p.parent_score;
    }
    return score(grad_left, hess_left, cfg.lambda_l1, cfg.lambda_l2) +
           score(grad_right, hess_right, cfg.lambda_l1, cfg.lambda_l2);
}

SplitOutput scalar_level_feature(FrontierInput frontier, feature_id_t fid,
                                 TreeConfig const &cfg)
{
    SplitOutput  best;
    size_t const n_bins = populated_front(frontier).hists[fid].prefix_size();
    if (n_bins == 0)
    {
        return best;
    }
    std::vector<ParentScan> scans;
    double                  sum_parent_score = 0.0;
    bool                    two_dirs         = false;
    for (size_t p = 0; p < frontier.size(); ++p)
    {
        if (frontier[p].hists.empty())
        {
            continue;
        }
        scans.push_back(parent_scan(frontier[p], fid, cfg));
        sum_parent_score += scans.back().parent_score;
        HistCell const &m = scans.back().missing;
        two_dirs          = two_dirs || m.sum_grad != 0.0F || m.sum_hess != 0.0F;
    }
    for (size_t b = 0; b < n_bins; ++b)
    {
        for (size_t d = 0; d < (two_dirs ? 2U : 1U); ++d)
        {
            double sum_children_score = 0.0;
            for (ParentScan const &scan : scans)
            {
                sum_children_score += children_or_parent(scan, b, d == 0, cfg);
            }
            offer_split(best, sum_children_score - sum_parent_score, fid,
                        static_cast<bin_id_t>(b), d == 0, cfg);
        }
    }
    return best;
}

SplitOutput scalar_level_scan(FrontierInput frontier, TreeConfig const &cfg)
{
    SplitOutput best;
    if (std::ranges::all_of(frontier,
                            [](SplitInput const &p) { return p.hists.empty(); }))
    {
        return best;
    }
    for (feature_id_t fid = 0; fid < populated_front(frontier).hists.size(); ++fid)
    {
        SplitOutput const mine = scalar_level_feature(frontier, fid, cfg);
        if (mine.valid && mine.gain > best.gain)
        {
            best = mine;
        }
    }
    return best;
}

std::vector<size_t> random_bins(std::mt19937 &rng, size_t n_features)
{
    std::vector<size_t> bins(n_features);
    for (size_t &n : bins)
    {
        n = rng() % 8 == 0 ? 1 : std::uniform_int_distribution<size_t>(2, 256)(rng);
    }
    return bins;
}

SplitInput random_parent(std::mt19937 &rng, std::vector<size_t> const &bins,
                         bool with_missing)
{
    size_t const  rows = std::uniform_int_distribution<size_t>(0, 200)(rng);
    SplitInput    node{.hists = {}, .rows = {}};
    HistogramDraw draw{rng, rows, with_missing};
    for (size_t const n_bins : bins)
    {
        node.hists.push_back(draw(n_bins));
    }
    return node;
}

SplitInput zero_parent(std::vector<size_t> const &bins)
{
    SplitInput node{.hists = {}, .rows = {}};
    for (size_t const n_bins : bins)
    {
        node.hists.push_back(Histogram{n_bins});
    }
    return node;
}

std::vector<SplitInput> random_frontier(std::mt19937 &rng)
{
    size_t const n_parents    = std::uniform_int_distribution<size_t>(1, 24)(rng);
    size_t const n_features   = std::uniform_int_distribution<size_t>(1, 20)(rng);
    auto const   bins         = random_bins(rng, n_features);
    bool const   with_missing = rng() % 2 == 0;
    std::vector<SplitInput> frontier;
    for (size_t p = 0; p < n_parents; ++p)
    {
        frontier.push_back(rng() % 5 == 0 ? SplitInput{}
                                          : random_parent(rng, bins, with_missing));
    }
    return frontier;
}

struct LeafTable
{
    std::vector<double> grad;
    std::vector<float>  weight;
    std::vector<float>  value;

    void push(double g, double w)
    {
        grad.push_back(g);
        weight.push_back(static_cast<float>(w));
        value.push_back(w > 0.0 ? static_cast<float>(-g / w) : 0.0F);
    }

    double projected_objective(std::vector<int> const &levels)
    {
        project_monotone(levels, weight, value);
        double total = 0.0;
        for (size_t leaf = 0; leaf < grad.size(); ++leaf)
        {
            double const x = value[leaf];
            total -=
                (2.0 * grad[leaf] * x) + (static_cast<double>(weight[leaf]) * x * x);
        }
        return total;
    }
};

struct MonotoneLevel
{
    std::vector<SplitInput> frontier;
    std::vector<int>        directions;
    TreeConfig              cfg;
};

// The definition the finder is held to, written the long way: build the leaf
// table a candidate would leave, project it, and read the objective off it.
double reference_gain(MonotoneLevel const &level, feature_id_t fid, size_t b,
                      bool default_left)
{
    TreeConfig const &cfg = level.cfg;
    LeafTable         parents;
    LeafTable         children;
    for (SplitInput const &node : level.frontier)
    {
        if (node.hists.empty())
        {
            double const share = cfg.min_child_hess > 0.0F ? 0.5 : 1.0;
            parents.push(0.0, cfg.lambda_l2);
            children.push(0.0, share * cfg.lambda_l2);
            children.push(0.0, share * cfg.lambda_l2);
            continue;
        }
        ParentScan const p      = parent_scan(node, fid, cfg);
        HistCell const   totals = node.hists[fid].totals();
        double const     whole  = l1_thresholded(totals.sum_grad, cfg.lambda_l1);
        double const     weight = totals.sum_hess + cfg.lambda_l2;
        parents.push(whole, weight);
        double const m_grad = default_left ? p.missing.sum_grad : 0.0;
        double const m_hess = default_left ? p.missing.sum_hess : 0.0;
        double const gL     = p.prefix[b].sum_grad + m_grad;
        double const hL     = p.prefix[b].sum_hess + m_hess;
        double const gR     = totals.sum_grad - gL;
        double const hR     = totals.sum_hess - hL;
        if (hL < cfg.min_child_hess || hR < cfg.min_child_hess)
        {
            children.push(0.5 * whole, 0.5 * weight);
            children.push(0.5 * whole, 0.5 * weight);
            continue;
        }
        children.push(l1_thresholded(gL, cfg.lambda_l1), hL + cfg.lambda_l2);
        children.push(l1_thresholded(gR, cfg.lambda_l1), hR + cfg.lambda_l2);
    }
    std::vector<int> after = level.directions;
    after.push_back(monotone_constraint_of(cfg, fid));
    return children.projected_objective(after) -
           parents.projected_objective(level.directions);
}

struct LevelShape
{
    size_t max_depth    = 3;
    size_t max_features = 5;
};

MonotoneLevel random_monotone_level(std::mt19937 &rng, LevelShape shape = {})
{
    size_t const        depth        = rng() % (shape.max_depth + 1);
    size_t const        n_features   = 1 + (rng() % shape.max_features);
    bool const          with_missing = rng() % 2 == 0;
    std::vector<size_t> bins(n_features);
    for (size_t &n : bins)
    {
        n = std::uniform_int_distribution<size_t>(2, 12)(rng);
    }
    MonotoneLevel level{.frontier = {}, .directions = {}, .cfg = random_rule(rng)};
    level.cfg.lambda_l2 = rng() % 3 == 0 ? 0.5F : 1.0F;
    for (size_t p = 0; p < size_t{1} << depth; ++p)
    {
        level.frontier.push_back(rng() % 6 == 0 && p > 0
                                     ? SplitInput{}
                                     : random_parent(rng, bins, with_missing));
    }
    for (size_t fid = 0; fid < n_features; ++fid)
    {
        level.cfg.monotone_constraints.push_back(static_cast<int>(rng() % 3) - 1);
    }
    bool const constrained = has_monotone_constraint(level.cfg.monotone_constraints);
    for (size_t lvl = 0; lvl < depth; ++lvl)
    {
        level.directions.push_back(constrained ? static_cast<int>(rng() % 3) - 1 : 0);
    }
    return level;
}

void repeat_first_feature(MonotoneLevel &level)
{
    for (SplitInput &node : level.frontier)
    {
        if (!node.hists.empty())
        {
            Histogram again{node.hists[0].size()};
            again.add_cells(node.hists[0].all_cells());
            node.hists.push_back(std::move(again));
        }
    }
    level.cfg.monotone_constraints.push_back(level.cfg.monotone_constraints.front());
}

// The reference holds its table in float, as the tree does, so it agrees with
// the finder's doubles to about seven digits of the scores involved.
double float_slack(MonotoneLevel const &level, double gain)
{
    double scale = 1.0 + std::abs(gain);
    for (SplitInput const &node : level.frontier)
    {
        if (!node.hists.empty())
        {
            HistCell const t = node.hists[0].totals();
            scale += score(t.sum_grad, t.sum_hess, 0.0, level.cfg.lambda_l2);
        }
    }
    return 1e-5 * scale;
}

} // namespace

// The constrained feature's cut at bin 0 puts the higher value on the left,
// which a +1 constraint forbids: the projection pools the two children back
// into the parent and the cut's gain of 9 comes to nothing. The free
// feature's weak cut keeps its 0.25.
TEST_CASE("HistogramLevelSplitFinder: a cut the projection takes back loses to one it "
          "keeps",
          "[split][level][monotone]")
{
    Histogram forbidden{3};
    forbidden.add(0, -3.0, 1.0);
    forbidden.add(1, +3.0, 1.0);
    Histogram weak{3};
    weak.add(0, -0.5, 1.0);
    weak.add(1, +0.5, 1.0);
    SplitInput node{.hists = {}, .rows = {}};
    node.hists.push_back(std::move(forbidden));
    node.hists.push_back(std::move(weak));
    FrontierInput const root{&node, 1};
    TreeConfig cfg{.min_child_hess = 0.0F, .lambda_l2 = 1.0F, .min_data_in_leaf = 0};

    SplitOutput const unconstrained = HistogramLevelSplitFinder::find(root, cfg);
    REQUIRE(unconstrained.valid);
    CHECK(unconstrained.feature_id == feature_id_t{0});
    CHECK(unconstrained.gain == 9.0);

    SECTION("the constraint the cut violates hands the level to the other feature")
    {
        cfg.monotone_constraints = {+1, 0};
        SplitOutput const s      = HistogramLevelSplitFinder::find(root, cfg);
        REQUIRE(s.valid);
        CHECK(s.feature_id == feature_id_t{1});
        CHECK(s.bin_id == bin_id_t{0});
        CHECK(s.gain == 0.25);
        CHECK(same_split(s, HistogramLevelSplitFinder::find_by_feature(root, cfg)));
    }
    SECTION("the constraint the cut honors leaves its gain whole")
    {
        cfg.monotone_constraints = {-1, 0};
        SplitOutput const s      = HistogramLevelSplitFinder::find(root, cfg);
        REQUIRE(s.valid);
        CHECK(s.feature_id == feature_id_t{0});
        CHECK(s.gain == 9.0);
    }
    SECTION("with no other feature the level has no cut")
    {
        cfg.monotone_constraints = {+1, +1};
        CHECK_FALSE(HistogramLevelSplitFinder::find(root, cfg).valid);
    }
}

// INVARIANT: level-score-is-the-projected-objective
// Under a monotone constraint the level finder's gain for a candidate is the
// regularized objective of the leaf table that candidate would leave once
// projected, minus the same for the frontier as it stands. The winner is
// therefore the cut whose finished table is best, not the cut whose
// unconstrained children are. Checked against the definition written out with
// project_monotone, over frontiers one to eight nodes wide with empty nodes,
// missing values, both signs, free and constrained earlier levels, and a
// hessian floor that leaves nodes unsplit.
TEST_CASE("HistogramLevelSplitFinder: a projected gain is the projected table's "
          "objective",
          "[split][level][monotone][invariant]")
{
    std::mt19937 rng(1912);
    size_t       valid = 0;
    for (int trial = 0; trial < 400; ++trial)
    {
        MonotoneLevel const level = random_monotone_level(rng);
        SplitOutput const   got   = HistogramLevelSplitFinder::find(
            level.frontier, level.cfg, level.directions);
        REQUIRE(same_split(got, HistogramLevelSplitFinder::find_by_feature(
                                    level.frontier, level.cfg, level.directions)));

        double const floor      = got.valid ? got.gain : level.cfg.min_gain_to_split;
        size_t const n_features = populated_front(level.frontier).hists.size();
        for (feature_id_t fid = 0; fid < n_features; ++fid)
        {
            size_t const cuts =
                populated_front(level.frontier).hists[fid].prefix_size();
            for (size_t b = 0; b < cuts; ++b)
            {
                for (bool const default_left : {true, false})
                {
                    double const want = reference_gain(level, fid, b, default_left);
                    REQUIRE(want <= floor + float_slack(level, want));
                }
            }
        }
        if (got.valid)
        {
            REQUIRE(got.gain ==
                    Catch::Approx(reference_gain(level, got.feature_id, got.bin_id,
                                                 got.default_left))
                        .margin(float_slack(level, got.gain)));
            ++valid;
        }
    }
    CHECK(valid > 200);
}

// INVARIANT: projected-bound-skips-no-winner
// Once a tree holds a constrained level, find scores a feature on its chains
// only if the feature's unprojected children score, less the pooled score of
// the frontier, reaches the best projected gain found so far. Pooling only
// lowers a score, so a feature it skips can neither win nor tie, and find
// returns find_by_feature's split to the bit: over frontiers up to 32 nodes
// and 48 features wide, with empty nodes, missing values, both signs, and a
// repeated feature tying for the lead.
TEST_CASE("HistogramLevelSplitFinder: a constrained tree's level matches the scan by "
          "feature on wide frontiers",
          "[split][level][monotone]")
{
    std::mt19937 rng(3117);
    size_t       projected = 0;
    size_t       repeated  = 0;
    for (int trial = 0; trial < 400; ++trial)
    {
        MonotoneLevel level =
            random_monotone_level(rng, {.max_depth = 5, .max_features = 48});
        if (trial % 4 == 0)
        {
            repeat_first_feature(level);
        }
        SplitOutput const want = HistogramLevelSplitFinder::find_by_feature(
            level.frontier, level.cfg, level.directions);
        REQUIRE(same_split(HistogramLevelSplitFinder::find(level.frontier, level.cfg,
                                                           level.directions),
                           want));
        bool const scored = want.valid && has_monotone_constraint(level.directions);
        projected += scored ? 1 : 0;
        repeated += scored && trial % 4 == 0 && want.feature_id == 0 ? 1 : 0;
    }
    CHECK(projected > 150);
    CHECK(repeated > 0);
}

TEST_CASE("HistogramLevelSplitFinder: a free feature keeps its unprojected gain until "
          "the tree cuts a constrained one",
          "[split][level][monotone]")
{
    std::mt19937 rng(77);
    size_t       free_wins = 0;
    for (int trial = 0; trial < 200; ++trial)
    {
        MonotoneLevel level = random_monotone_level(rng);
        level.directions.assign(level.directions.size(), 0);
        level.cfg.monotone_constraints.assign(level.cfg.monotone_constraints.size(), 0);
        level.cfg.monotone_constraints[0] = +1;
        SplitOutput const got             = HistogramLevelSplitFinder::find(
            level.frontier, level.cfg, level.directions);
        if (!got.valid || got.feature_id == 0)
        {
            continue;
        }
        SplitOutput want;
        for (feature_id_t fid = 1; fid < populated_front(level.frontier).hists.size();
             ++fid)
        {
            SplitOutput const mine =
                scalar_level_feature(level.frontier, fid, level.cfg);
            if (mine.valid && mine.gain > want.gain)
            {
                want = mine;
            }
        }
        REQUIRE(same_split(got, want));
        ++free_wins;
    }
    CHECK(free_wins > 50);
}

TEST_CASE("HistogramLevelSplitFinder: a cut no node can make is refused under a "
          "constraint",
          "[split][level][monotone][edge]")
{
    std::mt19937 rng(451);
    for (int trial = 0; trial < 400; ++trial)
    {
        MonotoneLevel level         = random_monotone_level(rng);
        level.cfg.min_child_hess    = 1e9F;
        level.cfg.min_gain_to_split = 0.0F;
        level.cfg.lambda_l2         = 0.0F;
        level.cfg.monotone_constraints.assign(level.cfg.monotone_constraints.size(),
                                              trial % 2 == 0 ? +1 : -1);
        level.directions.assign(level.directions.size(), trial % 3 == 0 ? 0 : +1);
        REQUIRE_FALSE(
            HistogramLevelSplitFinder::find(level.frontier, level.cfg, level.directions)
                .valid);
    }
}

TEST_CASE("HistogramLevelSplitFinder: past six constrained levels a level is scored "
          "unprojected",
          "[split][level][monotone][edge]")
{
    std::mt19937              rng(64);
    std::vector<size_t> const bins{6, 9};
    std::vector<SplitInput>   frontier;
    for (size_t p = 0; p < 64; ++p)
    {
        frontier.push_back(random_parent(rng, bins, false));
    }
    TreeConfig        cfg{.lambda_l2 = 1.0F, .min_data_in_leaf = 0};
    SplitOutput const unconstrained = HistogramLevelSplitFinder::find(frontier, cfg);
    cfg.monotone_constraints        = {+1, -1};

    CHECK(same_split(
        HistogramLevelSplitFinder::find(frontier, cfg, std::vector<int>(6, +1)),
        unconstrained));
    CHECK_FALSE(same_split(HistogramLevelSplitFinder::find(
                               frontier, cfg, std::vector<int>{+1, +1, +1, +1, +1, 0}),
                           unconstrained));
}

TEST_CASE("HistogramLevelSplitFinder: single-parent frontier reproduces node finder",
          "[split][level][single-parent]")
{
    auto                node = obvious_cut_node();
    FrontierInput const span{&node, 1};

    TreeConfig cfg{.lambda_l2 = 1.0F, .min_data_in_leaf = 0};

    SplitOutput const node_s  = HistogramNodeSplitFinder::find(node, cfg);
    SplitOutput const level_s = HistogramLevelSplitFinder::find(span, cfg);

    REQUIRE(node_s.valid);
    REQUIRE(level_s.valid);
    CHECK(level_s.feature_id == node_s.feature_id);
    CHECK(level_s.bin_id == node_s.bin_id);
    CHECK(level_s.default_left == node_s.default_left);
    CHECK(level_s.gain == node_s.gain);
}

// INVARIANT: level-finder-reads-own-feature-totals
// The level finder reads each parent's right side and parent score from the
// feature's own histogram, so a feature whose float cells sum differently
// from its neighbors offers no phantom cut on an empty side.
TEST_CASE("HistogramLevelSplitFinder: scores each feature against its own totals",
          "[split][level][totals]")
{
    std::array<SplitInput, 2> frontier{disagreeing_totals_node(),
                                       disagreeing_totals_node()};
    TreeConfig const          cfg{.lambda_l2 = 1.0F, .min_data_in_leaf = 0};

    SplitOutput const s = HistogramLevelSplitFinder::find(frontier, cfg);

    REQUIRE(s.valid);
    CHECK(s.feature_id == feature_id_t{0});
    CHECK(s.bin_id == bin_id_t{0});
    CHECK(s.gain == 2.0 * weak_cut_gain(cfg));
}

TEST_CASE("HistogramLevelSplitFinder: sums per-parent gains across the frontier",
          "[split][level][sum]")
{
    // Two identical parents; each has the obvious cut at bin 0, gain 1.0.
    // Summed level gain = 2.0.
    auto const frontier_arr  = std::array{obvious_cut_node(), obvious_cut_node()};
    FrontierInput const span = frontier_arr;

    TreeConfig cfg{.min_child_hess = 0.0F, .lambda_l2 = 1.0F, .min_data_in_leaf = 0};

    SplitOutput const s = HistogramLevelSplitFinder::find(span, cfg);

    REQUIRE(s.valid);
    CHECK(s.feature_id == feature_id_t{0});
    CHECK(s.bin_id == bin_id_t{0});

    double const per_parent_gain = score(-1.0, 1.0, cfg.lambda_l2) +
                                   score(+1.0, 1.0, cfg.lambda_l2) -
                                   score(0.0, 2.0, cfg.lambda_l2);
    CHECK(s.gain == 2.0 * per_parent_gain);
}

TEST_CASE(
    "HistogramLevelSplitFinder: picks the summed-gain argmax, not per-parent picks",
    "[split][level][argmax]")
{
    // 4-bin histograms: bins 0,1 are cut positions; bin 2 last-real; bin 3 missing.
    //
    // Parent A favors cut at bin 0:
    //   bin0=(-2,1) bin1=(0,1) bin2=(0,1) missing=(0,0)
    //   gain@0 = score(-2,1,1)+score(0,2,1) - score(-2,3,1) = 2 + 0 - 1 = 1
    //   gain@1 = score(-2,2,1)+score(0,1,1) - 1               = 4/3 + 0 - 1 = 1/3
    //
    // Parent B strongly favors cut at bin 1:
    //   bin0=(0,1) bin1=(0,1) bin2=(-4,1) missing=(0,0)
    //   gain@0 = score(0,1,1)+score(-4,2,1) - score(-4,3,1)   = 0 + 16/3 - 4 = 4/3
    //   gain@1 = score(0,2,1)+score(-4,1,1) - 4                = 0 + 8 - 4 = 4
    //
    // Summed: bin0 = 1 + 4/3 = 7/3; bin1 = 1/3 + 4 = 13/3.
    // Level finder must pick bin 1 (sum-argmax), not bin 0 (parent A's pick).

    auto make_a = []
    {
        Histogram h{4};
        h.add(0, -2.0, 1.0);
        h.add(1, 0.0, 1.0);
        h.add(2, 0.0, 1.0);
        return node_of(std::move(h));
    };
    auto make_b = []
    {
        Histogram h{4};
        h.add(0, 0.0, 1.0);
        h.add(1, 0.0, 1.0);
        h.add(2, -4.0, 1.0);
        return node_of(std::move(h));
    };

    auto const          frontier_arr = std::array{make_a(), make_b()};
    FrontierInput const span         = frontier_arr;

    TreeConfig cfg{.min_child_hess = 0.0F, .lambda_l2 = 1.0F, .min_data_in_leaf = 0};

    SplitOutput const s = HistogramLevelSplitFinder::find(span, cfg);

    REQUIRE(s.valid);
    CHECK(s.feature_id == feature_id_t{0});
    CHECK(s.bin_id == bin_id_t{1});

    // bin=1: Parent A children (gL=-2, hL=2), (gR=0, hR=1); B children (gL=0, hL=2),
    // (gR=-4, hR=1). 13/3 mathematically; Approx because the level finder's
    // accumulation order differs.
    double const expected_gain =
        (score(-2.0, 2.0, cfg.lambda_l2) + score(0.0, 1.0, cfg.lambda_l2) -
         score(-2.0, 3.0, cfg.lambda_l2)) +
        (score(0.0, 2.0, cfg.lambda_l2) + score(-4.0, 1.0, cfg.lambda_l2) -
         score(-4.0, 3.0, cfg.lambda_l2));
    CHECK(s.gain == Catch::Approx(expected_gain).epsilon(1e-12));
}

// INVARIANT: infeasible-node-scores-its-parent
// A frontier node whose children would fall under min_child_hess contributes
// its parent score (zero gain) to a level candidate instead of vetoing it. At
// real depths some frontier node is always near-empty, so a veto rejected
// every good deep cut. The device level finder holds the same rule, pinned
// by its own parity case in test_cuda_grower.cpp.
TEST_CASE("HistogramLevelSplitFinder: an infeasible parent scores zero, not a veto",
          "[split][level][min_child_hess][invariant]")
{
    // Parent A and B both have the obvious cut at bin 0, but B's children
    // hess (0.5) is below min_child_hess (0.8): B contributes its parent
    // score and A's gain carries the cut.
    auto make_b = []
    {
        Histogram h{3};
        h.add(0, -1.0, 0.5);
        h.add(1, +1.0, 0.5);
        return node_of(std::move(h));
    };

    auto const          frontier_arr = std::array{obvious_cut_node(), make_b()};
    FrontierInput const span         = frontier_arr;

    TreeConfig cfg{.min_child_hess = 0.8F, .lambda_l2 = 1.0F, .min_data_in_leaf = 0};

    SplitOutput const s = HistogramLevelSplitFinder::find(span, cfg);

    CHECK(s.valid);
    CHECK(s.feature_id == 0);
    CHECK(s.bin_id == 0);
    // Gain = A's children score minus A's parent score only (B nets zero).
    auto const        only_a = std::array{obvious_cut_node()};
    SplitOutput const a_alone =
        HistogramLevelSplitFinder::find(FrontierInput{only_a}, cfg);
    CHECK(s.gain == Catch::Approx(a_alone.gain));
}

TEST_CASE(
    "HistogramLevelSplitFinder: min_gain_to_split rejects sub-threshold summed gain",
    "[split][level][min_gain_to_split]")
{
    // Two identical parents, summed gain = 2.0. Threshold 3.0 rejects.
    auto const frontier_arr  = std::array{obvious_cut_node(), obvious_cut_node()};
    FrontierInput const span = frontier_arr;

    TreeConfig cfg{.min_child_hess    = 0.0F,
                   .min_gain_to_split = 3.0F,
                   .lambda_l2         = 1.0F,
                   .min_data_in_leaf  = 0};

    SplitOutput const s = HistogramLevelSplitFinder::find(span, cfg);

    CHECK_FALSE(s.valid);
    CHECK(s.gain == 0.0);
}

// INVARIANT: level-finder-skips-empty-slots
// A feature the tree's sample left out is an empty histogram slot on every
// frontier node. The level finder skips it on both its paths, the lane group
// and the scalar scan, the way the node finder does; reading it as a
// histogram with zero cuts walked past its storage.
TEST_CASE("HistogramLevelSplitFinder: a feature's empty slot is skipped, not read",
          "[split][level][colsample][invariant]")
{
    auto with_empty_first_slot = []
    {
        SplitInput node{.hists = {}, .rows = {}};
        node.hists.push_back(Histogram{});
        node.hists.push_back(obvious_cut_histogram());
        return node;
    };
    auto const frontier_arr =
        std::array{with_empty_first_slot(), with_empty_first_slot()};
    FrontierInput const span = frontier_arr;
    TreeConfig cfg{.min_child_hess = 0.0F, .lambda_l2 = 1.0F, .min_data_in_leaf = 0};

    SplitOutput const s    = HistogramLevelSplitFinder::find(span, cfg);
    auto const        full = std::array{obvious_cut_node(), obvious_cut_node()};
    SplitOutput const r    = HistogramLevelSplitFinder::find(FrontierInput{full}, cfg);
    REQUIRE(s.valid);
    CHECK(s.feature_id == feature_id_t{1});
    CHECK(s.bin_id == r.bin_id);
    CHECK(s.gain == r.gain);
}

TEST_CASE("HistogramLevelSplitFinder: empty frontier returns invalid",
          "[split][level][edge]")
{
    TreeConfig        cfg{.lambda_l2 = 1.0F, .min_data_in_leaf = 0};
    SplitOutput const s = HistogramLevelSplitFinder::find(FrontierInput{}, cfg);

    CHECK_FALSE(s.valid);
    CHECK(s.gain == 0.0);
}

TEST_CASE("HistogramLevelSplitFinder: degenerate prefix_size == 0 returns invalid",
          "[split][level][edge]")
{
    // n_bins=1 → prefix_size()=0; n_bins guard in the per-feature loop
    // makes this a no-op. No best is ever recorded.
    auto make_parent = []
    {
        Histogram h{1};
        h.add(0, 1.0, 1.0);
        return node_of(std::move(h));
    };

    auto const          frontier_arr = std::array{make_parent(), make_parent()};
    FrontierInput const span         = frontier_arr;

    TreeConfig        cfg{.lambda_l2 = 1.0F, .min_data_in_leaf = 0};
    SplitOutput const s = HistogramLevelSplitFinder::find(span, cfg);

    CHECK_FALSE(s.valid);
    CHECK(s.gain == 0.0);
}

TEST_CASE("gain and leaf math survive an empty node side at lambda_l2 = 0",
          "[split][empty-leaf]")
{
    // An oblivious level mints empty children structurally (the level's
    // shared split applies to a node whose rows all route one way), so
    // G = H = 0 reaches the leaf math; with lambda_l2 = 0 the denominator
    // is 0 and the quotient was 0/0. No evidence means 0, not NaN.
    CHECK(score(0.0, 0.0, 0.0) == 0.0);
    CHECK(score(0.0, 0.0, 0.0, 0.0) == 0.0);
    CHECK(bounded_leaf_weight(0.0, 0.0, 0.0, 0.0, -1e30, 1e30) == 0.0);

    // lambda_l1 cannot resurrect the quotient: an empty leaf's G = 0 lies
    // inside every soft-threshold band, so the numerator is 0 for any l1.
    CHECK(score(0.0, 0.0, 0.5, 0.0) == 0.0);
    CHECK(bounded_leaf_weight(0.0, 0.0, 0.5, 0.0, -1e30, 1e30) == 0.0);
    // A populated leaf whose hessians underflowed to zero (saturated
    // logloss rows) gets 0 rather than the old +-inf step.
    CHECK(bounded_leaf_weight(3.0, 0.0, 0.0, 0.0, -1e30, 1e30) == 0.0);

    // The guard is inert whenever the denominator is positive: identical
    // quotients, so lambda_l2 > 0 models cannot move (the hash gates hold).
    CHECK(score(3.0, 2.0, 1.0) == Catch::Approx((3.0 * 3.0) / 3.0));
    CHECK(bounded_leaf_weight(3.0, 2.0, 0.0, 1.0, -1e30, 1e30) == Catch::Approx(-1.0));
    // An empty side under a monotone bound still lands inside the bound.
    CHECK(bounded_leaf_weight(0.0, 0.0, 0.0, 0.0, 0.5, 2.0) == 0.5);
}

// INVARIANT: zero-parent-moves-no-level-split
// An oblivious level's shared split applies to every frontier node, so a
// node whose rows all routed one way leaves an empty child in the next
// frontier. That child contributes nothing to any candidate: its parent
// score and both children's scores are zero, so the level split chosen
// with it in the frontier is the split chosen without it, gain bit for bit;
// and a child that carries no histograms at all scans as that parent of
// zeros, wherever it sits in the frontier.
TEST_CASE("HistogramLevelSplitFinder: a parent of zeros moves no level split",
          "[split][level][edge]")
{
    std::mt19937 rng(2027);
    size_t       valid = 0;
    for (int trial = 0; trial < 200; ++trial)
    {
        std::vector<SplitInput> frontier = random_frontier(rng);
        TreeConfig const        cfg      = random_rule(rng);
        SplitOutput const       want = HistogramLevelSplitFinder::find(frontier, cfg);
        if (std::ranges::all_of(frontier,
                                [](SplitInput const &p) { return p.hists.empty(); }))
        {
            REQUIRE_FALSE(want.valid);
            continue;
        }
        std::vector<size_t> bins;
        for (Histogram const &h : populated_front(frontier).hists)
        {
            bins.push_back(h.size());
        }
        frontier.push_back(zero_parent(bins));
        REQUIRE(same_split(HistogramLevelSplitFinder::find(frontier, cfg), want));
        frontier.back().hists.clear();
        REQUIRE(same_split(HistogramLevelSplitFinder::find(frontier, cfg), want));
        frontier.insert(frontier.begin(), SplitInput{});
        REQUIRE(same_split(HistogramLevelSplitFinder::find(frontier, cfg), want));
        valid += want.valid ? 1 : 0;
    }
    CHECK(valid > 120);
}

// INVARIANT: lane-level-scan-matches-scalar-scan
TEST_CASE("HistogramLevelSplitFinder: lanes match the scalar level scan to the bit",
          "[split][level][edge]")
{
    std::mt19937 rng(2026);
    size_t       valid = 0;
    for (int trial = 0; trial < 300; ++trial)
    {
        std::vector<SplitInput> const frontier = random_frontier(rng);
        TreeConfig const              cfg      = random_rule(rng);
        SplitOutput const             want     = scalar_level_scan(frontier, cfg);
        SplitOutput const got = HistogramLevelSplitFinder::find(frontier, cfg);
        REQUIRE(same_split(got, want));
        valid += want.valid ? 1 : 0;
    }
    CHECK(valid > 200);
}

// INVARIANT: level-scan-by-feature-matches-lane-scan
// The level finder's scan by feature is find's path only on an x86-64 host
// without AVX2. find_by_feature runs it on every host, and over frontiers
// with empty parents and empty feature slots it returns the reference scan's
// split and find's, to the bit.
TEST_CASE("HistogramLevelSplitFinder: the scan by feature matches the lanes to the bit",
          "[split][level][edge]")
{
    std::mt19937 rng(1125);
    size_t       valid = 0;
    for (int trial = 0; trial < 300; ++trial)
    {
        std::vector<SplitInput> const frontier = random_frontier(rng);
        TreeConfig const              cfg      = random_rule(rng);
        SplitOutput const             got =
            HistogramLevelSplitFinder::find_by_feature(frontier, cfg);
        REQUIRE(same_split(got, scalar_level_scan(frontier, cfg)));
        REQUIRE(same_split(got, HistogramLevelSplitFinder::find(frontier, cfg)));
        valid += got.valid ? 1 : 0;
    }
    CHECK(valid > 200);
}
