#pragma once

#include "bonsai/config/tree_config.hpp"
#include "bonsai/histogram.hpp"
#include "bonsai/monotone.hpp"
#include "bonsai/row_view.hpp"
#include "bonsai/types.hpp"
#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <vector>

namespace bonsai
{

// Whether a row list is exactly [0, n_rows). Cardinality alone does not say
// so: a permutation and a with-replacement bootstrap both fill n slots.
inline bool rows_are_identity(std::span<row_id_t const> rows, size_t n_rows)
{
    return rows.size() == n_rows &&
           std::ranges::equal(
               rows, std::views::iota(row_id_t{0}, static_cast<row_id_t>(n_rows)));
}

// Node totals stay double: the device planes derive each right child as the
// parent total minus the left prefix, so a float total at the root reaches a
// four-row leaf 1e-4 off. "matches CPU across every histogram plane" pins it.
struct NodeTotals
{
    double sum_grad = 0.0;
    double sum_hess = 0.0;
};

// perf: At 168 bytes, its size unaligned, the row fill ran 8 to 9% slower than at
// 192 (2,097,152 x 128 on an EPYC 9575F at 12 threads). Aligned to 64 it is 192
// bytes, and the fit takes the time it takes at that size.
struct alignas(64) SplitInput
{
    NodeHistograms        hists;
    std::vector<row_id_t> rows;
    // What the fills may assume about `rows`. Root builders set it from the
    // caller's RowSelection; a child's rows are a strict subset, so the
    // default (no assumptions) is right for them.
    RowShape  shape = {};
    node_id_t id    = 0;
    // Leaf-value bounds inherited down the tree by monotone constraints.
    double lo = -std::numeric_limits<double>::infinity();
    double hi = std::numeric_limits<double>::infinity();
    // Features this node may split on under interaction constraints;
    // empty = all allowed. Indexed by feature id. The default member
    // initializers here keep SplitInput a designated-init aggregate.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<char> allowed = {};
    // Distinct features used on the path from the root to this node.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<feature_id_t> path = {};
    // Cached node totals + row count. A device-resident engine leaves
    // hists/rows empty and sets these as the node's only host statistics.
    NodeTotals sums      = {};
    size_t     row_count = 0;

    // Node-level totals: the cached sums when set, else from the first
    // populated histogram (every populated feature sums the same rows;
    // unselected features are zero-binned placeholders and are skipped).
    // The feature totals() reads for a node carved from `selected`, which
    // must not be empty: carve leaves unselected features empty, so it is
    // the lowest selected id (invariants: totals-fill-matches-full-fill).
    static feature_id_t totals_feature(std::span<feature_id_t const> selected)
    {
        assert(!selected.empty());
        return *std::ranges::min_element(selected);
    }
    NodeTotals totals() const
    {
        if (row_count > 0)
        {
            return sums;
        }
        for (auto const &h : hists)
        {
            if (h.size() != 0)
            {
                HistCell const t = h.totals();
                return {.sum_grad = t.sum_grad, .sum_hess = t.sum_hess};
            }
        }
        return {};
    }
};

// A split proposal. Only `valid` says the other fields mean anything: an
// invalid output carries zeroed defaults, not a split at bin 0.
struct SplitOutput
{
    double       gain         = 0.0;
    feature_id_t feature_id   = 0;
    bin_id_t     bin_id       = 0;
    bool         default_left = true;
    bool         valid        = false;
};

template <typename T>
concept NodeSplitFinder = requires(SplitInput const &input, TreeConfig const &config) {
    { T::find(input, config) } -> std::same_as<SplitOutput>;
};

// What the leaf plane needs on top of find: best-first growth has no frontier
// to spread across workers, so it drives the batched find instead of the
// serial one.
template <typename T>
concept ParallelNodeSplitFinder =
    NodeSplitFinder<T> &&
    requires(std::span<SplitInput const> nodes, TreeConfig const &config,
             std::span<SplitOutput> out) {
        { T::find_parallel(nodes, config, out) } -> std::same_as<void>;
    };

struct HistogramNodeSplitFinder
{
    static SplitOutput find(SplitInput const &input, TreeConfig const &config);
    static SplitOutput find_by_feature(SplitInput const &input,
                                       TreeConfig const &config);
    static void        find_parallel(std::span<SplitInput const> nodes,
                                     TreeConfig const &config, std::span<SplitOutput> out);
};

using FrontierInput = std::span<SplitInput const>;

template <typename T>
concept LevelSplitFinder = requires(FrontierInput frontier, TreeConfig const &config) {
    { T::find(frontier, config) } -> std::same_as<SplitOutput>;
};

// Finds the one cut an oblivious tree makes across its whole frontier.
//
// With no monotone constraint the gain is the sum over frontier nodes of the
// children's scores minus the parents', and `level_directions` is not read.
// With one, a candidate is scored on the leaf table the tree would hold if it
// stopped after this cut: its children are pooled along the chains
// `monotone_chains` gives, and the gain is the pooled children's score minus
// the pooled frontier's. A cut whose gain the final projection would take
// back therefore never wins on it. A feature is scored that way when it is
// constrained or an earlier level cut a constrained feature; every other
// feature keeps the unpooled arithmetic bit for bit, and past
// `k_scored_monotone_levels` constrained levels every feature does.
//
// Needs `frontier` in leaf order (level 0 the most significant bit, 0 the
// left child) and one direction (+1, -1, 0) per level cut so far, so
// `frontier.size() == 1 << level_directions.size()` under a constraint.
//
// Pinned by INVARIANT level-score-is-the-projected-objective.
struct HistogramLevelSplitFinder
{
    static SplitOutput find(FrontierInput frontier, TreeConfig const &config,
                            std::span<int const> level_directions = {});
    static SplitOutput find_by_feature(FrontierInput frontier, TreeConfig const &config,
                                       std::span<int const> level_directions = {});
};

// Soft-threshold on the gradient sum: XGBoost's L1 treatment.
// constexpr: callable from CUDA device code (clang treats constexpr as
// implicitly host+device), keeping one definition of the gain math.
constexpr double l1_thresholded(double g, double l1)
{
    if (g > l1)
    {
        return g - l1;
    }
    if (g < -l1)
    {
        return g + l1;
    }
    return 0.0;
}

// A zero denominator is an empty node side under lambda_l2 = 0 (an oblivious
// level mints empty children structurally): no evidence means 0, not 0/0.
constexpr double score(double g, double h, double lambda)
{
    double const d = h + lambda;
    return d > 0.0 ? (g * g) / d : 0.0;
}

// g and h are a fixed gradient/hessian pair, not interchangeable operands.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
constexpr double score(double g, double h, double l1, double l2)
{
    double const t = l1_thresholded(g, l1);
    double const d = h + l2;
    return d > 0.0 ? (t * t) / d : 0.0;
}

// Newton leaf weight for the given sums, clamped to the node's monotone
// bounds. The scalar overload exists because TreeConfig holds vectors and
// cannot cross to the device.
constexpr double bounded_leaf_weight(double g, double h, double l1, double l2,
                                     double lo, double hi)
{
    double const d = h + l2;
    double const w = d > 0.0 ? -l1_thresholded(g, l1) / d : 0.0;
    return std::clamp(w, lo, hi);
}

inline double bounded_leaf_weight(double g, double h, TreeConfig const &config,
                                  double lo, double hi)
{
    return bounded_leaf_weight(g, h, config.lambda_l1, config.lambda_l2, lo, hi);
}

// One leaf as a monotone chain weighs it: the L1-thresholded gradient sum and
// the hessian sum plus lambda_l2. Its Newton step is -grad / weight and its
// score grad^2 / weight, as `bounded_leaf_weight` and `score` have them.
struct ScoreLeaf
{
    double grad   = 0.0;
    double weight = 0.0;
};

// g and h are a fixed gradient/hessian pair, not interchangeable operands.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
constexpr ScoreLeaf score_leaf(double g, double h, double l1, double l2)
{
    return {.grad = l1_thresholded(g, l1), .weight = h + l2};
}

struct ChildTotals
{
    double gL, hL, gR, hR;
};

struct ChildLeaves
{
    ScoreLeaf left;
    ScoreLeaf right;
    bool      feasible = true;
};

// A cut that leaves either side under min_child_hess enters the node unsplit,
// half of it on each side and not `feasible`, so the node adds nothing to the
// level's gain unless pooling moves it (invariants:
// infeasible-node-scores-its-parent).
constexpr ChildLeaves child_leaves(ChildTotals const &s, double l1, double l2,
                                   double min_child_hess)
{
    if (s.hL < min_child_hess || s.hR < min_child_hess)
    {
        ScoreLeaf const whole = score_leaf(s.gL + s.gR, s.hL + s.hR, l1, l2);
        ScoreLeaf const half = {.grad = 0.5 * whole.grad, .weight = 0.5 * whole.weight};
        return {.left = half, .right = half, .feasible = false};
    }
    return {.left  = score_leaf(s.gL, s.hL, l1, l2),
            .right = score_leaf(s.gR, s.hR, l1, l2)};
}

// Pool-adjacent-violators, one leaf at a time. `stack[0, top)` holds the
// chain's blocks so far, values nondecreasing; the leaf joins as a new block
// and absorbs every block before it whose value is higher. Returns the new
// top. A leaf of no weight constrains nothing and is skipped. constexpr for
// the reason `score` is: the device level finder runs this arithmetic too.
constexpr uint32_t pool_leaf(ScoreLeaf *stack, uint32_t top, ScoreLeaf leaf)
{
    if (leaf.weight <= 0.0)
    {
        return top;
    }
    while (top > 0 &&
           stack[top - 1].grad * leaf.weight < leaf.grad * stack[top - 1].weight)
    {
        leaf.grad += stack[top - 1].grad;
        leaf.weight += stack[top - 1].weight;
        --top;
    }
    stack[top] = leaf;
    return top + 1;
}

// A block's leaves share the block's own Newton step, so it scores as one
// leaf of the summed statistics.
constexpr double pool_score(ScoreLeaf const *stack, uint32_t top)
{
    double total = 0.0;
    for (uint32_t k = 0; k < top; ++k)
    {
        total += stack[k].grad * stack[k].grad / stack[k].weight;
    }
    return total;
}

// The objective of the table `project_monotone` would leave, each chain
// pooled on a `stack` of chain_len leaves (INVARIANT
// pooled-chain-scores-the-projected-table).
template <typename LeafOf>
double chains_score(LeafChains const &chains, std::span<ScoreLeaf> stack,
                    LeafOf const &leaf_of)
{
    double total = 0.0;
    for (size_t c = 0; c < chains.size(); ++c)
    {
        uint32_t top = 0;
        for (uint32_t const leaf : chains[c])
        {
            top = pool_leaf(stack.data(), top, leaf_of(leaf));
        }
        total += pool_score(stack.data(), top);
    }
    return total;
}

// The chains one level cut grows while the frontier is walked in chain order.
// A constrained cut extends the frontier's chain, each node's children
// entering in the order the sign asks for; a free cut splits it in two, left
// children in `low` and right in `high`. `low` holds up to twice the
// frontier chain's length and `high` up to once. A cut no node can make
// leaves `any_feasible` false and has no gain to offer.
struct CutChains
{
    ScoreLeaf *low;
    ScoreLeaf *high;
    uint32_t   low_top      = 0;
    uint32_t   high_top     = 0;
    bool       any_feasible = false;

    constexpr void push(ChildLeaves const &children, int direction)
    {
        any_feasible = any_feasible || children.feasible;
        if (direction == 0)
        {
            low_top  = pool_leaf(low, low_top, children.left);
            high_top = pool_leaf(high, high_top, children.right);
            return;
        }
        bool const rising = direction > 0;
        low_top = pool_leaf(low, low_top, rising ? children.left : children.right);
        low_top = pool_leaf(low, low_top, rising ? children.right : children.left);
    }

    constexpr double finish()
    {
        double const total = pool_score(low, low_top) + pool_score(high, high_top);
        low_top            = 0;
        high_top           = 0;
        return total;
    }
};

// Per-feature monotone direction; features beyond the configured list are
// unconstrained.
inline int monotone_constraint_of(TreeConfig const &config, feature_id_t fid)
{
    return fid < config.monotone_constraints.size() ? config.monotone_constraints[fid]
                                                    : 0;
}

} // namespace bonsai
