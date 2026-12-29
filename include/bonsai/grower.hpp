#pragma once

#include "bonsai/config/tree_config.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/histogram.hpp"
#include "bonsai/objective_traits.hpp"
#include "bonsai/row_draw.hpp"
#include "bonsai/row_view.hpp"
#include "bonsai/split.hpp"
#include "bonsai/tree.hpp"
#include "bonsai/types.hpp"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace bonsai
{

// A tree level's worth of nodes handed to a HistogramEngine in one call.
using split_input_refs = std::span<std::reference_wrapper<SplitInput> const>;
// Each node's larger sibling, holding the parent's histograms, in node order.
using sibling_refs = std::span<std::reference_wrapper<NodeHistograms> const>;

using train_leaf_values = std::vector<float>;

// Output-buffer recycling: the booster hands the previous tree's per-row
// buffers back so the next grow reuses the allocation instead of the per-tree
// zero-init, 12.8GB of serial memset per 16M x 100 fit. Every element the
// fit's ROW LIST names is overwritten before any read: host stamping and
// route_unsampled cover that partition, and the device epilogue walks the
// same rows.
//
// A view names fewer rows than the plane has, and the booster's score update
// still walks the plane, because a repeated row id must not be advanced twice.
// So the slots a view omits are read. They are zero, and stay zero: the first
// grow of a fit resizes from empty and value-initializes all of them, and no
// writer ever names them afterwards, so `+= lr * 0` leaves the score at its
// init value. That is the contract; writing an out-of-view slot breaks it. The
// device pin is the resident view case in test_cuda_resident, the host pin is
// row-list-follows-the-fit, whose second fit matches a fresh one only because
// the omitted slots stayed at init. One home for both buffers, stated once.
struct RecycledOutputs
{
    train_leaf_values      values;
    std::vector<node_id_t> leaf_ids;

    void set(train_leaf_values v, std::vector<node_id_t> ids)
    {
        values   = std::move(v);
        leaf_ids = std::move(ids);
    }
};

struct LeafBounds
{
    double lo = -std::numeric_limits<double>::infinity();
    double hi = std::numeric_limits<double>::infinity();
};

template <typename TreeT> struct GrowResult
{
    TreeT             tree;
    train_leaf_values values;
    // Per train row: the leaf that produced values[r] (DenseTree node id or
    // ObliviousTree leaf-table index), so the booster can regroup rows by leaf.
    std::vector<node_id_t> leaf_ids;
    // Per DenseTree node id: the fence monotone constraints left that leaf;
    // renewal clamps into it (renewal-keeps-monotone). Empty for ObliviousTree.
    std::vector<LeafBounds> leaf_bounds;
};

// The one growth contract all three strategies satisfy. grow() returns the
// finished tree WITH per-row leaf values and leaf ids, so the booster never
// re-walks rows it just routed; a grower that only returned the tree would
// silently reintroduce the per-tree re-predict this shape deleted. Engines
// plug in below (HistogramEngine, and the GPU concepts beside it); the
// grower owns every per-node decision, the engine every per-row loop.
template <typename T>
concept TreeGrower = requires(T g, Dataset const &ds, floats_view grad,
                              floats_view hess, row_index_view row_indices) {
    typename T::Tree;
    requires Tree<typename T::Tree>;
    {
        g.grow(ds, grad, hess, row_indices)
    } -> std::same_as<GrowResult<typename T::Tree>>;
};

// Builds a node's per-feature histograms. begin_tree runs once per grow()
// call so stateful backends can stage per-tree data (the CUDA engine
// uploads gradients there); populate fills the split input's hists for the
// selected features and leaves zero-binned placeholders the finders skip.
//
// The concept can only check the two signatures; the CONTRACT it stands
// for is wider and enforced by the parity suite:
// populate must accumulate exactly the node's rows' (grad, hess) into the
// bins the Dataset's mappers define, cell sums summed in an order that is
// a pure function of configuration,
// missing values in the last bin, and hists[f] sized n_bins(f) for every
// selected f. A type satisfying the syntax while bending any of these
// trains silently wrong models; docs/guide/2-binning-and-histograms.md says
// what each clause is load-bearing for.
template <typename T>
concept HistogramEngine =
    requires(T b, Dataset const &ds, floats_view grad, floats_view hess,
             SplitInput &split_input, std::span<feature_id_t const> selected) {
        b.begin_tree(ds, grad, hess);
        b.populate(ds, grad, hess, split_input, selected);
    };

template <typename T>
concept LevelFillEngine =
    HistogramEngine<T> &&
    requires(T b, Dataset const &ds, floats_view grad, floats_view hess,
             split_input_refs nodes, std::span<feature_id_t const> selected) {
        b.populate_many(ds, grad, hess, nodes, selected);
    };

template <typename T>
concept LoneLevelEngine =
    LevelFillEngine<T> &&
    requires(T b, Dataset const &ds, floats_view grad, floats_view hess,
             split_input_refs nodes, std::span<feature_id_t const> selected,
             sibling_refs siblings) {
        b.populate_many(ds, grad, hess, nodes, selected, siblings);
    };

template <typename T>
concept TotalsEngine =
    HistogramEngine<T> &&
    requires(T b, Dataset const &ds, floats_view grad, floats_view hess,
             split_input_refs nodes, feature_id_t feature) {
        b.populate_totals(ds, grad, hess, nodes, feature);
    };

// What both GPU planes share: the tree's device finalize and the resident
// objective's arm, finalize and end; each plane adds its own growth calls.
// A step constrains on a plane, never on this concept alone, so a plane is
// taken whole or not at all.
template <typename T>
concept ResidentTreeEngine =
    HistogramEngine<T> &&
    requires(T b, std::span<float const> node_values, std::span<float> values,
             std::span<node_id_t>                      leaf_ids,
             std::span<typename T::ResidentNode const> res_nodes,
             std::span<float>                          scores_out) {
        typename T::LeafStamp;
        typename T::ResidentNode;
        b.finalize_tree(node_values, values, leaf_ids);
        { b.resident_armed() } -> std::convertible_to<bool>;
        { b.resident_finalize(res_nodes) } -> std::same_as<std::vector<float>>;
        b.resident_select(size_t{});
        b.resident_end(scores_out);
    };

// The GPU level plane: histograms and rows stay device-resident, so only
// decisions and counts cross the bus. begin_root opens the tree on the
// device or throws (device-oversized-tree-refuses-not-falls-back), so the
// step has no per-tree mode to carry.
template <typename T>
concept GPULevelEngine =
    ResidentTreeEngine<T> &&
    requires(T b, Dataset const &ds, TreeConfig const &config, floats_view grad,
             floats_view hess, SplitInput &root, std::span<feature_id_t const> selected,
             std::span<typename T::LeafStamp const>   stamps,
             std::span<typename T::PartitionOp const> pops,
             std::span<typename T::LevelOp const> lops, std::span<uint32_t> counts,
             std::span<SplitInput const> level, std::span<SplitOutput> out,
             std::span<NodeTotals> child_sums, std::span<float const> init_scores,
             std::span<int const>          level_directions,
             std::optional<RowDraw> const &draw) {
        typename T::LevelOp;
        typename T::PartitionOp;
        b.begin_root(ds, grad, hess, root, selected, draw);
        b.stamp_leaves(stamps);
        b.partition_level(ds, pops, counts);
        b.advance_level(ds, lops);
        b.advance_layout_only();
        b.find_splits_many(ds, config, level, out, child_sums);
        b.find_level_split(ds, config, level, out, child_sums, level_directions);
        {
            b.resident_begin(ds, DeviceMse{}, init_scores, 1.0F)
        } -> std::convertible_to<bool>;
    };

// The GPU leaf plane: best-first growth expands one leaf at a time, so the
// histograms live in a per-tree slot pool instead of the level plane's
// ping-pong. Same rule as begin_root: leaf_begin_root opens the tree on the
// device or throws.
template <typename T>
concept GPULeafEngine =
    ResidentTreeEngine<T> &&
    requires(T b, Dataset const &ds, TreeConfig const &config, floats_view grad,
             floats_view hess, SplitInput &root, std::span<feature_id_t const> selected,
             std::span<typename T::LeafStamp const> stamps,
             typename T::LeafPartOp const &part_op, std::span<SplitInput const> nodes,
             std::span<uint32_t const> slots, std::span<SplitOutput> out,
             std::span<NodeTotals> child_sums, std::span<float const> init_scores,
             std::optional<RowDraw> const &draw) {
        typename T::LeafPartOp;
        typename T::LeafRound;
        b.leaf_begin_root(ds, config, grad, hess, root, selected, draw);
        { b.leaf_split(ds, part_op) } -> std::convertible_to<typename T::LeafRound>;
        b.leaf_find(ds, config, nodes, slots, out, child_sums);
        b.leaf_stamp(stamps);
        {
            b.resident_begin_leaf(ds, config, DeviceMse{}, init_scores, 1.0F)
        } -> std::convertible_to<bool>;
    };

struct CpuHistogramEngine
{
    // Drops the tree's cached fill plan: the next tree redraws its features.
    void begin_tree(Dataset const &ds, floats_view grad, floats_view hess);
    // Fills one node the level plane's way: a level of one.
    void populate(Dataset const &ds, floats_view grad, floats_view hess,
                  SplitInput &split_input, std::span<feature_id_t const> selected);
    // The leaf plane's fused fill of one split's smaller child. `sibling` is
    // the larger child, holding the parent's histograms: the worker that fills
    // a feature subtracts it from the sibling in the same region. Returns
    // whether it did, so a caller the fused path declines still subtracts for
    // itself.
    bool populate_lone(Dataset const &ds, floats_view grad, floats_view hess,
                       SplitInput &split_input, std::span<feature_id_t const> selected,
                       NodeHistograms &sibling);
    // Level-batched fill: all of a level's nodes in one call, so row-wise
    // work units from many small nodes share one parallel section.
    // populate() is the one-node case.
    void populate_many(Dataset const &ds, floats_view grad, floats_view hess,
                       split_input_refs nodes, std::span<feature_id_t const> selected);
    // LoneLevelEngine's call: `siblings[i]` is node i's larger sibling holding
    // the parent's histograms, and the worker that finishes a feature run of
    // node i subtracts it there (invariants: level-fill-matches-lone-nodes).
    void populate_many(Dataset const &ds, floats_view grad, floats_view hess,
                       split_input_refs nodes, std::span<feature_id_t const> selected,
                       sibling_refs siblings);
    // The fill for children that become leaves: only `feature`, the one
    // SplitInput::totals() reads, is carved and filled; the other histograms
    // stay empty and must not be read (invariants: totals-fill-matches-full-fill).
    void populate_totals(Dataset const &ds, floats_view grad, floats_view hess,
                         split_input_refs nodes, feature_id_t feature);
    // populate_lone's form of the same: the smaller child's `feature` filled
    // with the lone fill's own row blocks and subtracted from `sibling`
    // (invariants: lone-totals-fill-matches-lone-fill).
    void populate_lone_totals(Dataset const &ds, floats_view grad, floats_view hess,
                              SplitInput                   &split_input,
                              std::span<feature_id_t const> selected,
                              NodeHistograms &sibling, feature_id_t feature);
};

static_assert(HistogramEngine<CpuHistogramEngine>);

// Device-resident objective seam, shared by every grower: forward to the
// engine when it offers one and report whether it armed. A compiled no-op
// returning false on engines without the seam (the CPU plane), keeping the
// booster generic.
template <typename EngineT>
bool engine_resident_begin(EngineT &engine, Dataset const &ds,
                           DeviceObjective objective, std::span<float const> scores,
                           float learning_rate)
{
    if constexpr (requires {
                      engine.resident_begin(ds, objective, scores, learning_rate);
                  })
    {
        return engine.resident_begin(ds, objective, scores, learning_rate);
    }
    else
    {
        return false;
    }
}

// The leaf plane's arming call: same seam, one more argument. Best-first
// growth sizes its histogram pool from the tree config, so the once-per-fit
// capacity test the resident mode needs cannot be decided without it.
template <typename EngineT>
bool engine_resident_begin_leaf(EngineT &engine, Dataset const &ds,
                                TreeConfig const &config, DeviceObjective objective,
                                std::span<float const> scores, float learning_rate)
{
    if constexpr (requires {
                      engine.resident_begin_leaf(ds, config, objective, scores,
                                                 learning_rate);
                  })
    {
        return engine.resident_begin_leaf(ds, config, objective, scores, learning_rate);
    }
    else
    {
        return false;
    }
}

template <typename EngineT>
void engine_resident_end(EngineT &engine, std::span<float> scores)
{
    if constexpr (ResidentTreeEngine<EngineT>)
    {
        engine.resident_end(scores);
    }
}

template <typename EngineT> void engine_resident_select(EngineT &engine, size_t target)
{
    if constexpr (ResidentTreeEngine<EngineT>)
    {
        engine.resident_select(target);
    }
}

template <typename EngineT>
void engine_resident_shrink(EngineT &engine, float factor, float anchor)
{
    if constexpr (requires { engine.resident_shrink(factor, anchor); })
    {
        engine.resident_shrink(factor, anchor);
    }
}

template <typename EngineT>
void engine_eval_shrink(EngineT &engine, float factor, float anchor)
{
    if constexpr (requires { engine.eval_shrink(factor, anchor); })
    {
        engine.eval_shrink(factor, anchor);
    }
}

// The validation-plane shims, same collapse: a host engine has no eval plane,
// so eval_begin answers false and the booster keeps the host walk.
template <typename EngineT>
bool engine_eval_begin(EngineT &engine, Dataset const &valid, DeviceObjective objective,
                       std::span<float const> scores)
{
    if constexpr (requires { engine.eval_begin(valid, objective, scores); })
    {
        return engine.eval_begin(valid, objective, scores);
    }
    else
    {
        return false;
    }
}

template <typename EngineT> void engine_eval_select(EngineT &engine, size_t target)
{
    if constexpr (requires { engine.eval_select(target); })
    {
        engine.eval_select(target);
    }
}

// The grower's device state, one home for all three growers: the engine and
// the two arming flags the resident-objective and validation seams set. The
// flags answer "did the device accept this fit", so grow() can skip the
// host-side per-row output the resident finalize replaces, and the booster
// can route the eval walk. begin() and begin_leaf() differ only in that
// best-first growth sizes its histogram pool from the tree config, a
// capacity decided once per fit; a CPU engine compiles both to `false`
// through the engine_* shims above. eval_armed() gates the host's
// eval_accumulate, which flattens either tree shape through the
// resident_node_table overload for it.
template <typename EngineT> class DeviceSeam
{
  public:
    EngineT &engine()
    {
        return engine_;
    }

    bool begin(Dataset const &ds, DeviceObjective objective,
               std::span<float const> scores, float learning_rate)
    {
        resident_ =
            engine_resident_begin(engine_, ds, objective, scores, learning_rate);
        return resident_;
    }

    bool begin_leaf(Dataset const &ds, TreeConfig const &config,
                    DeviceObjective objective, std::span<float const> scores,
                    float learning_rate)
    {
        resident_ = engine_resident_begin_leaf(engine_, ds, config, objective, scores,
                                               learning_rate);
        return resident_;
    }

    void end(std::span<float> scores)
    {
        engine_resident_end(engine_, scores);
        resident_ = false;
    }

    void select(size_t target)
    {
        engine_resident_select(engine_, target);
    }

    void shrink(float factor, float anchor)
    {
        engine_resident_shrink(engine_, factor, anchor);
    }

    void eval_shrink(float factor, float anchor)
    {
        engine_eval_shrink(engine_, factor, anchor);
    }

    bool armed() const
    {
        return resident_;
    }

    bool eval_begin(Dataset const &valid, DeviceObjective objective,
                    std::span<float const> scores)
    {
        eval_ = engine_eval_begin(engine_, valid, objective, scores);
        return eval_;
    }

    void eval_select(size_t target)
    {
        engine_eval_select(engine_, target);
    }

    bool eval_armed() const
    {
        return eval_;
    }

  private:
    EngineT engine_;
    bool    resident_ = false;
    bool    eval_     = false;
};

// What the three growers share: the tree config, the feature sampler's rng,
// the device seam, and the recycled outputs, with the seam forwarded under
// the names Booster calls. A grower adds its grow loop and its eval flatten
// (see DeviceSeam); the leafwise grower arms through begin_leaf instead.
template <HistogramEngine EngineT> class GrowerHost
{
  public:
    using Engine = EngineT;

    void recycle(train_leaf_values values, std::vector<node_id_t> leaf_ids)
    {
        recycled_.set(std::move(values), std::move(leaf_ids));
    }

    bool resident_begin(Dataset const &ds, DeviceObjective objective,
                        std::span<float const> scores, float learning_rate)
    {
        return seam_.begin(ds, objective, scores, learning_rate);
    }
    void resident_end(std::span<float> scores)
    {
        seam_.end(scores);
    }
    void resident_select(size_t target)
    {
        seam_.select(target);
    }
    void resident_shrink(float factor, float anchor)
    {
        seam_.shrink(factor, anchor);
    }
    void eval_shrink(float factor, float anchor)
    {
        seam_.eval_shrink(factor, anchor);
    }
    bool resident() const
    {
        return seam_.armed();
    }
    bool eval_begin(Dataset const &valid, DeviceObjective objective,
                    std::span<float const> scores)
    {
        return seam_.eval_begin(valid, objective, scores);
    }
    void eval_select(size_t target)
    {
        seam_.eval_select(target);
    }
    template <typename Tree>
    bool eval_accumulate(Tree const &tree, Dataset const &valid, float lr,
                         std::span<float> scores_out, std::optional<float> &loss);
    void seed_feature_sample(uint32_t random_seed)
    {
        std::seed_seq seq{random_seed, config_.feature_seed};
        feature_rng_.seed(seq);
    }

  protected:
    explicit GrowerHost(TreeConfig const &cfg)
        : config_(cfg), feature_rng_(cfg.feature_seed)
    {
    }
    TreeConfig const &config() const
    {
        return config_;
    }
    DeviceSeam<EngineT> &seam()
    {
        return seam_;
    }
    RecycledOutputs begin_grow(Dataset const &ds)
    {
        RecycledOutputs buffers = std::move(recycled_);
        if (!seam_.armed())
        {
            buffers.values.resize(ds.plane_n_rows(), 0.0F);
            buffers.leaf_ids.resize(ds.plane_n_rows(), 0);
        }
        return buffers;
    }
    std::vector<feature_id_t> feature_sample(size_t n_features)
    {
        std::vector<feature_id_t> all(n_features);
        std::iota(all.begin(), all.end(), feature_id_t{0});
        float const fraction = config_.feature_fraction;
        if (fraction >= 1.0F || n_features <= 1)
        {
            return all;
        }
        auto const k = std::max<size_t>(
            1,
            static_cast<size_t>(std::ceil(fraction * static_cast<float>(n_features))));
        std::vector<feature_id_t> selected;
        selected.reserve(k);
        std::sample(all.begin(), all.end(), std::back_inserter(selected), k,
                    feature_rng_);
        return selected;
    }

  private:
    TreeConfig          config_;
    std::mt19937        feature_rng_;
    DeviceSeam<EngineT> seam_;
    RecycledOutputs     recycled_;
};

template <HistogramEngine EngineT   = CpuHistogramEngine,
          NodeSplitFinder SplitterT = HistogramNodeSplitFinder>
class DepthwiseGrower : public GrowerHost<EngineT>
{
  public:
    using Host = GrowerHost<EngineT>;
    using Tree = DenseTree;
    explicit DepthwiseGrower(TreeConfig const &cfg);
    GrowResult<Tree> grow(Dataset const &ds, floats_view grad, floats_view hess,
                          RowSelection selection = {});

  private:
    using Host::begin_grow, Host::config, Host::feature_sample, Host::seam;
    std::vector<std::vector<feature_id_t>> interaction_groups_;
};

template <HistogramEngine  EngineT   = CpuHistogramEngine,
          LevelSplitFinder SplitterT = HistogramLevelSplitFinder>
class ObliviousGrower : public GrowerHost<EngineT>
{
  public:
    using Host = GrowerHost<EngineT>;
    using Tree = ObliviousTree;
    explicit ObliviousGrower(TreeConfig const &cfg);
    GrowResult<Tree> grow(Dataset const &ds, floats_view grad, floats_view hess,
                          RowSelection selection = {});

  private:
    using Host::begin_grow, Host::config, Host::feature_sample, Host::seam;
};

template <HistogramEngine         EngineT   = CpuHistogramEngine,
          ParallelNodeSplitFinder SplitterT = HistogramNodeSplitFinder>
class LeafwiseGrower : public GrowerHost<EngineT>
{
  public:
    using Host = GrowerHost<EngineT>;
    using Tree = DenseTree;
    explicit LeafwiseGrower(TreeConfig const &cfg);
    GrowResult<Tree> grow(Dataset const &ds, floats_view grad, floats_view hess,
                          RowSelection selection = {});
    bool             resident_begin(Dataset const &ds, DeviceObjective objective,
                                    std::span<float const> scores, float learning_rate)
    {
        return seam().begin_leaf(ds, config(), objective, scores, learning_rate);
    }
    // The plane a budget that cannot bind is grown on: the level plane while
    // one node's arena is under the pinned threshold, else this one
    // (invariants: leaf-plane-hands-small-arenas-to-the-level-plane).
    static bool   on_level_plane(Dataset const &ds);
    static size_t node_arena_bytes(Dataset const &ds);

  private:
    using Host::begin_grow, Host::config, Host::feature_sample, Host::seam;
    GrowResult<Tree> grow_leaves(Dataset const &ds, floats_view grad, floats_view hess,
                                 RowSelection selection);
    std::vector<std::vector<feature_id_t>>  interaction_groups_;
    std::optional<DepthwiseGrower<EngineT>> level_plane_;
    bool                                    level_plane_noted_ = false;
};

} // namespace bonsai
