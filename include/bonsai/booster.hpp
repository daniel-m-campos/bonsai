#pragma once

#include "bonsai/config/booster_config.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/detail/bin_walk.hpp"
#include "bonsai/detail/ensemble_ops.hpp"
#include "bonsai/detail/perf.hpp"
#include "bonsai/grower.hpp"
#include "bonsai/model_shrink.hpp"
#include "bonsai/monotone.hpp"
#include "bonsai/objective.hpp"
#include "bonsai/objective_traits.hpp"
#include "bonsai/parallel.hpp"
#include "bonsai/sampler.hpp"
#include "bonsai/shap.hpp"
#include "bonsai/types.hpp"
#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <mdspan>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bonsai
{

// How to score a feature's contribution across the ensemble:
//   split: number of times the feature is chosen for a split
//   gain:  total loss reduction from those splits (usually what you want)
// What a device predict plan needs from a booster: the dense ensemble to pack
// in bin space, the scale and base every prediction applies to the packed
// sum, and the mutation epoch that says when a cached plan is stale.
//
// The lifetime contract is the reason keep_alive exists: `trees` is valid
// while this struct is alive, not until the booster mutates. A dense booster
// lends a view of its own ensemble and leaves keep_alive null; an oblivious
// one attaches its epoch-cached dense equivalent, which nothing else owns.
// Safe because both device packers copy and upload at pack time and retain
// nothing, so ownership only has to outlive the pack call. Dropping
// keep_alive segfaults the levelwise arm; the booster-destruction test in
// test_booster.cpp pins it.
struct DevicePlanInput
{
    std::span<DenseTree const>                    trees;
    float                                         learning_rate = 0.0F;
    float                                         init_score    = 0.0F;
    uint64_t                                      epoch         = 0;
    std::shared_ptr<std::vector<DenseTree> const> keep_alive;
};

[[noreturn]] inline void refuse_per_class_probabilities()
{
    throw std::logic_error("predict_proba: per-class probabilities are only "
                           "available for the multiclass (softmax) objective; "
                           "width-1 objectives expose P via predict()");
}

// The prediction and introspection surface of a trained model: what a holder
// that never trains (the Python Model) depends on. Training lives on
// ITrainableBooster below, so a predict-side client is not coupled to the
// seven-method early-stopping seam only the CLI pipeline drives.
class IBooster
{
  public:
    virtual ~IBooster() = default;

    virtual float eval(features_view X, floats_view labels) const = 0;
    // --- prediction
    void predict(features_view X, floats_out y_hat) const
    {
        predict_at(X, y_hat, 0);
    }
    virtual size_t n_iters() const = 0;

    // Trees in the ensemble, which is n_iters() only for width-1 objectives:
    // multiclass grows one tree per class per round. Per-tree outputs must be
    // sized from this, never from n_iters().
    virtual size_t n_trees() const = 0;

    // Per-feature importance summed over all trees, sized max feature id + 1
    // (callers pad to the full feature count).
    // --- introspection
    virtual std::vector<double> feature_importance(ImportanceType type) const = 0;

    // Predict using only the first n_trees trees (0 = all).
    virtual void predict_at(features_view X, floats_out y_hat,
                            size_t n_trees) const = 0;

    // Per-iteration predictions in one pass: out is n_iters() * n_rows,
    // row-major by iteration (out[k*n_rows + i] = prediction of row i using
    // the first k+1 trees).
    virtual void predict_staged(features_view X, floats_out out) const = 0;

    // Per-class probabilities: out is n_rows * score_width(), row-major. Only
    // the multiclass (softmax) booster implements it, a row-wise softmax of
    // the class logits. Width-1 objectives expose P(class 1) via predict(),
    // so the default throws.
    virtual void predict_proba(features_view /*X*/, std::span<double> /*out*/) const
    {
        refuse_per_class_probabilities();
    }

    // Per-row, per-tree leaf indices (DenseTree node ids / ObliviousTree
    // table indices): out is n_rows * n_trees(), row-major by row. Trees are
    // stored round-major, so multiclass column t holds round t / n_classes,
    // class t % n_classes.
    virtual void predict_leaf(features_view X, std::span<node_id_t> out) const = 0;

    // Human-readable dump of every tree (feature names optional).
    virtual std::string dump(std::span<std::string const> feature_names) const = 0;

    // TreeSHAP contributions: out is n_rows * (n_features + 1), row-major,
    // last column = bias, one slice per class for multiclass. Exact by
    // shap-additivity-exact; throws under gain-and-cover-stamped-at-grow.
    virtual void pred_contribs(features_view X, std::span<double> out,
                               size_t n_features) const = 0;

    // --- prediction over a Dataset the caller already binned
    // Each of these is bit-identical to its raw twin above at a quarter the
    // bytes (binned-walk-bit-identical-to-raw-walk). The Dataset must carry
    // the cuts the model was grown on; other mappers route to other leaves.
    virtual void predict_at_binned(Dataset const &bins, floats_out scores,
                                   size_t n_trees) const = 0;

    virtual void predict_staged_binned(Dataset const &bins, floats_out out) const = 0;

    virtual void predict_leaf_binned(Dataset const       &bins,
                                     std::span<node_id_t> out) const = 0;

    virtual void predict_proba_binned(Dataset const & /*bins*/,
                                      std::span<double> /*out*/) const
    {
        refuse_per_class_probabilities();
    }

    virtual void pred_contribs_binned(Dataset const &bins, std::span<double> out,
                                      size_t n_features) const = 0;

    // --- the device predict seam
    // Everything a device predict plan packs for one output, in one call so
    // the ensemble is read once: a width-1 model answers output 0 and a
    // K-target model answers each of its K columns with that column's trees
    // and base score, so the device walks it as K width-1 plans (pins: "a
    // K-target model hands the device one plan per target"). An empty
    // `trees` declines. `trees` is valid for as long as the returned value
    // is, never longer.
    virtual DevicePlanInput device_plan_input(size_t /*output*/) const
    {
        return {};
    }

    // False when a walk cut at n_rounds (0 = all) must take the host: a
    // shrunk model cut short rescales its rounds, and a plan holds one scale.
    virtual bool device_plan_available(size_t n_rounds) const = 0;

    // Rows per prediction: 1 for width-1 objectives, n_classes for softmax.
    // On the base interface because both clients size buffers from it.
    virtual size_t score_width() const
    {
        return 1;
    }

    // Values predict() writes per row: 1, or the target count of a
    // multi-target regression (a multiclass predict() is one class id).
    virtual size_t prediction_width() const
    {
        return 1;
    }
};

// What training adds to a model: the boosting step plus the early-stopping
// seam. The seam's caller maintains a raw-score matrix of n_rows x
// score_width(), row-major, and these advance it a round at a time so early
// stopping never re-predicts the whole ensemble; the binned overload routes
// the same rows at a quarter the bytes. One client drives this interface,
// the CLI pipeline; the Python module holds the base and trains through it.
class ITrainableBooster : public IBooster
{
  public:
    virtual void begin_fit(Dataset const &train) = 0;

    virtual void update_one_iter(Dataset const &train) = 0;

    virtual void seed_validation_scores(features_view X, std::span<float> out,
                                        size_t n_rounds) const = 0;

    virtual void accumulate_last_round(features_view X, floats_out scores) const = 0;

    virtual void accumulate_last_round_binned(Dataset const &bins,
                                              floats_out     scores) const = 0;

    virtual float validation_loss(std::span<float const> scores,
                                  floats_view            labels) const = 0;

    // Device validation seam. begin_resident_validation arms the grower's eval
    // plane with the binned validation rows and the seeded scores; false keeps
    // the host walk. accumulate_last_round_resident walks the newest tree on
    // that plane; false means the plane declined and the caller must run the
    // host walk for this round. When the objective has a device loss, the
    // round's loss comes back through `loss` and the scores stay on the
    // device; otherwise the updated scores come back through `scores` for the
    // host loss pass.
    virtual bool begin_resident_validation(Dataset const & /*bins*/,
                                           std::span<float const> /*seed*/)
    {
        return false;
    }

    virtual bool accumulate_last_round_resident(Dataset const & /*bins*/,
                                                floats_out /*scores*/,
                                                std::optional<float> & /*loss*/)
    {
        return false;
    }

    // Drop the trees beyond the first n_rounds rounds (keep the best
    // iteration's model); a round is score_width() trees.
    virtual void truncate(size_t n_rounds) = 0;

    // Closes a fit, after any truncation: a shrunk model leaves it as a
    // plain sum of its trees (ModelShrink).
    virtual void end_fit() = 0;
};

// The trees a model answers queries from, K outputs wide. trees_ is flat and
// round-major: the tree for output k of round r sits at index r * K + k, so a
// query that reads the ensemble (leaf ids, importance, SHAP, the dump, the
// early-stopping accumulation of the newest round) is answered here once
// for any K, and K = 1 is the single-output model. A booster derives from
// this and owns the round: how gradients are formed, which tree grows, how
// the scores advance.
template <TreeGrower Gr, Sampler Sa> class Ensemble : public ITrainableBooster
{
  public:
    using grower_type  = Gr;
    using sampler_type = Sa;
    using tree_type    = typename Gr::Tree;

    size_t n_iters() const override
    {
        return trees_.read().size() / n_outputs_;
    }

    size_t n_trees() const override
    {
        return trees_.read().size();
    }

    size_t n_outputs() const
    {
        return n_outputs_;
    }

    std::vector<tree_type> const &trees() const
    {
        return trees_.read();
    }

    std::vector<double> feature_importance(ImportanceType type) const override
    {
        std::vector<double> out;
        for (auto const &tree : trees_.read())
        {
            detail::accumulate_importance(tree, type, out);
        }
        return out;
    }

    void predict_leaf(features_view X, std::span<node_id_t> out) const override
    {
        detail::predict_leaf_over(trees_.read(), X, out);
    }

    void predict_leaf_binned(Dataset const       &bins,
                             std::span<node_id_t> out) const override
    {
        detail::predict_leaf_over_binned(trees_.read(), bins, out);
    }

    std::string dump(std::span<std::string const> feature_names) const override
    {
        std::string out;
        auto const &trees = trees_.read();
        for (size_t t = 0; t < trees.size(); ++t)
        {
            out += "tree " + std::to_string(t / n_outputs_);
            if (n_outputs_ > 1)
            {
                out += " class " + std::to_string(t % n_outputs_);
            }
            out += ":\n";
            detail::dump_tree(trees[t], feature_names, out);
        }
        return out;
    }

    // TreeSHAP per output: out is (n_rows x K x (n_features + 1)), row-major,
    // so output k's contributions for row i start at (i * K + k) *
    // (n_features + 1) and each slice sums to that output's raw score.
    void pred_contribs(features_view X, std::span<double> out,
                       size_t n_features) const override
    {
        detail::with_dense_trees(dense_, trees_, [&](auto const &trees)
                                 { contribs_over(trees, X, out, n_features); });
    }

    void pred_contribs_binned(Dataset const &bins, std::span<double> out,
                              size_t n_features) const override
    {
        detail::with_dense_trees(
            dense_, trees_, [&](auto const &trees)
            { contribs_over_binned(trees, bins, out, n_features); });
    }

    // Row-major over outputs: each row's features are read once for the K
    // trees of the newest round instead of K passes over X.
    void accumulate_last_round(features_view X, floats_out scores) const override
    {
        auto const &trees = trees_.read();
        assert(trees.size() >= n_outputs_);
        assert(X.extent(0) * n_outputs_ == scores.size());
        size_t const first = trees.size() - n_outputs_;
        shrink_validation(scores);
        float const lr = round_rate(n_iters());
        parallel::for_each_index(X.extent(0),
                                 [&](size_t i)
                                 {
                                     for (size_t k = 0; k < n_outputs_; ++k)
                                     {
                                         scores[(i * n_outputs_) + k] +=
                                             lr * trees[first + k].value_for(
                                                      X, static_cast<row_id_t>(i));
                                     }
                                 });
    }

    void accumulate_last_round_binned(Dataset const &bins,
                                      floats_out     scores) const override
    {
        auto const &trees = trees_.read();
        assert(trees.size() >= n_outputs_);
        assert(bins.view_n_rows() * n_outputs_ == scores.size());
        assert(!bins.mirror().bins().empty());
        size_t const first = trees.size() - n_outputs_;
        shrink_validation(scores);
        float const lr = round_rate(n_iters());
        auto const  sb = detail::tree_split_bins(std::span{trees}.subspan(first), bins);
        auto const &m  = bins.mirror();
        auto const  rm = m.bins();
        RowIndex const rows{bins.row_view()};
        parallel::for_each_index(
            rows.size(),
            [&](size_t i)
            {
                row_id_t const r      = rows[i];
                auto const     bin_of = [&](size_t f) { return rm[m.index(r, f)]; };
                for (size_t k = 0; k < n_outputs_; ++k)
                {
                    scores[(i * n_outputs_) + k] +=
                        lr * detail::value_binned(trees[first + k], sb[k], bin_of);
                }
            });
    }

    void truncate(size_t n_rounds) override
    {
        size_t const keep = n_rounds * n_outputs_;
        if (keep < trees_.read().size())
        {
            auto &trees = trees_.mutate();
            trees.erase(trees.begin() + static_cast<std::ptrdiff_t>(keep), trees.end());
        }
        shrink_.truncate(n_rounds);
    }

    void end_fit() override
    {
        scale_stored_model(shrink_.end_fit(n_iters()));
    }

    bool device_plan_available(size_t n_rounds) const override
    {
        return shrink_.empty() || n_rounds == 0 || n_rounds >= n_iters();
    }

    ModelShrink const &model_shrink() const
    {
        return shrink_;
    }

    void load_model_shrink(std::vector<double> kept, double base)
    {
        bool const sound =
            kept.size() == n_iters() && base > 0.0 && base <= 1.0 &&
            std::ranges::is_sorted(kept, std::greater{}) &&
            std::ranges::all_of(kept, [](double product)
                                { return product > 0.0 && product <= 1.0; });
        if (!sound)
        {
            throw std::invalid_argument(
                "model_shrink record disagrees with the model's rounds");
        }
        shrink_.load(std::move(kept), base);
    }

  protected:
    Ensemble(Config const &config, size_t n_outputs)
        : config_(config.booster_config), n_outputs_(n_outputs),
          grower_(config.tree_config), sampler_(config),
          rng_(config.booster_config.random_seed), shrink_(config.booster_config)
    {
        grower_.seed_feature_sample(config.booster_config.random_seed);
    }

    BoosterConfig const &config() const
    {
        return config_;
    }
    grower_type &grower()
    {
        return grower_;
    }
    std::mt19937 &rng()
    {
        return rng_;
    }
    std::vector<float> &grad()
    {
        return grad_;
    }
    std::vector<float> &hess()
    {
        return hess_;
    }
    std::vector<tree_type> &mutable_trees()
    {
        return trees_.mutate();
    }
    uint64_t epoch() const
    {
        return trees_.epoch();
    }
    std::shared_ptr<std::vector<DenseTree> const> dense_trees() const
    {
        return dense_.get(trees_.epoch(),
                          [&] { return detail::densify(trees_.read()); });
    }

    // Output k's base score; a model loaded without one starts at zero.
    float init_score_at(size_t k) const
    {
        return init_scores_.empty() ? 0.0F : init_scores_[k];
    }

    // The model of the first n_rounds rounds is base_score plus round_rate
    // times their stored sum; unshrunk, both products are by exactly 1.
    float round_rate(size_t n_rounds) const
    {
        return static_cast<float>(static_cast<double>(config_.learning_rate) *
                                  shrink_.model_scale(n_rounds));
    }

    float base_score(size_t k, size_t n_rounds) const
    {
        double const scale =
            shrink_.shrink_init() ? shrink_.model_scale(n_rounds) : 1.0;
        return static_cast<float>(static_cast<double>(init_score_at(k)) * scale);
    }

    void raw_to_scores(floats_out scores, size_t n_rounds) const
    {
        float const lr   = round_rate(n_rounds);
        float const init = base_score(0, n_rounds);
        for (float &score : scores)
        {
            score = init + (score * lr);
        }
    }

    // Opens the next tree's round: its shrinkage lands on the training
    // scores before gradients, wherever the scores currently live.
    void open_round_on(std::span<float> scores, bool on_device)
    {
        float const factor = shrink_.open_round(n_iters());
        if (factor == 1.0F)
        {
            return;
        }
        detail::Phase<&detail::FitProfiler::shrink_s> phase;
        if (!on_device)
        {
            shrink_block(scores, factor);
            return;
        }
        for (size_t k = 0; k < n_outputs_; ++k)
        {
            grower_.resident_select(k);
            grower_.resident_shrink(factor, shrink_anchor(k));
        }
    }

    void shrink_device_validation(size_t k)
    {
        if (float const factor = last_round_factor(); factor != 1.0F)
        {
            grower_.eval_shrink(factor, shrink_anchor(k));
        }
    }

    // The one way a grown tree joins the model (ModelShrink).
    void push_tree(tree_type tree)
    {
        if (!shrink_.empty())
        {
            size_t const round = n_iters();
            scale_stored_model(shrink_.scale_base(round));
            tree.scale_leaves(shrink_.stored_scale(round));
        }
        trees_.mutate().push_back(std::move(tree));
    }

    std::vector<float> const &init_scores_per_output() const
    {
        return init_scores_;
    }
    void set_init_scores(std::vector<float> per_output)
    {
        if (!per_output.empty() && per_output.size() != n_outputs_)
        {
            throw std::invalid_argument(
                "init_scores length disagrees with the ensemble's output count");
        }
        init_scores_ = std::move(per_output);
    }

    RowSelection select_rows(Dataset const &train)
    {
        size_t const n_selected = refill_row_indices(train);
        return {{row_indices_.data(), n_selected}, selection_shape(train, n_selected)};
    }

    // The fit visits every plane row, so a draw's position is the row, and
    // BONSAI_HOST_SAMPLE is unset.
    static bool device_draw_open(Dataset const &train)
    {
        bool const host_forced = std::getenv("BONSAI_HOST_SAMPLE") != nullptr;
        return !host_forced && train.row_view().is_identity();
    }

    static bool resident_rows_open(Dataset const &train)
    {
        return !sampler_traits<sampler_type>::reads_gradients ||
               device_draw_open(train);
    }

    // The selection of a round the device runs whole: the sampler's draw when
    // device_draw_open, else what select_rows returns. Under a RowDraw the two
    // name the same rows, so BONSAI_HOST_SAMPLE is a same-process A/B there.
    RowSelection select_resident_rows(Dataset const &train)
    {
        if constexpr (requires { sampler_.draw(n_iters()); })
        {
            if (auto const draw = sampler_.draw(n_iters());
                draw && device_draw_open(train))
            {
                return RowSelection::of(*draw);
            }
        }
        return select_rows(train);
    }

  private:
    float shrink_anchor(size_t k) const
    {
        return shrink_.anchor(init_score_at(k));
    }

    float last_round_factor() const
    {
        return shrink_.empty() ? 1.0F : shrink_.factor(n_iters() - 1);
    }

    void shrink_validation(std::span<float> scores) const
    {
        if (float const factor = last_round_factor(); factor != 1.0F)
        {
            shrink_block(scores, factor);
        }
    }

    void shrink_block(std::span<float> scores, float factor) const
    {
        parallel::for_each_index(scores.size() / n_outputs_,
                                 [&](size_t i)
                                 {
                                     for (size_t k = 0; k < n_outputs_; ++k)
                                     {
                                         float const anchor = shrink_anchor(k);
                                         float &score = scores[(i * n_outputs_) + k];
                                         score = anchor + (factor * (score - anchor));
                                     }
                                 });
    }

    void scale_stored_model(double scale)
    {
        if (scale == 1.0)
        {
            return;
        }
        for (auto &tree : trees_.mutate())
        {
            tree.scale_leaves(scale);
        }
        if (shrink_.shrink_init())
        {
            for (float &init : init_scores_)
            {
                init = static_cast<float>(static_cast<double>(init) * scale);
            }
        }
    }

    // Fills row_indices_ for this tree from the Dataset's row view, which is
    // every row of the plane unless the caller subset it. AllRowsSampler is
    // deterministic, so once row_indices_ holds this fit's rows (known by its
    // minted token, pinned by row-list-follows-the-fit) the per-tree refill,
    // a measurable membw cost at scale, is skipped; the content is
    // byte-identical to materializing every tree, so the model is unchanged.
    // Other samplers draw fresh indices each tree out of the same list.
    size_t refill_row_indices(Dataset const &train)
    {
        RowView const &view     = train.row_view();
        bool const     same_fit = rows_fit_ == train.fit_identity();
        rows_fit_               = train.fit_identity();
        if constexpr (sampler_traits<sampler_type>::copies_view_verbatim)
        {
            if (!same_fit)
            {
                view.materialize_into(row_indices_);
            }
            return row_indices_.size();
        }
        else
        {
            if (!same_fit)
            {
                view.materialize_into(candidates_);
                row_indices_.resize(view.size());
            }
            return sampler_.sample(grad_, hess_, rng_, n_iters(), candidates_,
                                   row_indices_);
        }
    }

    // What the fills may assume about this tree's row list. Constant time
    // when the sampler copied the view verbatim; a drawing sampler builds its
    // own list, so its shape is derived behind the view's veto.
    RowShape selection_shape(Dataset const &train, size_t n_selected) const
    {
        RowView const &view = train.row_view();
        if constexpr (sampler_traits<sampler_type>::copies_view_verbatim)
        {
            return {.identity = view.is_identity(), .runs = view.runs()};
        }
        else
        {
            return {.identity = view.is_identity() && n_selected == view.size() &&
                                rows_are_identity({row_indices_.data(), n_selected},
                                                  view.size()),
                    .runs = {}};
        }
    }

    // The shape both contribs paths share; `into(t, row, phi)` is the only
    // difference between them.
    template <typename Trees, typename Into>
    void contribs_impl(Trees const &trees, size_t n, std::span<double> out,
                       size_t n_features, Into const &into) const
    {
        size_t const cols = n_features + 1;
        assert(out.size() == n * n_outputs_ * cols);
        float const lr = round_rate(n_iters());
        parallel::for_each_index(
            n,
            [&](size_t i)
            {
                for (size_t k = 0; k < n_outputs_; ++k)
                {
                    std::span<double> const phi =
                        out.subspan(((i * n_outputs_) + k) * cols, cols);
                    std::ranges::fill(phi, 0.0);
                    for (size_t t = k; t < trees.size(); t += n_outputs_)
                    {
                        into(t, static_cast<row_id_t>(i), phi);
                    }
                    for (double &v : phi)
                    {
                        v *= lr;
                    }
                    phi[n_features] += base_score(k, n_iters());
                }
            });
    }

    template <typename Trees>
    void contribs_over(Trees const &trees, features_view X, std::span<double> out,
                       size_t n_features) const
    {
        auto const biases = detail::shap_biases(trees);
        contribs_impl(trees, X.extent(0), out, n_features,
                      [&](size_t t, row_id_t row, std::span<double> phi)
                      { tree_shap(trees[t], X, row, phi, biases[t]); });
    }

    // contribs_over's twin: routing reads the row's bins, the arithmetic that
    // follows is the same walk over the same covers.
    template <typename Trees>
    void contribs_over_binned(Trees const &trees, Dataset const &bins,
                              std::span<double> out, size_t n_features) const
    {
        auto const     biases = detail::shap_biases(trees);
        auto const     sb     = detail::tree_split_bins(trees, bins);
        RowIndex const rows{bins.row_view()};
        contribs_impl(trees, rows.size(), out, n_features,
                      [&](size_t t, row_id_t position, std::span<double> phi)
                      {
                          tree_shap_binned(trees[t], sb[t], bins, rows[position], phi,
                                           biases[t]);
                      });
    }

    BoosterConfig config_;
    size_t        n_outputs_;
    grower_type   grower_;
    sampler_type  sampler_;
    std::mt19937  rng_;
    // The ensemble and its mutation epoch in one place: reads go through
    // read(), every write through mutate(), which is what bumps the epoch the
    // dense SHAP cache and the device plans rebuild on.
    detail::Versioned<std::vector<tree_type>> trees_;
    // One base score per output; empty until the first round or a load.
    std::vector<float>    init_scores_;
    std::vector<float>    grad_;
    std::vector<float>    hess_;
    std::vector<row_id_t> row_indices_;
    // The rows a drawing sampler may pick from; empty when none draws.
    std::vector<row_id_t>                      candidates_;
    FitId                                      rows_fit_{};
    detail::EpochCache<std::vector<DenseTree>> dense_;
    ModelShrink                                shrink_;
};

namespace detail
{
// The base score over the rows this fit visits, each counted by its weight
// when the dataset carries weights.
template <typename Obj>
float init_score_over(Obj const &objective, floats_view targets, Dataset const &train)
{
    RowView const    &view    = train.row_view();
    floats_view const weights = train.weights();
    if (view.is_identity())
    {
        return weights.empty() ? objective.init_score(targets)
                               : objective.init_score(targets, weights);
    }
    std::vector<float> const visited = view.gather(targets);
    if (weights.empty())
    {
        return objective.init_score(floats_view{visited});
    }
    std::vector<float> const visited_weights = view.gather(weights);
    return objective.init_score(floats_view{visited}, floats_view{visited_weights});
}

struct Residuals
{
    using value_type = float;

    floats_view labels;
    floats_view scores;

    static constexpr bool has_weight(row_id_t /*r*/)
    {
        return true;
    }
    float operator()(row_id_t r) const
    {
        return labels[r] - scores[r];
    }
};

struct WeightedResiduals
{
    using value_type = WeightedValue;

    floats_view labels;
    floats_view scores;
    floats_view weights;

    bool has_weight(row_id_t r) const
    {
        return weights[r] > 0.0F;
    }
    WeightedValue operator()(row_id_t r) const
    {
        return {.value = labels[r] - scores[r], .weight = weights[r]};
    }
};

// The fewest rows a renewal shares across the team, and the fewest whose
// gather it shares. Sharing a 500-row renewal cost 12 to 50 us a tree more
// on a Xeon 6952P, an EPYC 9575F and an eight-core M2. The shared select
// repaid it from 10,000 rows on both x86 hosts; the gather, which enters the
// team twice more, from 50,000 rows there and from 65,536 on the M2.
inline constexpr size_t renew_team_min_rows  = 16'384;
inline constexpr size_t gather_team_min_rows = 65'536;

template <typename Value> struct LeafResiduals
{
    // Not zero-filled: a vector's clear read 3 to 4% of the renewal at 2M rows.
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    using Values = Value[];

    std::unique_ptr<Values> values;
    std::vector<size_t>     begin;

    std::span<Value> of(size_t leaf) const
    {
        return {values.get() + begin[leaf], begin[leaf + 1] - begin[leaf]};
    }

    std::vector<size_t> leaves_with_residuals_largest_first() const
    {
        std::vector<size_t> leaves;
        for (size_t leaf = 0; leaf + 1 < begin.size(); ++leaf)
        {
            if (!of(leaf).empty())
            {
                leaves.push_back(leaf);
            }
        }
        std::ranges::sort(leaves, std::ranges::greater{},
                          [this](size_t leaf) { return of(leaf).size(); });
        return leaves;
    }
};

// The residuals of the rows that carry weight, grouped by leaf. A block of
// rows writes each leaf's residuals after those of the blocks before it, so
// a leaf's stay in row order however many threads share the blocks.
template <typename Sample>
LeafResiduals<typename Sample::value_type>
gather_residuals(size_t n_leaves, std::vector<node_id_t> const &leaf_ids,
                 Sample const &residual_of, RowIndex const &rows, int team)
{
    size_t const        n_blocks   = team == 1
                                         ? 1
                                         : std::min(static_cast<size_t>(team) * 4,
                                                    std::max<size_t>(1, rows.size() / n_leaves));
    size_t const        block_rows = (rows.size() + n_blocks - 1) / n_blocks;
    std::vector<size_t> block_begin(n_blocks * n_leaves, 0);
    auto const          each_weighted_row = [&](size_t block, auto &&visit)
    {
        size_t const stop = std::min(rows.size(), (block + 1) * block_rows);
        for (size_t k = block * block_rows; k < stop; ++k)
        {
            row_id_t const r = rows[k];
            if (residual_of.has_weight(r))
            {
                visit(r);
            }
        }
    };
    parallel::for_each_index_on(
        team, n_blocks,
        [&](size_t block)
        {
            size_t *const count = &block_begin[block * n_leaves];
            each_weighted_row(block, [&](row_id_t r) { ++count[leaf_ids[r]]; });
        });
    LeafResiduals<typename Sample::value_type> residuals;
    residuals.begin.resize(n_leaves + 1);
    size_t total = 0;
    for (size_t leaf = 0; leaf < n_leaves; ++leaf)
    {
        residuals.begin[leaf] = total;
        for (size_t block = 0; block < n_blocks; ++block)
        {
            total += std::exchange(block_begin[block * n_leaves + leaf], total);
        }
    }
    residuals.begin[n_leaves] = total;
    residuals.values          = std::make_unique_for_overwrite<
                 typename LeafResiduals<typename Sample::value_type>::Values>(total);
    parallel::for_each_index_on(
        team, n_blocks,
        [&](size_t block)
        {
            size_t *const at = &block_begin[block * n_leaves];
            each_weighted_row(
                block, [&](row_id_t r)
                { residuals.values[at[leaf_ids[r]]++] = residual_of(r); });
        });
    return residuals;
}

// Each leaf's value becomes the objective's optimum over the residuals of
// the rows it covers, clamped into leaf_bounds[leaf] when the grower left
// a fence. The rows are the fit's, which for a view is the view's: a row
// outside it was never carried through this tree, so its leaf id names a
// leaf it does not belong to. The identity view is every row. A row with
// no weight adds no residual, and a leaf holding only such rows keeps the
// grower's value. Each leaf is renewed by one thread over its residuals in
// row order, so the values are the same at any thread count (invariants:
// leaf-renewal-holds-at-any-thread-count).
template <typename Tree, typename Obj, typename Sample>
void renew_leaves(Obj const &objective, Tree &tree,
                  std::vector<node_id_t> const  &leaf_ids,
                  std::vector<LeafBounds> const &leaf_bounds,
                  train_leaf_values &leaf_values, Sample const &residual_of,
                  RowView const &view)
{
    RowIndex const rows{view};
    size_t const   n_leaves = tree.leaf_id_end();
    int const      team = rows.size() < renew_team_min_rows ? 1 : parallel::n_threads();
    auto const     residuals =
        gather_residuals(n_leaves, leaf_ids, residual_of, rows,
                         rows.size() < gather_team_min_rows ? 1 : team);
    std::vector<float> renewed(n_leaves, 0.0F);
    auto const         leaves = residuals.leaves_with_residuals_largest_first();
    parallel::for_each_index_on(team, leaves.size(), 1,
                                [&](size_t at)
                                {
                                    size_t const leaf = leaves[at];
                                    float v = objective.renew_leaf(residuals.of(leaf));
                                    if (!leaf_bounds.empty())
                                    {
                                        v = static_cast<float>(
                                            std::clamp(static_cast<double>(v),
                                                       leaf_bounds[leaf].lo,
                                                       leaf_bounds[leaf].hi));
                                    }
                                    renewed[leaf] = v;
                                });
    for (size_t leaf = 0; leaf < n_leaves; ++leaf)
    {
        if (!residuals.of(leaf).empty())
        {
            tree.set_leaf_value(leaf, renewed[leaf]);
        }
    }
    for (size_t k = 0; k < rows.size(); ++k)
    {
        row_id_t const r = rows[k];
        if (!residuals.of(leaf_ids[r]).empty())
        {
            leaf_values[r] = renewed[leaf_ids[r]];
        }
    }
}

// Weights are row counts rather than hessians: a renewed value is not a
// Newton step, so the second-order weighting no longer describes it.
template <typename Tree>
void reproject_monotone(Tree &tree, std::vector<node_id_t> const &leaf_ids,
                        train_leaf_values &leaf_values, RowView const &view,
                        std::vector<int> const &constraints)
{
    if (!has_monotone_constraint(constraints))
    {
        return;
    }
    std::vector<float> table(tree.leaf_table().begin(), tree.leaf_table().end());
    project_monotone(monotone_levels(tree.splits(), constraints), tree.leaf_covers(),
                     table);
    for (size_t li = 0; li < table.size(); ++li)
    {
        tree.set_leaf_value(li, table[li]);
    }
    RowIndex const rows{view};
    for (size_t k = 0; k < rows.size(); ++k)
    {
        row_id_t const r = rows[k];
        leaf_values[r]   = table[leaf_ids[r]];
    }
}

// Renewal first, then the oblivious reprojection over the renewed table,
// the order finish_round's contract states.
template <typename Tree, typename Obj>
void renew_round(Obj const &objective, Tree &tree,
                 std::vector<node_id_t> const  &leaf_ids,
                 std::vector<LeafBounds> const &leaf_bounds,
                 train_leaf_values &leaf_values, floats_view labels, floats_view scores,
                 floats_view weights, RowView const &view,
                 std::vector<int> const &constraints)
{
    if (weights.empty())
    {
        renew_leaves(objective, tree, leaf_ids, leaf_bounds, leaf_values,
                     Residuals{.labels = labels, .scores = scores}, view);
    }
    else
    {
        renew_leaves(
            objective, tree, leaf_ids, leaf_bounds, leaf_values,
            WeightedResiduals{.labels = labels, .scores = scores, .weights = weights},
            view);
    }
    if constexpr (std::same_as<Tree, ObliviousTree>)
    {
        reproject_monotone(tree, leaf_ids, leaf_values, view, constraints);
    }
}
} // namespace detail

// The resident objective's state, one home for the single-target and the
// K-target boosters. sync() disarms when the runtime gate closed or the fit
// changed (the device scores come home first, so the host path resumes with
// the state it would have had), begins the grower's resident plane from the
// host scores when the gate is open and nothing is armed, and answers whether
// the round may run resident. The fit is a minted token, not an address: a
// stack Dataset's address repeats every fold iteration deterministically, so
// an address here would skip re-arming for a DIFFERENT fold at the same
// depth, leaving the previous fold's labels, scores and rows live (pins: the
// resident suite's fold and hatch cases).
struct ResidentState
{
    bool  active = false;
    FitId fit{};

    template <typename Grower, typename Obj>
    bool sync(Grower &grower, Dataset const &train, bool runtime_open,
              std::span<float> host_scores, Obj const &objective, float learning_rate)
    {
        if (active && (!runtime_open || fit != train.fit_identity()))
        {
            grower.resident_end(host_scores);
            active = false;
            fit    = FitId{};
        }
        if (runtime_open && !active)
        {
            active = grower.resident_begin(train, device_objective_of(objective),
                                           std::span<float const>{host_scores},
                                           learning_rate);
            fit    = active ? train.fit_identity() : FitId{};
        }
        return active;
    }
};

// The per-fit half of resident-objective-eligibility: no DART, the escape
// hatch unset, and no leaf table the host must reproject, which
// reproject_monotone_on_host decides. A view is eligible: the epilogue walks
// its rows and leaves the rest untouched. Pinned by "Booster: a monotone
// oblivious renewal reprojects on the host".
inline bool resident_round_open(float dart_drop_rate, bool reproject_on_host)
{
    bool const host_forced = std::getenv("BONSAI_HOST_OBJECTIVE") != nullptr;
    return dart_drop_rate <= 0.0F && !host_forced && !reproject_on_host;
}

template <typename Tree>
bool reproject_monotone_on_host(bool renews_leaves, std::vector<int> const &constraints)
{
    return renews_leaves && std::same_as<Tree, ObliviousTree> &&
           has_monotone_constraint(constraints);
}

// One boosting round in update_one_iter runs in a fixed order that several
// features depend on: DART drop/rescale first (it rewrites earlier trees'
// contributions), then gradients, then sampling (so a gradient-reading
// sampler like GOSS sees this round's values), then grow, then leaf renewal
// for surrogate-hessian objectives, then the score update. The device-
// resident objective short-circuits the gradient/score legs onto the device
// when eligible (invariants: resident-objective-eligibility); reordering any
// leg breaks either DART or renewal, and the round's bit-identity across
// runs is the contract (invariants: host-determinism).
template <Objective Obj, TreeGrower Gr, Sampler Sa>
class Booster final : public Ensemble<Gr, Sa>
{
    using Ensemble<Gr, Sa>::config;
    using Ensemble<Gr, Sa>::grad;
    using Ensemble<Gr, Sa>::grower;
    using Ensemble<Gr, Sa>::hess;
    using Ensemble<Gr, Sa>::mutable_trees;
    using Ensemble<Gr, Sa>::raw_to_scores;
    using Ensemble<Gr, Sa>::rng;
    using Ensemble<Gr, Sa>::select_rows;

  public:
    using Ensemble<Gr, Sa>::n_iters;
    using Ensemble<Gr, Sa>::trees;
    using objective_type = Obj;
    using grower_type    = Gr;
    using sampler_type   = Sa;
    using tree_type      = typename Gr::Tree;
    // The tree names its own pack (tree.hpp), so a new tree shape without
    // one is a compile error instead of a silently wrong walk.
    using walk_type = typename tree_type::walk_type;

    explicit Booster(Config const &config)
        : Ensemble<Gr, Sa>(config, 1),
          monotone_constraints_(config.tree_config.monotone_constraints),
          objective_(config)
    {
    }

    void begin_fit(Dataset const &train) override
    {
        if (!scores_.empty())
        {
            return;
        }
        grad().resize(train.plane_n_rows());
        hess().resize(train.plane_n_rows());
        if (trees().empty())
        {
            this->set_init_scores(
                {detail::init_score_over(objective_, train.labels(), train)});
            scores_.assign(train.plane_n_rows(), init_score());
        }
        else
        {
            seed_train_scores(train);
        }
    }

    void update_one_iter(Dataset const &train) override
    {
        begin_fit(train);
        this->open_round_on(scores_, resident_.active);

        if (try_resident_round(train))
        {
            return;
        }

        auto                    &prof = detail::FitProfiler::instance();
        detail::FitProfiler::Lap lap;

        // DART: drop a random subset of existing trees; gradients are
        // computed against the model without them, and after the grow both
        // the dropped trees and the new tree are rescaled (apply_dart_round).
        std::vector<size_t> dropped;
        std::vector<float>  dropped_sum;
        drop_dart_trees(train, dropped, dropped_sum);

        lap(prof.dart_s);
        objective_.compute(scores_, train.labels(), grad(), hess());

        if (!train.weights().empty())
        {
            // Elementwise, no reduction: parallel order cannot change a bit.
            parallel::for_each_index(grad().size(),
                                     [&](size_t i)
                                     {
                                         grad()[i] *= train.weights()[i];
                                         hess()[i] *= train.weights()[i];
                                     });
        }
        lap(prof.objective_s);

        RowSelection const rows = select_rows(train);
        lap(prof.sample_s);

        auto [tree, leaf_values, leaf_ids, leaf_bounds] =
            grower().grow(train, grad(), hess(), rows);
        lap(prof.grow_s);

        finish_round(train, tree, leaf_values, leaf_ids, leaf_bounds, dropped,
                     dropped_sum);
    }

    // Everything a round does to the tree after the grower returns it, in the
    // order that IS the contract: renewal first, because it overwrites every
    // leaf value with a residual statistic clamped into the grower's fence;
    // the oblivious reprojection second, restoring the constraint over a leaf
    // table that carries no fence; the score update last, reading the final
    // values. Encoding this as statement order inside update_one_iter is how
    // a violation went unnoticed, so the sequence has one name and one home.
    void finish_round(Dataset const &train, tree_type &tree,
                      train_leaf_values &leaf_values, std::vector<node_id_t> &leaf_ids,
                      std::vector<LeafBounds> const &leaf_bounds,
                      std::vector<size_t> const     &dropped,
                      std::vector<float> const      &dropped_sum)
    {
        auto                    &prof = detail::FitProfiler::instance();
        detail::FitProfiler::Lap lap;

        // scores_ still exclude this tree (and, under DART, the dropped
        // trees): renewal sees exactly the state the gradients were taken in.
        if constexpr (requires(std::span<float> r) { objective_.renew_leaf(r); })
        {
            detail::renew_round(objective_, tree, leaf_ids, leaf_bounds, leaf_values,
                                train.labels(), floats_view{scores_}, train.weights(),
                                train.row_view(), monotone_constraints_);
        }
        lap(prof.renew_s);

        if (!dropped.empty())
        {
            apply_dart_round(tree, dropped, dropped_sum, leaf_values);
        }
        else
        {
            // Over the PLANE, not the view, and that is not an oversight. A
            // row id may repeat in a view (a with-replacement draw is the
            // point of allowing it), and scores_ holds one slot per row: the
            // repeat earns its extra weight by being read twice in the
            // histogram, not by having its prediction advanced twice. Walking
            // the view here would do exactly that and desynchronize the row's
            // score from the model. Rows the view omits are safe for a
            // different reason, stated on RecycledOutputs.
            parallel::for_each_index(
                scores_.size(), [&](size_t i)
                { scores_[i] += config().learning_rate * leaf_values[i]; });
        }
        lap(prof.score_s);

        this->push_tree(std::move(tree));
        // Hand the output buffers back for the next tree (skips the
        // per-tree zero-init; grower.hpp documents the write-before-read
        // contract).
        grower().recycle(std::move(leaf_values), std::move(leaf_ids));
    }

    void seed_train_scores(Dataset const &train)
    {
        scores_.assign(train.plane_n_rows(), 0.0F);
        for (auto const &t : trees())
        {
            detail::accumulate_train_contribution(t, train, scores_);
        }
        float const init = this->base_score(0, n_iters());
        float const lr   = this->round_rate(n_iters());
        parallel::for_each_index(train.plane_n_rows(), [&](size_t i)
                                 { scores_[i] = init + (lr * scores_[i]); });
    }

    template <typename AddTree>
    void predict_staged_with(size_t n, floats_out out, AddTree add_tree) const
    {
        auto const &trees = this->trees();
        assert(out.size() == n * trees.size());
        auto const         stages = std::mdspan(out.data(), trees.size(), n);
        std::vector<float> raw(n, 0.0F);
        for (size_t t = 0; t < trees.size(); ++t)
        {
            add_tree(trees[t], raw);
            float const init = this->base_score(0, t + 1);
            float const lr   = this->round_rate(t + 1);
            parallel::for_each_index(n, [&](size_t i)
                                     { stages[t, i] = init + (raw[i] * lr); });
        }
    }

    // True when the round ran on the device instead of the host objective
    // (invariants: resident-objective-eligibility). Disarming syncs scores
    // home, so the host path always resumes with the state it would have had.
    bool try_resident_round(Dataset const &train)
    {
        if constexpr (has_device_objective<objective_type> &&
                      resident_sampler<sampler_type>)
        {
            bool const open =
                this->resident_rows_open(train) &&
                resident_round_open(config().dart_drop_rate,
                                    reproject_monotone_on_host<tree_type>(
                                        has_renew_leaf, monotone_constraints_));
            if (resident_.sync(grower(), train, open, std::span<float>{scores_},
                               objective_, config().learning_rate))
            {
                resident_round(train);
                return true;
            }
        }
        return false;
    }

    static constexpr bool has_renew_leaf =
        requires(Obj const &o, std::span<float> r) { o.renew_leaf(r); };

    // One boosting round with the resident objective armed. The sampler still
    // runs, and grow returns an empty per-row output: the device derived the
    // gradients, renewed the leaves where the objective renews, and fused the
    // score update.
    void resident_round(Dataset const &train)
    {
        auto                    &prof = detail::FitProfiler::instance();
        detail::FitProfiler::Lap lap;
        RowSelection const       rows = this->select_resident_rows(train);
        lap(prof.sample_s);
        auto res = grower().grow(train, floats_view{}, floats_view{}, rows);
        lap(prof.grow_s);
        this->push_tree(std::move(res.tree));
    }

    float eval(features_view X, floats_view labels) const override
    {
        std::vector<float> scores(X.extent(0));
        this->predict(X, scores);
        return objective_.eval(scores, labels);
    }

    // DART pre-grow half: pick this round's dropped trees and remove their
    // contribution from scores_, so gradients see the model without them.
    void drop_dart_trees(Dataset const &train, std::vector<size_t> &dropped,
                         std::vector<float> &dropped_sum)
    {
        if (config().dart_drop_rate <= 0.0F || trees().empty())
        {
            return;
        }
        std::bernoulli_distribution drop(config().dart_drop_rate);
        for (size_t i = 0; i < trees().size(); ++i)
        {
            if (drop(rng()))
            {
                dropped.push_back(i);
            }
        }
        if (dropped.empty())
        {
            return;
        }
        dropped_sum.assign(train.plane_n_rows(), 0.0F);
        for (size_t const i : dropped)
        {
            detail::accumulate_train_contribution(trees()[i], train, dropped_sum);
        }
        parallel::for_each_index(
            scores_.size(),
            [&](size_t i) { scores_[i] -= config().learning_rate * dropped_sum[i]; });
    }

    // DART post-grow half, xgboost's normalize_type="tree" factors: the new
    // tree lands with weight lr/(k+lr) (comparable to a plain shrinkage
    // step) and each dropped tree shrinks by k/(k+lr). (The original DART
    // paper's 1/(k+1) assumes unshrunk trees and starves the new tree by
    // ~1/lr when combined with a learning rate.) scores_ currently exclude
    // the dropped trees entirely; add back their rescaled contribution plus
    // the scaled new tree.
    void apply_dart_round(tree_type &tree, std::vector<size_t> const &dropped,
                          std::vector<float> const &dropped_sum,
                          train_leaf_values const  &leaf_values)
    {
        auto const  k         = static_cast<float>(dropped.size());
        float const new_scale = 1.0F / (k + config().learning_rate);
        float const old_scale = k / (k + config().learning_rate);
        tree.scale_leaves(new_scale);
        auto &trees = mutable_trees();
        for (size_t const i : dropped)
        {
            trees[i].scale_leaves(old_scale);
        }
        parallel::for_each_index(scores_.size(),
                                 [&](size_t i)
                                 {
                                     scores_[i] += config().learning_rate *
                                                   ((old_scale * dropped_sum[i]) +
                                                    (new_scale * leaf_values[i]));
                                 });
    }

    // Both tree shapes route through their walk pack (ObliviousWalk or
    // DenseWalk, bit-identical to the per-tree loop; contracts in tree.hpp).
    void predict_at(features_view X, floats_out scores, size_t n_trees) const override
    {
        assert(X.extent(0) == scores.size());
        uint64_t const epoch = this->epoch();
        auto const    &trees = this->trees();
        size_t const k = n_trees == 0 ? trees.size() : std::min(n_trees, trees.size());
        std::ranges::fill(scores, 0.0F);
        if (k > 0)
        {
            auto const walk =
                walk_.get(epoch, [&] { return walk_type{std::span{trees}}; });
            walk->accumulate(X, k, scores);
        }
        raw_to_scores(scores, k);
    }

    void predict_staged(features_view X, floats_out out) const override
    {
        predict_staged_with(X.extent(0), out,
                            [&](tree_type const &tree, std::vector<float> &raw)
                            { tree.predict(X, raw); });
    }

    void predict_at_binned(Dataset const &bins, floats_out scores,
                           size_t n_trees) const override
    {
        assert(bins.view_n_rows() == scores.size());
        auto const  &trees = this->trees();
        size_t const k = n_trees == 0 ? trees.size() : std::min(n_trees, trees.size());
        std::ranges::fill(scores, 0.0F);
        for (size_t t = 0; t < k; ++t)
        {
            detail::accumulate_view_contribution(trees[t], bins, scores);
        }
        raw_to_scores(scores, k);
    }

    DevicePlanInput device_plan_input([[maybe_unused]] size_t output) const override
    {
        assert(output == 0);
        DevicePlanInput out{};
        out.learning_rate = this->round_rate(n_iters());
        out.init_score    = this->base_score(0, n_iters());
        out.epoch         = this->epoch();
        if constexpr (std::same_as<tree_type, ObliviousTree>)
        {
            out.keep_alive = this->dense_trees();
            out.trees      = *out.keep_alive;
        }
        else
        {
            out.trees = trees();
        }
        return out;
    }

    void predict_staged_binned(Dataset const &bins, floats_out out) const override
    {
        predict_staged_with(bins.view_n_rows(), out,
                            [&](tree_type const &tree, std::vector<float> &raw)
                            { detail::accumulate_view_contribution(tree, bins, raw); });
    }

    void seed_validation_scores(features_view X, std::span<float> out,
                                size_t n_rounds) const override
    {
        if (n_rounds > 0)
        {
            predict_at(X, floats_out{out.data(), out.size()}, n_rounds);
            return;
        }
        std::ranges::fill(out, this->base_score(0, 0));
    }

    float validation_loss(std::span<float const> scores,
                          floats_view            labels) const override
    {
        return objective_.eval(floats_view{scores.data(), scores.size()}, labels);
    }

    bool begin_resident_validation(Dataset const         &bins,
                                   std::span<float const> seed) override
    {
        return grower().eval_begin(bins, device_objective_of(objective_), seed);
    }

    bool accumulate_last_round_resident(Dataset const &bins, floats_out scores,
                                        std::optional<float> &loss) override
    {
        assert(!trees().empty());
        this->shrink_device_validation(0);
        return grower().eval_accumulate(trees().back(), bins,
                                        this->round_rate(n_iters()),
                                        {scores.data(), scores.size()}, loss);
    }

    // Save/load accessors. Public so io::save_booster / io::load_booster
    // can serialize state without befriending the I/O module.
    float init_score() const
    {
        return this->init_score_at(0);
    }
    void load_state(std::vector<tree_type> trees, float init_score)
    {
        mutable_trees() = std::move(trees);
        this->set_init_scores({init_score});
    }

  private:
    std::vector<int> monotone_constraints_;
    objective_type   objective_;
    // Stale while the resident objective is armed (the device copy is
    // authoritative); resident_end syncs it before any host-path read.
    std::vector<float>            scores_;
    ResidentState                 resident_;
    detail::EpochCache<walk_type> walk_;
};

} // namespace bonsai
