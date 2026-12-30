#pragma once

#include "bonsai/config/config.hpp"
#include "bonsai/row_draw.hpp"
#include "bonsai/types.hpp"
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string_view>

namespace bonsai
{

// grad/hess are mutable: samplers that reweight the kept rows (GOSS) scale
// them in place; the booster recomputes both from the objective every
// iteration, so the scaling never outlives the tree it was drawn for.
//
// `candidates` is the row universe the draw may pick from, which is the
// Dataset's row view: every row of the plane for a plain fit, the selected
// ones for a view. A sampler emits ids out of that list, never positions into
// it, so grad, hess and the bins stay globally indexed. `out` holds the draw
// and is at least as long as the candidate list; the return is how much of it
// was written. `round` is the boosting round the draw is for, counted from
// the model's first.
template <typename T>
concept Sampler =
    std::constructible_from<T, Config const &> &&
    requires(T const &s, floats_out grad, floats_out hess, std::mt19937 &rng,
             size_t round, row_index_view candidates, row_index_out out) {
        { s.sample(grad, hess, rng, round, candidates, out) } -> std::same_as<size_t>;
    };

// A sampler whose round is a Draw: an engine that stages rows itself can take
// the draw in place of the list sample() returns.
template <typename T, typename Draw>
concept DrawSampler = Sampler<T> && requires(T const &s, size_t round) {
    { s.draw(round) } -> std::same_as<std::optional<Draw>>;
};

template <typename T>
concept RowDrawSampler = DrawSampler<T, RowDraw>;

struct AllRowsSampler
{
    explicit AllRowsSampler(Config const &);

    static size_t sample(floats_out grad, floats_out hess, std::mt19937 &rng,
                         size_t round, row_index_view candidates, row_index_out out);
};

// sampler.generator picks the draw: "philox" is the round's RowDraw and leaves
// `rng` unread; "mt19937" reads one variate of `rng` per candidate, the draw
// of every release before the knob
// (invariants: mt19937-generator-draws-as-before-the-knob).
struct BernoulliSampler
{
    static constexpr std::string_view k_counter_generator = "philox";
    static constexpr std::string_view k_stream_generator  = "mt19937";

    explicit BernoulliSampler(Config const &cfg);

    size_t sample(floats_out grad, floats_out hess, std::mt19937 &rng, size_t round,
                  row_index_view candidates, row_index_out out) const;

    // Empty under mt19937 or a fraction of one.
    std::optional<RowDraw> draw(size_t round) const;

  private:
    float    p_;
    uint32_t seed_;
    bool     by_counter_;
};

// Gradient one-side sampling (LightGBM): keep the top_rate fraction of rows
// by |grad|, sample other_rate of the total uniformly from the rest, and
// amplify the sampled rest's grad/hess by (1 - top_rate) / other_rate so
// histogram sums stay unbiased.
struct GossSampler
{
    explicit GossSampler(Config const &cfg);

    size_t sample(floats_out grad, floats_out hess, std::mt19937 &rng, size_t round,
                  row_index_view candidates, row_index_out out) const;

  private:
    float top_rate_;
    float other_rate_;
};

// Minimal variance sampling (Ibragimov and Gusev, 2019). A round is an MvsDraw
// over the candidates, a position being an index into them, so a sum over the
// kept rows estimates the sum over the candidates. A subsample of one keeps
// every candidate unscaled.
// (invariants: mvs-keeps-by-score-over-threshold-and-weighs-by-its-inverse)
struct MvsSampler
{
    static constexpr float k_reg_from_gradients = MvsDraw::k_reg_from_gradients;

    explicit MvsSampler(Config const &cfg);

    size_t sample(floats_out grad, floats_out hess, std::mt19937 &rng, size_t round,
                  row_index_view candidates, row_index_out out) const;

    // Empty at a subsample of one.
    std::optional<MvsDraw> draw(size_t round) const;

  private:
    float    fraction_;
    float    reg_;
    uint32_t seed_;
};

// What the booster needs to know about a sampler without naming one. Two
// independent questions, both answered at compile time:
//
//   copies_view_verbatim  the emitted list IS the dataset's row view, in
//                         order, so the view's own descriptor already
//                         describes it: identity is a constant-time read, its
//                         runs let the column fill take subspans, and the
//                         per-tree refill can be skipped entirely.
//   reads_gradients       sample() inspects grad/hess, so a fit that derives
//                         them on the device cannot leave them there.
//
// The primary template answers both conservatively, so a sampler added later
// gets the correct slow path by default and opts in deliberately rather than
// by being forgotten in a chain of type comparisons.
template <typename Sa> struct sampler_traits
{
    static constexpr bool copies_view_verbatim = false;
    static constexpr bool reads_gradients      = true;
};

template <> struct sampler_traits<AllRowsSampler>
{
    static constexpr bool copies_view_verbatim = true;
    static constexpr bool reads_gradients      = false;
};

template <> struct sampler_traits<BernoulliSampler>
{
    static constexpr bool copies_view_verbatim = false;
    static constexpr bool reads_gradients      = false;
};

// A sampler under which a round can keep its gradients on the device: one
// that never reads them, or one whose MvsDraw the device evaluates.
template <typename Sa>
inline constexpr bool resident_sampler =
    !sampler_traits<Sa>::reads_gradients || DrawSampler<Sa, MvsDraw>;

} // namespace bonsai
