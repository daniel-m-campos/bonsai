#include "bonsai/sampler.hpp"

#include "bonsai/config/config.hpp"
#include "bonsai/config/errors.hpp"
#include "bonsai/parallel.hpp"
#include "bonsai/row_draw.hpp"
#include "bonsai/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bonsai
{

AllRowsSampler::AllRowsSampler(Config const & /*cfg*/) {}

size_t AllRowsSampler::sample(floats_out /*grad*/, floats_out /*hess*/,
                              std::mt19937 & /*rng*/, size_t /*round*/,
                              row_index_view candidates, row_index_out out)
{
    std::ranges::copy(candidates, out.begin());
    return candidates.size();
}

namespace
{

bool draws_by_counter(std::string const &generator)
{
    if (generator != BernoulliSampler::k_counter_generator &&
        generator != BernoulliSampler::k_stream_generator)
    {
        throw ConfigError(
            std::format("config: [sampler].generator: must be {} or {} (got {})",
                        BernoulliSampler::k_counter_generator,
                        BernoulliSampler::k_stream_generator, generator));
    }
    return generator == BernoulliSampler::k_counter_generator;
}

constexpr size_t k_draw_chunk = 16384;

size_t keep_chunk(RowDraw const &draw, row_index_view candidates, size_t first,
                  row_index_out out)
{
    size_t const last  = std::min(candidates.size(), first + k_draw_chunk);
    size_t       write = first;
    for (size_t position = first; position < last; ++position)
    {
        out[write] = candidates[position];
        write += draw.has(static_cast<uint32_t>(position)) ? 1U : 0U;
    }
    return write - first;
}

size_t close_chunk_gaps(std::span<size_t const> kept, row_index_out out)
{
    size_t n_selected = 0;
    for (size_t chunk = 0; chunk < kept.size(); ++chunk)
    {
        size_t const first = chunk * k_draw_chunk;
        if (n_selected != first)
        {
            std::ranges::copy(out.subspan(first, kept[chunk]),
                              out.begin() + static_cast<std::ptrdiff_t>(n_selected));
        }
        n_selected += kept[chunk];
    }
    return n_selected;
}

constexpr size_t n_chunks(size_t n_candidates)
{
    return (n_candidates + k_draw_chunk - 1) / k_draw_chunk;
}

template <typename KeepChunk>
size_t keep_by_chunk(size_t n_candidates, row_index_out out, KeepChunk const &keep)
{
    std::vector<size_t> kept(n_chunks(n_candidates));
    parallel::for_each_index(kept.size(), [&](size_t chunk)
                             { kept[chunk] = keep(chunk * k_draw_chunk); });
    return close_chunk_gaps(kept, out);
}

float subsample_of(Config const &cfg)
{
    float const fraction = cfg.sampler.subsample;
    if (!(fraction > 0.0F) || fraction > 1.0F)
    {
        throw ConfigError("sampler.subsample must be in (0, 1] (got " +
                          std::to_string(fraction) + ")");
    }
    return fraction;
}

} // namespace

BernoulliSampler::BernoulliSampler(Config const &cfg)
    : p_(subsample_of(cfg)), seed_(cfg.booster_config.random_seed),
      by_counter_(draws_by_counter(cfg.sampler.generator))
{
}

std::optional<RowDraw> BernoulliSampler::draw(size_t round) const
{
    if (!by_counter_ || p_ >= 1.0F)
    {
        return std::nullopt;
    }
    return RowDraw::of(seed_, round, p_);
}

size_t BernoulliSampler::sample(floats_out /*grad*/, floats_out /*hess*/,
                                std::mt19937 &rng, size_t round,
                                row_index_view candidates, row_index_out out) const
{
    if (p_ >= 1.0F)
    {
        std::ranges::copy(candidates, out.begin());
        return candidates.size();
    }
    if (auto const drawn = draw(round))
    {
        return keep_by_chunk(candidates.size(), out, [&](size_t first)
                             { return keep_chunk(*drawn, candidates, first, out); });
    }

    std::bernoulli_distribution keep(p_);
    size_t                      n_selected = 0;
    for (row_id_t const r : candidates)
    {
        if (keep(rng))
        {
            out[n_selected++] = r;
        }
    }
    return n_selected;
}

GossSampler::GossSampler(Config const &cfg)
    : top_rate_(cfg.sampler.top_rate), other_rate_(cfg.sampler.other_rate)
{
    if (!(top_rate_ > 0.0F) || top_rate_ > 1.0F)
    {
        throw ConfigError("sampler.top_rate must be in (0, 1] (got " +
                          std::to_string(top_rate_) + ")");
    }
    if (!(other_rate_ > 0.0F) || top_rate_ + other_rate_ > 1.0F)
    {
        throw ConfigError("sampler.other_rate must be > 0 with top_rate + "
                          "other_rate <= 1 (got " +
                          std::to_string(other_rate_) + ")");
    }
}

namespace
{

constexpr uint8_t k_on_top = 1U;
constexpr uint8_t k_picked = 2U;

void scale_row(floats_out grad, floats_out hess, row_id_t r, float factor)
{
    grad[r] *= factor;
    hess[r] *= factor;
}

struct KeptCopies
{
    float on_top = 0.0F;
    float picked = 0.0F;
};

void count_copies(std::unordered_map<row_id_t, KeptCopies> &copies,
                  row_index_view candidates, row_index_view positions,
                  float KeptCopies::*tally)
{
    for (row_id_t const position : positions)
    {
        if (auto const it = copies.find(candidates[position]); it != copies.end())
        {
            it->second.*tally += 1.0F;
        }
    }
}

void amplify_picked_rows(floats_out grad, floats_out hess, float amplify,
                         row_index_view candidates, row_index_view top_positions,
                         row_index_view picked_positions)
{
    std::vector<uint8_t> marks(grad.size(), 0);
    for (row_id_t const position : top_positions)
    {
        marks[candidates[position]] |= k_on_top;
    }
    std::unordered_map<row_id_t, KeptCopies> split_rows;
    for (row_id_t const position : picked_positions)
    {
        row_id_t const r = candidates[position];
        if ((marks[r] & k_picked) != 0)
        {
            continue;
        }
        marks[r] |= k_picked;
        if ((marks[r] & k_on_top) != 0)
        {
            split_rows.emplace(r, KeptCopies{});
            continue;
        }
        scale_row(grad, hess, r, amplify);
    }
    if (split_rows.empty())
    {
        return;
    }
    count_copies(split_rows, candidates, top_positions, &KeptCopies::on_top);
    count_copies(split_rows, candidates, picked_positions, &KeptCopies::picked);
    for (auto const &[r, kept] : split_rows)
    {
        scale_row(grad, hess, r,
                  (kept.on_top + (kept.picked * amplify)) /
                      (kept.on_top + kept.picked));
    }
}

} // namespace

size_t GossSampler::sample(floats_out grad, floats_out hess, std::mt19937 &rng,
                           size_t /*round*/, row_index_view candidates,
                           row_index_out out) const
{
    size_t const n = candidates.size();
    auto const   top_k =
        static_cast<size_t>(std::round(top_rate_ * static_cast<double>(n)));
    auto const other_k =
        static_cast<size_t>(std::round(other_rate_ * static_cast<double>(n)));
    if (top_k == 0 || top_k >= n)
    {
        std::ranges::copy(candidates, out.begin());
        return n;
    }

    std::vector<row_id_t> order(n);
    std::iota(order.begin(), order.end(), row_id_t{0});
    std::nth_element(
        order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k), order.end(),
        [&](row_id_t a, row_id_t b)
        { return std::abs(grad[candidates[a]]) > std::abs(grad[candidates[b]]); });

    std::vector<char> keep(n, 0);
    for (size_t i = 0; i < top_k; ++i)
    {
        keep[order[i]] = 1;
    }

    std::vector<row_id_t> rest(order.begin() + static_cast<std::ptrdiff_t>(top_k),
                               order.end());
    std::vector<row_id_t> picked;
    picked.reserve(other_k);
    std::sample(rest.begin(), rest.end(), std::back_inserter(picked), other_k, rng);
    for (row_id_t const position : picked)
    {
        keep[position] = 1;
    }
    amplify_picked_rows(grad, hess, (1.0F - top_rate_) / other_rate_, candidates,
                        {order.data(), top_k}, picked);

    size_t n_selected = 0;
    for (size_t i = 0; i < n; ++i)
    {
        if (keep[i] != 0)
        {
            out[n_selected++] = candidates[i];
        }
    }
    return n_selected;
}

namespace
{

float reg_of(Config const &cfg)
{
    float const reg = cfg.sampler.mvs_reg;
    if (!(reg >= 0.0F) && reg != MvsSampler::k_reg_from_gradients)
    {
        throw ConfigError(std::format("config: [sampler].mvs_reg: must be at least 0, "
                                      "or {} to derive it from the gradients (got {})",
                                      MvsSampler::k_reg_from_gradients, reg));
    }
    return reg;
}

struct CandidateSurvey
{
    double abs_grad           = 0.0;
    double hess               = 0.0;
    bool   strictly_ascending = true;

    double reg() const
    {
        double const leaf_scale = hess > 0.0 ? abs_grad / hess : 0.0;
        return leaf_scale * leaf_scale;
    }
};

CandidateSurvey survey_chunk(floats_view grad, floats_view hess,
                             row_index_view candidates, size_t first)
{
    size_t const    last = std::min(candidates.size(), first + k_draw_chunk);
    CandidateSurvey survey{};
    for (size_t position = first; position < last; ++position)
    {
        row_id_t const r = candidates[position];
        survey.abs_grad += std::abs(static_cast<double>(grad[r]));
        survey.hess += static_cast<double>(hess[r]);
        survey.strictly_ascending = survey.strictly_ascending &&
                                    (position == 0 || candidates[position - 1] < r);
    }
    return survey;
}

CandidateSurvey survey_candidates(floats_view grad, floats_view hess,
                                  row_index_view candidates)
{
    std::vector<CandidateSurvey> chunks(n_chunks(candidates.size()));
    parallel::for_each_index(chunks.size(),
                             [&](size_t chunk)
                             {
                                 chunks[chunk] = survey_chunk(grad, hess, candidates,
                                                              chunk * k_draw_chunk);
                             });
    CandidateSurvey whole{};
    for (CandidateSurvey const &chunk : chunks)
    {
        whole.abs_grad += chunk.abs_grad;
        whole.hess += chunk.hess;
        whole.strictly_ascending = whole.strictly_ascending && chunk.strictly_ascending;
    }
    return whole;
}

float score_of(float grad, float hess, double reg)
{
    double const g = grad;
    double const h = hess;
    return static_cast<float>(std::sqrt((g * g) + (reg * h * h)));
}

double threshold_of(std::span<float const> ascending, double kept_target)
{
    double sum       = 0.0;
    double threshold = 0.0;
    for (size_t n_below = 1; n_below <= ascending.size(); ++n_below)
    {
        double const score = ascending[n_below - 1];
        sum += score;
        double const kept_below =
            kept_target - static_cast<double>(ascending.size() - n_below);
        if (kept_below <= 0.0)
        {
            continue;
        }
        if (score * kept_below > sum)
        {
            break;
        }
        threshold = sum / kept_below;
    }
    return threshold;
}

constexpr unsigned k_digit_bits   = 11;
constexpr size_t   k_digit_count  = size_t{1} << k_digit_bits;
constexpr size_t   k_score_digits = 3;

// perf: a score is not negative, so its bits order as its value does, and
// three 11-bit counting passes in place of a comparison sort cut the draw of a
// 3.66M-row round from 27 ms to 12 ms on four M2 cores.
void sort_ascending(std::vector<float> &scores)
{
    std::array<std::array<uint32_t, k_digit_count>, k_score_digits> starts{};
    auto const digit_of = [](float score, size_t digit)
    {
        return (std::bit_cast<uint32_t>(score) >> (digit * k_digit_bits)) &
               (k_digit_count - 1);
    };
    for (float const score : scores)
    {
        for (size_t digit = 0; digit < k_score_digits; ++digit)
        {
            ++starts[digit][digit_of(score, digit)];
        }
    }
    std::vector<float> ordered(scores.size());
    for (size_t digit = 0; digit < k_score_digits; ++digit)
    {
        std::exclusive_scan(starts[digit].begin(), starts[digit].end(),
                            starts[digit].begin(), uint32_t{0});
        for (float const score : scores)
        {
            ordered[starts[digit][digit_of(score, digit)]++] = score;
        }
        scores.swap(ordered);
    }
}

float keep_probability(float score, double threshold)
{
    return score < threshold ? static_cast<float>(score / threshold) : 1.0F;
}

struct MvsRound
{
    floats_view    grad;
    floats_view    hess;
    row_index_view candidates;
    double         reg;
    double         fraction;
    uint32_t       seed;
    size_t         round;

    size_t keep_chunk(size_t first, std::span<float> weights, row_index_out out) const
    {
        size_t const       last = std::min(candidates.size(), first + k_draw_chunk);
        std::vector<float> ascending(last - first);
        for (size_t position = first; position < last; ++position)
        {
            row_id_t const r            = candidates[position];
            weights[position]           = score_of(grad[r], hess[r], reg);
            ascending[position - first] = weights[position];
        }
        sort_ascending(ascending);
        double const threshold =
            threshold_of(ascending, fraction * static_cast<double>(ascending.size()));

        size_t write = first;
        for (size_t position = first; position < last; ++position)
        {
            float const p = keep_probability(weights[position], threshold);
            bool const  kept =
                RowDraw::of(seed, round, p).has(static_cast<uint32_t>(position));
            out[write] = candidates[position];
            write += kept ? 1U : 0U;
            weights[position] = kept ? 1.0F / p : 0.0F;
        }
        return write - first;
    }
};

void weigh_distinct_rows(floats_out grad, floats_out hess, row_index_view candidates,
                         std::span<float const> weights)
{
    parallel::for_each_index(
        n_chunks(candidates.size()),
        [&](size_t chunk)
        {
            size_t const first = chunk * k_draw_chunk;
            size_t const last  = std::min(candidates.size(), first + k_draw_chunk);
            for (size_t position = first; position < last; ++position)
            {
                if (weights[position] != 0.0F)
                {
                    scale_row(grad, hess, candidates[position], weights[position]);
                }
            }
        });
}

void weigh_repeated_rows(floats_out grad, floats_out hess, row_index_view candidates,
                         std::span<float const> weights)
{
    std::vector<float>    weight_sum(grad.size(), 0.0F);
    std::vector<uint32_t> kept_copies(grad.size(), 0);
    for (size_t position = 0; position < candidates.size(); ++position)
    {
        if (weights[position] != 0.0F)
        {
            weight_sum[candidates[position]] += weights[position];
            ++kept_copies[candidates[position]];
        }
    }
    for (row_id_t const r : candidates)
    {
        if (kept_copies[r] != 0)
        {
            scale_row(grad, hess, r,
                      weight_sum[r] / static_cast<float>(kept_copies[r]));
            kept_copies[r] = 0;
        }
    }
}

} // namespace

MvsSampler::MvsSampler(Config const &cfg)
    : fraction_(subsample_of(cfg)), reg_(reg_of(cfg)),
      seed_(cfg.booster_config.random_seed)
{
}

size_t MvsSampler::sample(floats_out grad, floats_out hess, std::mt19937 & /*rng*/,
                          size_t round, row_index_view candidates,
                          row_index_out out) const
{
    if (fraction_ >= 1.0F)
    {
        std::ranges::copy(candidates, out.begin());
        return candidates.size();
    }
    CandidateSurvey const survey = survey_candidates(grad, hess, candidates);
    MvsRound const        drawn{.grad       = grad,
                                .hess       = hess,
                                .candidates = candidates,
                                .reg        = reg_ < 0.0F ? survey.reg() : reg_,
                                .fraction   = fraction_,
                                .seed       = seed_,
                                .round      = round};
    std::vector<float>    row_weights(candidates.size());
    size_t const          n_selected =
        keep_by_chunk(candidates.size(), out, [&](size_t first)
                      { return drawn.keep_chunk(first, row_weights, out); });
    if (survey.strictly_ascending)
    {
        weigh_distinct_rows(grad, hess, candidates, row_weights);
    }
    else
    {
        weigh_repeated_rows(grad, hess, candidates, row_weights);
    }
    return n_selected;
}

} // namespace bonsai
