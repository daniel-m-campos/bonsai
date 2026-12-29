#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <vector>

#include "bonsai/config/config.hpp"
#include "bonsai/config/errors.hpp"
#include "bonsai/parallel.hpp"
#include "bonsai/row_draw.hpp"
#include "bonsai/sampler.hpp"
#include "bonsai/types.hpp"

using namespace bonsai; // NOLINT

namespace
{

Config cfg_with_subsample(float p)
{
    Config cfg{};
    cfg.sampler.subsample = p;
    return cfg;
}

// The candidate list a fit over a whole dataset passes: candidate i is row i,
// which is what every sampler assumed before the list was a parameter.
std::vector<row_id_t> identity(size_t n)
{
    std::vector<row_id_t> ids(n);
    std::iota(ids.begin(), ids.end(), row_id_t{0});
    return ids;
}

bool is_member(std::vector<row_id_t> const &candidates, row_id_t r)
{
    return std::ranges::find(candidates, r) != candidates.end();
}

Config cfg_with_generator(float p, char const *generator)
{
    Config cfg            = cfg_with_subsample(p);
    cfg.sampler.generator = generator;
    return cfg;
}

std::vector<row_id_t> sampled(BernoulliSampler const &s, std::mt19937 &rng,
                              size_t round, std::vector<row_id_t> const &candidates)
{
    std::vector<row_id_t> out(candidates.size());
    out.resize(s.sample({}, {}, rng, round, candidates, out));
    return out;
}

// What the draw keeps, one position at a time on the calling thread: the
// definition sample() is held to.
std::vector<row_id_t> kept_by(RowDraw const               &draw,
                              std::vector<row_id_t> const &candidates)
{
    std::vector<row_id_t> kept;
    for (size_t position = 0; position < candidates.size(); ++position)
    {
        if (draw.has(static_cast<uint32_t>(position)))
        {
            kept.push_back(candidates[position]);
        }
    }
    return kept;
}

} // namespace

TEST_CASE("AllRowsSampler: returns full iota regardless of grad/hess",
          "[sampler][all_rows]")
{
    AllRowsSampler        s{Config{}};
    auto const            candidates = identity(5);
    std::vector<row_id_t> out(5);
    std::mt19937          rng(0);
    size_t const          n = s.sample({}, {}, rng, 0, candidates, out);
    REQUIRE(n == out.size());
    for (size_t i = 0; i < out.size(); ++i)
    {
        CHECK(out[i] == static_cast<row_id_t>(i));
    }
}

TEST_CASE("BernoulliSampler: subsample=1.0 short-circuits to iota",
          "[sampler][bernoulli]")
{
    BernoulliSampler      s{cfg_with_subsample(1.0F)};
    auto const            candidates = identity(8);
    std::vector<row_id_t> out(8);
    std::mt19937          rng(0);
    size_t const          n = s.sample({}, {}, rng, 0, candidates, out);
    REQUIRE(n == out.size());
    for (size_t i = 0; i < out.size(); ++i)
    {
        CHECK(out[i] == static_cast<row_id_t>(i));
    }
}

TEST_CASE("BernoulliSampler: subsample=0.5 selects ~half of rows",
          "[sampler][bernoulli]")
{
    constexpr size_t      n_rows = 10000;
    BernoulliSampler      s{cfg_with_subsample(0.5F)};
    auto const            candidates = identity(n_rows);
    std::vector<row_id_t> out(n_rows);
    std::mt19937          rng(42);
    size_t const          n = s.sample({}, {}, rng, 0, candidates, out);

    // 5-sigma envelope: mean=5000, var=n*p*(1-p)=2500, sigma=50, so 5sigma=250.
    auto const lo = 5000 - 250;
    auto const hi = 5000 + 250;
    CHECK(static_cast<int>(n) >= lo);
    CHECK(static_cast<int>(n) <= hi);

    // Selected indices land at the front and are strictly increasing.
    for (size_t i = 1; i < n; ++i)
    {
        CHECK(out[i] > out[i - 1]);
    }
}

TEST_CASE("Philox: the reference's known answers", "[sampler][bernoulli]")
{
    // The three philox2x32 rows at ten rounds of Random123's known-answer
    // file: counter words, key, output words.
    CHECK(philox(0x00000000U, 0x00000000U, 0x00000000U) == 0xFF1DAE596CD10DF2U);
    CHECK(philox(0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU) == 0x2C3F628BAB4FD7ADU);
    CHECK(philox(0x243F6A88U, 0x85A308D3U, 0x13198A2EU) == 0xDD7CE038F62A4C12U);
}

TEST_CASE("RowDraw: a fraction keeps that share of positions", "[sampler][bernoulli]")
{
    // Counts from a Python transcription of the generator's definition, the
    // first 10,000 positions.
    auto const kept_of = [](RowDraw const &draw)
    {
        size_t kept = 0;
        for (uint32_t position = 0; position < 10000; ++position)
        {
            kept += draw.has(position) ? 1U : 0U;
        }
        return kept;
    };
    RowDraw const third = RowDraw::of(42, 7, 0.3F);
    CHECK(third.keep_below == 1288490240U);
    CHECK(kept_of(third) == 3073);
    CHECK(kept_of(RowDraw::of(42, 8, 0.3F)) == 3077);
    CHECK(kept_of(RowDraw::of(42, 0, 0.5F)) == 5084);
    CHECK(RowDraw::of(42, 0, 0.5F).keep_below == 2147483648U);
    CHECK(kept_of(RowDraw::of(42, 0, 1.0F)) == 10000);
    CHECK(kept_of(RowDraw::of(42, 0, 0.0F)) == 0);
}

// INVARIANT: bernoulli-draw-is-the-rounds-row-draw
// Under the philox generator the sampler's list is the candidates at the
// positions its RowDraw keeps, in candidate order, on any thread count, and
// the mt19937 stream is left where it was. A device kernel stages the same
// list from the draw alone, so a host list that reads one variate more or
// keys on anything but the position would train a different model there.
TEST_CASE("BernoulliSampler: the philox draw keeps what its RowDraw keeps",
          "[sampler][bernoulli][determinism]")
{
    BernoulliSampler const s{cfg_with_subsample(0.3F)};
    std::mt19937           rng(123);

    SECTION("the positions a transcription of the generator keeps")
    {
        std::vector<row_id_t> const expected{2,  4,  6,  13, 19, 20, 22, 24,
                                             26, 27, 30, 37, 38, 39, 40, 43,
                                             44, 46, 49, 51, 52, 53, 54, 58};
        CHECK(sampled(s, rng, 7, identity(64)) == expected);
    }
    SECTION("over a scattered list longer than one chunk, on one thread and four")
    {
        std::vector<row_id_t> candidates(100'003);
        for (size_t i = 0; i < candidates.size(); ++i)
        {
            candidates[i] = static_cast<row_id_t>((i * 7) + 3);
        }
        auto const expected = kept_by(*s.draw(7), candidates);
        parallel::set_n_threads(1);
        auto const on_one = sampled(s, rng, 7, candidates);
        parallel::set_n_threads(4);
        auto const on_four = sampled(s, rng, 7, candidates);
        parallel::set_n_threads(0);
        CHECK(on_one == expected);
        CHECK(on_four == expected);
    }
    SECTION("another round or another seed draws another list")
    {
        Config reseeded                     = cfg_with_subsample(0.3F);
        reseeded.booster_config.random_seed = 7;
        auto const candidates               = identity(1000);
        auto const round_seven              = sampled(s, rng, 7, candidates);
        CHECK(sampled(s, rng, 7, candidates) == round_seven);
        CHECK(sampled(s, rng, 8, candidates) != round_seven);
        CHECK(sampled(BernoulliSampler{reseeded}, rng, 7, candidates) != round_seven);
    }
    CHECK(rng == std::mt19937(123));
}

TEST_CASE("BernoulliSampler: a fraction of one has no draw", "[sampler][bernoulli]")
{
    CHECK_FALSE(BernoulliSampler{cfg_with_subsample(1.0F)}.draw(0).has_value());
    CHECK_FALSE(
        BernoulliSampler{cfg_with_generator(0.3F, "mt19937")}.draw(0).has_value());
    CHECK(BernoulliSampler{cfg_with_subsample(0.3F)}.draw(0).has_value());
}

// INVARIANT: mt19937-generator-draws-as-before-the-knob
// sampler.generator = "mt19937" is the draw of every release up to 2.13: one
// std::bernoulli_distribution variate of the booster's stream per candidate,
// in order, whatever the round. A model fit there refits to the same bytes
// only while this holds. The positions are libc++'s for seed 42.
TEST_CASE("BernoulliSampler: the mt19937 generator draws as the releases before "
          "the knob did",
          "[sampler][bernoulli][determinism]")
{
    BernoulliSampler const      s{cfg_with_generator(0.3F, "mt19937")};
    std::mt19937                rng(42);
    std::vector<row_id_t> const expected{1,  5,  8,  10, 13, 17, 18, 21, 23,
                                         24, 32, 36, 37, 38, 42, 44, 47, 49};
    CHECK(sampled(s, rng, 7, identity(64)) == expected);
    CHECK(sampled(s, rng, 7, identity(9936)).size() == 2974 - expected.size());
}

TEST_CASE("BernoulliSampler: an unknown generator throws ConfigError",
          "[sampler][bernoulli][error]")
{
    CHECK_THROWS_AS(BernoulliSampler{cfg_with_generator(0.5F, "xoshiro")}, ConfigError);
}

TEST_CASE("SamplerConfig: the default generator is the counter draw",
          "[sampler][bernoulli][ctor]")
{
    CHECK(SamplerConfig{}.generator == BernoulliSampler::k_counter_generator);
}

TEST_CASE("BernoulliSampler: p outside the unit interval throws ConfigError",
          "[sampler][bernoulli][error]")
{
    SECTION("non-positive")
    {
        CHECK_THROWS_AS(BernoulliSampler{cfg_with_subsample(0.0F)}, ConfigError);
        CHECK_THROWS_AS(BernoulliSampler{cfg_with_subsample(-0.5F)}, ConfigError);
    }
    SECTION("above one")
    {
        CHECK_THROWS_AS(BernoulliSampler{cfg_with_subsample(1.5F)}, ConfigError);
    }
    SECTION("one is every row, not a refusal")
    {
        CHECK_NOTHROW(BernoulliSampler{cfg_with_subsample(1.0F)});
    }
}

TEST_CASE("GossSampler: keeps top-|grad| rows and amplifies sampled rest",
          "[sampler][goss]")
{
    Config cfg{};
    cfg.sampler.top_rate   = 0.2F;
    cfg.sampler.other_rate = 0.2F;
    GossSampler s{cfg};

    // 10 rows; rows 3 and 7 have the largest |grad| -> always kept, unscaled.
    std::vector<float>    grad{0.1F, -0.2F, 0.1F,  5.0F, -0.1F,
                            0.2F, 0.1F,  -4.0F, 0.2F, -0.1F};
    std::vector<float>    hess(10, 1.0F);
    auto const            candidates = identity(10);
    std::vector<row_id_t> out(10);
    std::mt19937          rng(42);

    size_t const n = s.sample(grad, hess, rng, 0, candidates, out);
    // top 2 + 2 sampled others.
    REQUIRE(n == 4);

    bool has3 = false;
    bool has7 = false;
    for (size_t i = 0; i < n; ++i)
    {
        has3 |= out[i] == 3;
        has7 |= out[i] == 7;
        if (i > 0)
        {
            CHECK(out[i] > out[i - 1]); // ascending
        }
    }
    CHECK(has3);
    CHECK(has7);
    CHECK(grad[3] == 5.0F); // top rows unscaled
    CHECK(grad[7] == -4.0F);

    // Amplification factor (1 - 0.2) / 0.2 = 4 applied to the sampled rest.
    float const amplify = 4.0F;
    for (size_t i = 0; i < n; ++i)
    {
        row_id_t const r = out[i];
        if (r != 3 && r != 7)
        {
            CHECK(hess[r] == amplify);
        }
    }
}

TEST_CASE("GossSampler: same seed → same selection and scaling",
          "[sampler][goss][determinism]")
{
    Config cfg{};
    cfg.sampler.top_rate   = 0.3F;
    cfg.sampler.other_rate = 0.3F;
    GossSampler s{cfg};

    auto run = [&]
    {
        std::vector<float>    grad{1.0F, -2.0F, 0.5F,  3.0F, -0.1F,
                                0.2F, 1.5F,  -0.4F, 0.8F, -1.2F};
        std::vector<float>    hess(10, 1.0F);
        auto const            candidates = identity(10);
        std::vector<row_id_t> out(10);
        std::mt19937          rng(7);
        size_t const          n = s.sample(grad, hess, rng, 0, candidates, out);
        out.resize(n);
        return std::pair{out, grad};
    };
    auto const a = run();
    auto const b = run();
    CHECK(a.first == b.first);
    CHECK(a.second == b.second);
}

// The candidate list is the row universe a fit may draw from, which for a
// Dataset view is the view's rows. A sampler emits ids out of that list, never
// positions into it: grad, hess and the bins stay globally indexed.

TEST_CASE("AllRowsSampler: copies the candidate list verbatim",
          "[sampler][all_rows][candidates]")
{
    AllRowsSampler              s{Config{}};
    std::vector<row_id_t> const candidates{7, 3, 3, 900, 42};
    std::vector<row_id_t>       out(candidates.size());
    std::mt19937                rng(0);
    size_t const                n = s.sample({}, {}, rng, 0, candidates, out);
    REQUIRE(n == candidates.size());
    CHECK(out == candidates);
}

// Square brackets in a name are tag syntax to Catch2 and corrupt ctest's
// discovered test list, so the range is spelled out.
TEST_CASE("BernoulliSampler: draws out of the candidates, not the whole range",
          "[sampler][bernoulli][candidates]")
{
    constexpr size_t      n_candidates = 10000;
    std::vector<row_id_t> candidates(n_candidates);
    // Row ids spread over a plane 7x the candidate count: an emitted position
    // would land outside the list and the membership check would catch it.
    for (size_t i = 0; i < n_candidates; ++i)
    {
        candidates[i] = static_cast<row_id_t>((i * 7) + 3);
    }
    BernoulliSampler      s{cfg_with_subsample(0.5F)};
    std::vector<row_id_t> out(n_candidates);
    std::mt19937          rng(42);
    size_t const          n = s.sample({}, {}, rng, 0, candidates, out);

    // Same 5-sigma envelope as the identity case: the draw is per candidate.
    CHECK(static_cast<int>(n) >= 4750);
    CHECK(static_cast<int>(n) <= 5250);
    for (size_t i = 0; i < n; ++i)
    {
        CHECK(is_member(candidates, out[i]));
        if (i > 0)
        {
            CHECK(out[i] > out[i - 1]); // candidate order, which is ascending
        }
    }
}

TEST_CASE("BernoulliSampler: subsample=1.0 over candidates copies the list",
          "[sampler][bernoulli][candidates]")
{
    BernoulliSampler            s{cfg_with_subsample(1.0F)};
    std::vector<row_id_t> const candidates{4, 5, 6, 99, 100};
    std::vector<row_id_t>       out(candidates.size());
    std::mt19937                rng(0);
    size_t const                n = s.sample({}, {}, rng, 0, candidates, out);
    REQUIRE(n == candidates.size());
    CHECK(out == candidates);
}

TEST_CASE("GossSampler: ranks and amplifies the candidate rows",
          "[sampler][goss][candidates]")
{
    Config cfg{};
    cfg.sampler.top_rate   = 0.2F;
    cfg.sampler.other_rate = 0.2F;
    GossSampler s{cfg};

    // 10 candidates scattered through a 32-row plane. Every non-candidate row
    // carries the largest |grad| in the array: a ranking that read positions as
    // row ids would pick them up, and an amplify that wrote positions would
    // scale them.
    std::vector<row_id_t> const candidates{2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
    std::vector<float>          grad(32, 100.0F);
    std::vector<float>          hess(32, 1.0F);
    std::vector<float> const small{0.1F, -0.2F, 0.1F, -0.1F, 0.2F, 0.1F, 0.2F, -0.1F};
    size_t                   k = 0;
    for (row_id_t const r : candidates)
    {
        grad[r] = r == 7 ? 5.0F : (r == 19 ? -4.0F : small[k++ % small.size()]);
    }

    std::vector<row_id_t> out(candidates.size());
    std::mt19937          rng(42);
    size_t const          n = s.sample(grad, hess, rng, 0, candidates, out);
    REQUIRE(n == 4); // top 2 + 2 sampled others

    bool has7  = false;
    bool has19 = false;
    for (size_t i = 0; i < n; ++i)
    {
        CHECK(is_member(candidates, out[i]));
        has7 |= out[i] == 7;
        has19 |= out[i] == 19;
        if (i > 0)
        {
            CHECK(out[i] > out[i - 1]);
        }
    }
    CHECK(has7);
    CHECK(has19);
    CHECK(grad[7] == 5.0F); // top rows unscaled
    CHECK(grad[19] == -4.0F);

    float const amplify = 4.0F; // (1 - 0.2) / 0.2
    for (size_t i = 0; i < n; ++i)
    {
        row_id_t const r = out[i];
        if (r != 7 && r != 19)
        {
            CHECK(hess[r] == amplify);
        }
    }
    // Rows outside the candidate list are untouched, high |grad| and all.
    for (row_id_t r = 0; r < 32; ++r)
    {
        if (!is_member(candidates, r))
        {
            CHECK(grad[r] == 100.0F);
            CHECK(hess[r] == 1.0F);
        }
    }
}

TEST_CASE("GossSampler: a repeated candidate weighs like its materialized copies",
          "[sampler][goss][candidates]")
{
    Config cfg{};
    cfg.sampler.top_rate   = 0.2F;
    cfg.sampler.other_rate = 0.5F;
    GossSampler s{cfg};

    std::vector<row_id_t> const candidates{0, 0, 0, 1, 1, 1, 2, 2, 3, 3};
    std::vector<float> const    row_grad{5.0F, -0.5F, 0.3F, -0.2F};
    auto const                  kept_mass = [&](std::vector<float> const    &grad,
                               std::vector<row_id_t> const &out, bool by_position)
    {
        std::vector<double> mass(row_grad.size(), 0.0);
        for (row_id_t const id : out)
        {
            row_id_t const r = by_position ? candidates[id] : id;
            mass[r] += grad[id];
        }
        return mass;
    };

    for (unsigned seed = 0; seed < 32; ++seed)
    {
        std::vector<float>    view_grad = row_grad;
        std::vector<float>    view_hess(row_grad.size(), 1.0F);
        std::vector<row_id_t> view_out(candidates.size());
        std::mt19937          view_rng(seed);
        view_out.resize(
            s.sample(view_grad, view_hess, view_rng, 0, candidates, view_out));

        std::vector<float> copy_grad(candidates.size());
        std::ranges::transform(candidates, copy_grad.begin(),
                               [&](row_id_t r) { return row_grad[r]; });
        std::vector<float>    copy_hess(candidates.size(), 1.0F);
        std::vector<row_id_t> copy_out(candidates.size());
        std::mt19937          copy_rng(seed);
        copy_out.resize(s.sample(copy_grad, copy_hess, copy_rng, 0,
                                 identity(candidates.size()), copy_out));

        REQUIRE(view_out.size() == copy_out.size());
        auto const view_mass = kept_mass(view_grad, view_out, false);
        auto const copy_mass = kept_mass(copy_grad, copy_out, true);
        for (size_t r = 0; r < row_grad.size(); ++r)
        {
            CHECK_THAT(view_mass[r], Catch::Matchers::WithinRel(copy_mass[r], 1e-6));
        }
    }
}

TEST_CASE("GossSampler: invalid rates throw ConfigError", "[sampler][goss][config]")
{
    Config bad{};
    bad.sampler.top_rate   = 0.9F;
    bad.sampler.other_rate = 0.5F; // sum > 1
    CHECK_THROWS_AS(GossSampler{bad}, ConfigError);

    Config zero{};
    zero.sampler.top_rate   = 0.0F;
    zero.sampler.other_rate = 0.1F;
    CHECK_THROWS_AS(GossSampler{zero}, ConfigError);
}

// The traits decide, at compile time, whether the booster may skip the
// per-tree refill and whether a fit may keep its gradients on the device.
// Getting either wrong for a new sampler is silent: the fit still runs and
// the model is simply different, so pin them here rather than trusting the
// five call sites to be edited together.
static_assert(sampler_traits<AllRowsSampler>::copies_view_verbatim,
              "AllRowsSampler emits the view unchanged; the fast descriptor "
              "paths read the view directly and depend on it");
static_assert(!sampler_traits<AllRowsSampler>::reads_gradients);
static_assert(!sampler_traits<BernoulliSampler>::copies_view_verbatim,
              "a Bernoulli draw is a subset, so the view's runs do not "
              "describe the row list it emits");
static_assert(!sampler_traits<BernoulliSampler>::reads_gradients,
              "the draw is gradient-blind, which is what lets a resident "
              "objective keep grad/hess on the device under sampling");
static_assert(sampler_traits<GossSampler>::reads_gradients,
              "GOSS ranks by |grad|, so the host must have them");
static_assert(!sampler_traits<GossSampler>::copies_view_verbatim);
static_assert(RowDrawSampler<BernoulliSampler>);
static_assert(
    !RowDrawSampler<AllRowsSampler> && !RowDrawSampler<GossSampler>,
    "only a sampler that states its round as a RowDraw hands one to the device");
