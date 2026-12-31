// Device-resident MSE objective tests. Compiled in every build; each case
// SKIPs at runtime unless cuda_available(). They drive the full Booster so
// the whole resident seam runs: labels + scores uploaded once, the device
// gradient kernel replacing the gh upload, and the fused route+score-update
// replacing the finalize D2H. The escape hatch (BONSAI_HOST_OBJECTIVE=1)
// forces the host objective path for a same-process A/B.
//
// The resident objective computes gradients on the device and the host
// objective computes them in float on the host, so resident and
// host-objective models match to tolerance, not bit-exactly. The ship
// contract is a four-decimal r2 match; predictions are additionally required
// to agree closely. Each path is bit-reproducible against itself.

#include "bonsai/booster.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/config/errors.hpp"
#include "bonsai/cuda/grower.hpp"
#include "bonsai/cuda/histogram_engine.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/io/model.hpp"
#include "bonsai/multi_output_booster.hpp"
#include "bonsai/objective.hpp"
#include "bonsai/registry/names.hpp"
#include "bonsai/row_draw.hpp"
#include "bonsai/row_view.hpp"
#include "bonsai/sampler.hpp"
#include "bonsai/types.hpp"
#include "test_grower_helpers.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace
{

using namespace bonsai;

struct RegData
{
    test::Built        built;
    std::vector<float> raw; // row-major, n_rows * n_features
    std::vector<float> y;
    size_t             n_rows;
    size_t             n_features;

    features_view view() const
    {
        return features_view{raw.data(), n_rows, n_features};
    }
};

// Columns 2p and 2p + 1 take one sentinel with opposite signs on the same
// rows, and those rows' signal moves, so a cut on either column sends the same
// rows apart and the two candidates score the same split.
void mirror_pairs(detail::ColumnBatch &batch, std::vector<float> &raw,
                  std::vector<float> &signal, size_t pairs, std::mt19937 &rng)
{
    constexpr float                       k_sentinel = 5.9e11F;
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    size_t const                          nf = batch.features.size();
    for (size_t p = 0; p < pairs; ++p)
    {
        for (size_t r = 0; r < signal.size(); ++r)
        {
            if (u(rng) < 0.2F)
            {
                batch.features[2 * p][r]       = -k_sentinel;
                batch.features[(2 * p) + 1][r] = k_sentinel;
                raw[(r * nf) + (2 * p)]        = -k_sentinel;
                raw[(r * nf) + (2 * p) + 1]    = k_sentinel;
                signal[r] += static_cast<float>(p + 1);
            }
        }
    }
}

// A linear-signal regression scenario with light noise: comfortably above the
// engine's device cutoff so the device path (and thus resident mode)
// really runs, and learnable enough that r2 is a meaningful sanity gate.
// `weighted` attaches non-uniform per-row weights, drawn AFTER the feature and
// label stream so the same seed yields identical features/labels with and
// without them (the "weights actually change the model" A/B relies on that).
RegData make_regression(size_t n, size_t nf, uint32_t seed, bool binary = false,
                        bool weighted = false, size_t mirrored_pairs = 0)
{
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    std::normal_distribution<float>       noise(0.0F, 0.1F);
    std::vector<float>                    coef(nf);
    for (float &c : coef)
    {
        c = (u(rng) * 2.0F) - 1.0F;
    }
    detail::ColumnBatch batch;
    batch.features.assign(nf, std::vector<float>(n));
    batch.feature_names.resize(nf);
    for (size_t j = 0; j < nf; ++j)
    {
        batch.feature_names[j] = "f" + std::to_string(j);
    }
    batch.labels.assign(n, 0.0F);
    std::vector<float> raw(n * nf);
    std::vector<float> signal(n);
    for (size_t r = 0; r < n; ++r)
    {
        float s = 0.0F;
        for (size_t j = 0; j < nf; ++j)
        {
            float const v        = u(rng);
            batch.features[j][r] = v;
            raw[(r * nf) + j]    = v;
            s += coef[j] * v;
        }
        signal[r] = s + noise(rng);
    }
    mirror_pairs(batch, raw, signal, mirrored_pairs, rng);
    if (binary)
    {
        std::vector<float> sorted = signal;
        std::ranges::sort(sorted);
        float const median = sorted[n / 2];
        for (size_t r = 0; r < n; ++r)
        {
            batch.labels[r] = signal[r] > median ? 1.0F : 0.0F;
        }
    }
    else
    {
        for (size_t r = 0; r < n; ++r)
        {
            batch.labels[r] = signal[r];
        }
    }
    if (weighted)
    {
        batch.weights.assign(n, 0.0F);
        for (size_t r = 0; r < n; ++r)
        {
            batch.weights[r] = 0.25F + (3.75F * u(rng)); // in [0.25, 4.0]
        }
    }
    std::vector<float> y(batch.labels.begin(), batch.labels.end());
    return RegData{.built      = test::build(std::move(batch)),
                   .raw        = std::move(raw),
                   .y          = std::move(y),
                   .n_rows     = n,
                   .n_features = nf};
}

// Count-valued targets for Poisson: y ~ round(exp(signal)), y >= 0. `log_rate_offset`
// shifts every log-rate, so a large positive offset lands the init score and
// the per-row scores in the clamp region (|score| > k_poisson_max_log), driving
// the device kernel's fminf/fmaxf clamp on every gradient.
RegData make_counts(size_t n, size_t nf, uint32_t seed, float log_rate_offset = 0.0F,
                    bool weighted = false)
{
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    std::vector<float>                    coef(nf);
    for (float &c : coef)
    {
        c = (u(rng) * 1.2F) - 0.4F;
    }
    detail::ColumnBatch batch;
    batch.features.assign(nf, std::vector<float>(n));
    batch.feature_names.resize(nf);
    for (size_t j = 0; j < nf; ++j)
    {
        batch.feature_names[j] = "f" + std::to_string(j);
    }
    batch.labels.assign(n, 0.0F);
    std::vector<float> raw(n * nf);
    for (size_t r = 0; r < n; ++r)
    {
        float s = 0.0F;
        for (size_t j = 0; j < nf; ++j)
        {
            float const v        = u(rng);
            batch.features[j][r] = v;
            raw[(r * nf) + j]    = v;
            s += coef[j] * v;
        }
        double const rate = std::exp(static_cast<double>(s + log_rate_offset));
        batch.labels[r]   = static_cast<float>(std::llround(rate));
    }
    if (weighted)
    {
        batch.weights.assign(n, 0.0F);
        for (size_t r = 0; r < n; ++r)
        {
            batch.weights[r] = 0.25F + (3.75F * u(rng));
        }
    }
    std::vector<float> y(batch.labels.begin(), batch.labels.end());
    return RegData{.built      = test::build(std::move(batch)),
                   .raw        = std::move(raw),
                   .y          = std::move(y),
                   .n_rows     = n,
                   .n_features = nf};
}

// Two binary features carry the signal, y = 10a + 10b, and the quadrant
// a = 0, b = 1 weighs `quadrant_scale` times the others; two uniform features
// carry none.
RegData make_quadrant(size_t n, uint32_t seed, float quadrant_scale)
{
    constexpr size_t                      nf = 4;
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    std::normal_distribution<float>       noise(0.0F, 0.1F);
    detail::ColumnBatch                   batch;
    batch.features.assign(nf, std::vector<float>(n));
    batch.feature_names = {"a", "b", "c", "d"};
    batch.labels.assign(n, 0.0F);
    batch.weights.assign(n, 0.0F);
    std::vector<float> raw(n * nf);
    for (size_t r = 0; r < n; ++r)
    {
        float const                 a = u(rng) < 0.5F ? 0.0F : 1.0F;
        float const                 b = u(rng) < 0.5F ? 0.0F : 1.0F;
        std::array<float, nf> const row{a, b, u(rng), u(rng)};
        for (size_t j = 0; j < nf; ++j)
        {
            batch.features[j][r] = row[j];
            raw[(r * nf) + j]    = row[j];
        }
        batch.labels[r]    = (10.0F * a) + (10.0F * b) + noise(rng);
        float const weight = 0.25F + (3.75F * u(rng));
        batch.weights[r] = (a == 0.0F && b == 1.0F) ? quadrant_scale * weight : weight;
    }
    std::vector<float> y(batch.labels.begin(), batch.labels.end());
    return RegData{.built      = test::build(std::move(batch)),
                   .raw        = std::move(raw),
                   .y          = std::move(y),
                   .n_rows     = n,
                   .n_features = nf};
}

// The same features and labels under other per-row weights. Rebuilding from
// the batch keeps the bins, so a fit on the copy differs only by its weights.
RegData with_weights(RegData const &data, std::vector<float> weights)
{
    detail::ColumnBatch batch = data.built.batch;
    batch.weights             = std::move(weights);
    return RegData{.built      = test::build(std::move(batch)),
                   .raw        = data.raw,
                   .y          = data.y,
                   .n_rows     = data.n_rows,
                   .n_features = data.n_features};
}

Config reg_cfg()
{
    Config cfg{};
    cfg.tree_config.max_depth        = 5;
    cfg.tree_config.min_data_in_leaf = 10;
    cfg.tree_config.min_child_hess   = 1.0F;
    cfg.booster_config.learning_rate = 0.1F;
    cfg.booster_config.random_seed   = 42;
    return cfg;
}

double r2_of(std::vector<float> const &pred, std::vector<float> const &y)
{
    double mean = 0.0;
    for (float const v : y)
    {
        mean += v;
    }
    mean /= static_cast<double>(y.size());
    double ss_res = 0.0;
    double ss_tot = 0.0;
    for (size_t i = 0; i < y.size(); ++i)
    {
        double const d = static_cast<double>(y[i]) - pred[i];
        ss_res += d * d;
        double const t = static_cast<double>(y[i]) - mean;
        ss_tot += t * t;
    }
    return 1.0 - (ss_res / ss_tot);
}

float max_abs_diff(std::vector<float> const &a, std::vector<float> const &b)
{
    float m = 0.0F;
    for (size_t i = 0; i < a.size(); ++i)
    {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

// Emits the observed resident-vs-host deltas so the campaign A/B can quote
// exact numbers; printed unconditionally, not only on assertion failure.
void report(char const *tag, std::vector<float> const &host,
            std::vector<float> const &res, std::vector<float> const &y)
{
    double const rh = r2_of(host, y);
    double const rr = r2_of(res, y);
    std::fprintf(stderr,
                 "[resident] %-10s r2_host=%.6f r2_res=%.6f dr2=%.2e "
                 "max_pred_diff=%.5f\n",
                 tag, rh, rr, std::abs(rh - rr),
                 static_cast<double>(max_abs_diff(host, res)));
}

// Fit `iters` rounds and predict on `data`. host_forced sets the escape hatch
// so the host objective path runs even for an otherwise-eligible booster.
template <typename BoosterT>
std::vector<float> fit_predict(Config const &cfg, RegData const &data, size_t iters,
                               bool host_forced)
{
    test::ScopedEnv const host = test::host_objective(host_forced);
    BoosterT              booster{cfg};
    for (size_t i = 0; i < iters; ++i)
    {
        booster.update_one_iter(data.built.ds);
    }
    std::vector<float> pred(data.n_rows);
    booster.predict(data.view(), floats_out{pred});
    return pred;
}

// The largest prediction gap between a one-round fit and its host-forced
// twin.
template <typename BoosterT> float one_round_gap(Config const &cfg, RegData const &data)
{
    return max_abs_diff(fit_predict<BoosterT>(cfg, data, 1, true),
                        fit_predict<BoosterT>(cfg, data, 1, false));
}

// The same fit down each objective path: the host objective forced, then the
// resident one.
struct BothPaths
{
    std::vector<float> host;
    std::vector<float> res;
};

// Fits `iters` rounds down each path, host first, and reports their gap
// under `tag`.
template <typename BoosterT>
BothPaths fit_both_paths(char const *tag, Config const &cfg, RegData const &data,
                         size_t iters)
{
    BothPaths both{.host = fit_predict<BoosterT>(cfg, data, iters, true),
                   .res  = fit_predict<BoosterT>(cfg, data, iters, false)};
    report(tag, both.host, both.res, data.y);
    return both;
}

// The contract between the two paths: r2 within `r2_margin`, and every
// prediction within `max_diff`.
void require_paths_agree(BothPaths const &both, std::vector<float> const &y,
                         double r2_margin, float max_diff)
{
    REQUIRE(r2_of(both.res, y) == Catch::Approx(r2_of(both.host, y)).margin(r2_margin));
    REQUIRE(max_abs_diff(both.host, both.res) < max_diff);
}

template <typename G, typename BoosterT = Booster<MSEObjective, G, AllRowsSampler>>
std::vector<uint8_t> fit_bytes_on(Dataset const &ds, Config cfg, RegData const &data,
                                  size_t iters, bool host_forced)
{
    cfg.dispatch.grower_name   = std::string{impl_name<G>::value};
    test::ScopedEnv const host = test::host_objective(host_forced);
    BoosterT              booster{cfg};
    for (size_t i = 0; i < iters; ++i)
    {
        booster.update_one_iter(ds);
    }
    return io::save_booster_bytes(booster, data.built.mappers, cfg);
}

template <typename G, typename BoosterT = Booster<MSEObjective, G, AllRowsSampler>>
std::vector<uint8_t> fit_bytes(Config const &cfg, RegData const &data, size_t iters,
                               bool host_forced)
{
    return fit_bytes_on<G, BoosterT>(data.built.ds, cfg, data, iters, host_forced);
}

// A booster fit through `view` rather than over the whole plane, predicted on
// every row so the caller can score whichever subset it cares about.
template <typename BoosterT>
std::vector<float> fit_view(Config const &cfg, RegData const &data, RowView rows,
                            size_t iters, bool host_forced)
{
    test::ScopedEnv const host   = test::host_objective(host_forced);
    Dataset const         viewed = data.built.ds.with_rows(std::move(rows));
    BoosterT              booster{cfg};
    for (size_t i = 0; i < iters; ++i)
    {
        booster.update_one_iter(viewed);
    }
    std::vector<float> pred(data.n_rows);
    booster.predict(data.view(), floats_out{pred});
    return pred;
}

template <typename G> void require_reproducible(Config const &cfg, RegData const &data)
{
    for (bool const host_forced : {false, true})
    {
        auto const first = fit_bytes<G>(cfg, data, 40, host_forced);
        for (int rep = 0; rep < 2; ++rep)
        {
            REQUIRE(fit_bytes<G>(cfg, data, 40, host_forced) == first);
        }
    }
}

// A leaf-budget config for the leaf plane: best-first growth stopped by the
// budget rather than the depth cap, which is the shape the slot pool sizes
// itself from.
Config leaf_cfg()
{
    Config cfg                 = reg_cfg();
    cfg.tree_config.max_leaves = 24;
    return cfg;
}

template <typename G> using MseBooster = Booster<MSEObjective, G, AllRowsSampler>;
template <typename G>
using MseBernoulliBooster = Booster<MSEObjective, G, BernoulliSampler>;
template <typename G>
using LogLossBooster = Booster<LogLossObjective, G, AllRowsSampler>;
template <typename G>
using LogLossBernoulliBooster = Booster<LogLossObjective, G, BernoulliSampler>;
template <typename G>
using PoissonBooster                     = Booster<PoissonObjective, G, AllRowsSampler>;
template <typename G> using MaeBooster   = Booster<MAEObjective, G, AllRowsSampler>;
template <typename G> using HuberBooster = Booster<HuberObjective, G, AllRowsSampler>;
template <typename G>
using QuantileBooster = Booster<QuantileObjective, G, AllRowsSampler>;

} // namespace

// INVARIANT: device-objective-formula-matches-host
// The device gradient and hessian kernels must stay numerically identical to
// src/objective.cpp's host formulas. Device-resident training reads them every
// round with no host cross-check, so a divergence shows up only as a quality
// difference. This suite is the cross-check: MSE, LogLoss and Poisson, on both
// the depthwise and levelwise planes, against the same fit with the host
// objective forced; the renewal objectives have their own pin below.
TEST_CASE("Resident MSE matches host-objective GPU (depthwise)",
          "[cuda][resident][invariant]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 11);
    auto const cfg  = reg_cfg();
    auto const both =
        fit_both_paths<MseBooster<CudaDepthwiseGrower>>("depthwise", cfg, data, 40);

    // Both paths build histograms and root sums on the device (identity fit),
    // so the only divergence is atomic-add ordering: r2 holds to four decimals.
    REQUIRE(r2_of(both.res, data.y) > 0.9);
    require_paths_agree(both, data.y, 1e-4, 2e-2F);
}

TEST_CASE("Resident MSE matches host-objective GPU (levelwise)", "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 13);
    auto const cfg  = reg_cfg();
    auto const both =
        fit_both_paths<MseBooster<CudaObliviousGrower>>("levelwise", cfg, data, 40);

    REQUIRE(r2_of(both.res, data.y) > 0.9);
    require_paths_agree(both, data.y, 1e-4, 2e-2F);
}

TEST_CASE("Resident MSE reaches a reasonable multi-tree r2", "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 17);
    auto const cfg  = reg_cfg();
    auto const res = fit_predict<MseBooster<CudaDepthwiseGrower>>(cfg, data, 80, false);
    INFO("resident r2=" << r2_of(res, data.y));
    REQUIRE(r2_of(res, data.y) > 0.95);
}

TEST_CASE("Resident MSE warm-starts from loaded trees (depthwise)", "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 19);
    auto const cfg  = reg_cfg();

    // A base model to warm-start from; both continuations reload it and add
    // rounds, one host-forced and one resident, then must agree.
    MseBooster<CudaDepthwiseGrower> base{cfg};
    {
        test::ScopedEnv const host = test::host_objective(true);
        for (size_t i = 0; i < 20; ++i)
        {
            base.update_one_iter(data.built.ds);
        }
    }
    auto const  trees = base.trees();
    float const init  = base.init_score();

    auto continue_from = [&](bool host_forced)
    {
        test::ScopedEnv const           host = test::host_objective(host_forced);
        MseBooster<CudaDepthwiseGrower> b{cfg};
        b.load_state(trees, init); // warm start: trees present, scores rebuilt
        for (size_t i = 0; i < 15; ++i)
        {
            b.update_one_iter(data.built.ds);
        }
        std::vector<float> pred(data.n_rows);
        b.predict(data.view(), floats_out{pred});
        return pred;
    };

    auto const host = continue_from(true);
    auto const res  = continue_from(false);
    report("warmstart", host, res, data.y);
    REQUIRE(r2_of(res, data.y) == Catch::Approx(r2_of(host, data.y)).margin(1e-4));
    REQUIRE(max_abs_diff(host, res) < 2e-2F);
}

TEST_CASE("Resident MSE matches host-objective GPU under Bernoulli sampling",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data       = make_regression(8192, 6, 23);
    Config     cfg        = reg_cfg();
    cfg.sampler.subsample = 0.7F; // drop ~30% of rows per tree

    auto const both = fit_both_paths<MseBernoulliBooster<CudaDepthwiseGrower>>(
        "bernoulli", cfg, data, 40);

    // A row subset makes begin_root sum the root grad/hess differently on each
    // path: the host objective reduces on the CPU (serial), while resident
    // reduces the gathered subset on the device (blocked two-pass). That extra
    // reduction-order gap seeds the root split and compounds over rounds, so
    // this case tolerates a wider band than the identity fits above; both
    // models are equally accurate (the r2 gap stays in the third decimal).
    REQUIRE(r2_of(both.res, data.y) > 0.9);
    require_paths_agree(both, data.y, 3e-3, 0.25F);
}

TEST_CASE("Escape hatch: BONSAI_HOST_OBJECTIVE forces the host path",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 29);
    auto const cfg  = reg_cfg();
    // With the hatch set the host objective path runs (resident never arms);
    // the model still trains, and matches the resident model within tolerance.
    auto const both =
        fit_both_paths<MseBooster<CudaDepthwiseGrower>>("hatch", cfg, data, 40);
    REQUIRE(r2_of(both.host, data.y) > 0.9);
    REQUIRE(r2_of(both.host, data.y) ==
            Catch::Approx(r2_of(both.res, data.y)).margin(1e-4));
}

double accuracy_of(std::vector<float> const &pred, std::vector<float> const &y)
{
    size_t correct = 0;
    for (size_t i = 0; i < y.size(); ++i)
    {
        float const p = 1.0F / (1.0F + std::exp(-pred[i]));
        if ((p >= 0.5F ? 1.0F : 0.0F) == y[i])
        {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(y.size());
}

TEST_CASE("Resident LogLoss matches host-objective GPU (depthwise)", "[cuda][resident]")
{
    test::skip_without_cuda("resident LogLoss needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 31, /*binary=*/true);
    auto const cfg  = reg_cfg();
    // device_form_t<LogLoss> is DeviceLogLoss, so the resident sigmoid kernel
    // derives (p - y, p(1 - p)) on device; the host arm forces the CPU objective.
    auto const both =
        fit_both_paths<LogLossBooster<CudaDepthwiseGrower>>("logloss", cfg, data, 40);

    // Identity fit: both arms build histograms and root sums on device, so the
    // only divergence is the sigmoid's transcendental ulp plus atomic-add order.
    // The four-decimal r2 convention holds; predictions agree closely.
    REQUIRE(accuracy_of(both.res, data.y) > 0.9);
    require_paths_agree(both, data.y, 1e-4, 5e-2F);
}

TEST_CASE("Resident LogLoss matches host-objective GPU (levelwise)", "[cuda][resident]")
{
    test::skip_without_cuda("resident LogLoss needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 37, /*binary=*/true);
    auto const cfg  = reg_cfg();
    auto const both = fit_both_paths<LogLossBooster<CudaObliviousGrower>>(
        "logloss-ob", cfg, data, 40);

    REQUIRE(accuracy_of(both.res, data.y) > 0.9);
    require_paths_agree(both, data.y, 1e-4, 5e-2F);
}

TEST_CASE("Resident Poisson matches host-objective GPU (depthwise)", "[cuda][resident]")
{
    test::skip_without_cuda("resident Poisson needs a usable CUDA device");
    auto const data = make_counts(8192, 6, 41);
    auto const cfg  = reg_cfg();
    // device_form_t<Poisson> is DevicePoisson: the resident kernel clamps the
    // score, exponentiates, and writes (mu - y, mu) exactly as the host does.
    auto const both =
        fit_both_paths<PoissonBooster<CudaDepthwiseGrower>>("poisson", cfg, data, 40);

    REQUIRE(std::isfinite(r2_of(both.res, data.y)));
    require_paths_agree(both, data.y, 1e-4, 5e-2F);
}

TEST_CASE("Resident Poisson clamps runaway scores, parity holds at the clamp",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident Poisson needs a usable CUDA device");
    // Counts around exp(31.5): the init score log(mean) > k_poisson_max_log, so
    // every row's score sits in the clamp region from round one and the device
    // kernel's fminf/fmaxf fires each gradient. Both arms clamp to the same
    // constant, so parity holds and no score turns to inf/nan.
    auto const data           = make_counts(4096, 4, 43, /*log_rate_offset=*/31.5F);
    Config     cfg            = reg_cfg();
    cfg.tree_config.max_depth = 3;
    auto const both           = fit_both_paths<PoissonBooster<CudaDepthwiseGrower>>(
        "poisson-clamp", cfg, data, 12);

    for (float const p : both.res)
    {
        REQUIRE(std::isfinite(p));
    }
    require_paths_agree(both, data.y, 1e-3, 1e-1F);
}

TEST_CASE(
    "Resident weighted MSE matches host-objective GPU and differs from unweighted",
    "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const wdata =
        make_regression(8192, 6, 47, /*binary=*/false, /*weighted=*/true);
    auto const udata =
        make_regression(8192, 6, 47, /*binary=*/false, /*weighted=*/false);
    auto const cfg = reg_cfg();

    // Weighted resident vs weighted host: the device kernel scales (grad, hess)
    // by the resident weight, the same multiply the host arm applies on the CPU.
    auto const both =
        fit_both_paths<MseBooster<CudaDepthwiseGrower>>("wmse", cfg, wdata, 40);
    require_paths_agree(both, wdata.y, 1e-4, 2e-2F);

    // Same features/labels, no weights: the weighted model must actually differ,
    // proving the weights reached the device gradient (not silently dropped).
    auto const unweighted =
        fit_predict<MseBooster<CudaDepthwiseGrower>>(cfg, udata, 40, false);
    REQUIRE(max_abs_diff(both.res, unweighted) > 1e-3F);
}

TEST_CASE("Resident weighted LogLoss under Bernoulli sampling matches host",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident LogLoss needs a usable CUDA device");
    auto   data = make_regression(8192, 6, 53, /*binary=*/true, /*weighted=*/true);
    Config cfg  = reg_cfg();
    cfg.sampler.subsample = 0.7F; // Bernoulli row sampling on top of weights

    auto const both = fit_both_paths<LogLossBernoulliBooster<CudaDepthwiseGrower>>(
        "wlogloss-bern", cfg, data, 40);

    // Bernoulli subsets reduce differently on host (serial) vs device (blocked),
    // widening the band as the MSE-Bernoulli case documents; both stay accurate.
    REQUIRE(accuracy_of(both.res, data.y) > 0.85);
    require_paths_agree(both, data.y, 3e-3, 0.35F);
}

// ---- The leaf plane (docs/invariants.md) ------------------

TEST_CASE("Resident MSE matches host-objective GPU (leafwise)", "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 61);
    auto const cfg  = leaf_cfg();
    auto const both =
        fit_both_paths<MseBooster<CudaLeafwiseGrower>>("leafwise", cfg, data, 40);

    // Both arms build histograms and root sums on the device (identity fit), so
    // the only divergence is atomic-add ordering: the four-decimal r2 holds.
    REQUIRE(r2_of(both.res, data.y) > 0.9);
    require_paths_agree(both, data.y, 1e-4, 2e-2F);
}

TEST_CASE("Resident leafwise matches the CPU leafwise grower", "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 67);
    auto const cfg  = leaf_cfg();
    // The contract the leaf plane registered under: tolerance-equal predictions
    // against CPU leafwise, now with the objective resident too.
    auto const cpu = fit_predict<MseBooster<LeafwiseGrower<CpuHistogramEngine>>>(
        cfg, data, 40, false);
    auto const res = fit_predict<MseBooster<CudaLeafwiseGrower>>(cfg, data, 40, false);
    report("leaf-cpu", cpu, res, data.y);

    REQUIRE(r2_of(res, data.y) > 0.9);
    REQUIRE(r2_of(res, data.y) == Catch::Approx(r2_of(cpu, data.y)).margin(1e-3));
    REQUIRE(max_abs_diff(cpu, res) < 0.1F);
}

TEST_CASE("Leafwise arming refuses a leaf budget the pool cannot hold",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const         data = make_regression(8192, 6, 71);
    std::vector<float> scores(data.n_rows, 0.0F);

    // The conservative bound is decided once per fit over every feature and the
    // full leaf budget. This budget prices a pool in the hundreds of GB, beyond
    // any current device (a 96GB card holds the old 1<<20 budget), so leafwise
    // must not arm — while depthwise, whose gate is the shared-memory budget
    // alone, still does on the very same config.
    Config cfg                 = reg_cfg();
    cfg.tree_config.max_leaves = 1U << 24U;
    {
        CudaLeafwiseGrower leaf{cfg.tree_config};
        REQUIRE_FALSE(leaf.resident_begin(data.built.ds, DeviceMse{},
                                          std::span<float const>{scores}, 0.1F));
        CudaDepthwiseGrower depth{cfg.tree_config};
        REQUIRE(depth.resident_begin(data.built.ds, DeviceMse{},
                                     std::span<float const>{scores}, 0.1F));
        depth.resident_end(std::span<float>{scores});
    }
    // The positive control: the same seam arms on a budget the pool holds.
    {
        CudaLeafwiseGrower leaf{leaf_cfg().tree_config};
        REQUIRE(leaf.resident_begin(data.built.ds, DeviceMse{},
                                    std::span<float const>{scores}, 0.1F));
        leaf.resident_end(std::span<float>{scores});
    }
    // Arming refused the pool once per fit, and the per-tree open refuses it
    // again: the fit stops with the budget named instead of quietly training
    // this leaf budget on the host plane.
    REQUIRE_THROWS_AS(fit_predict<MseBooster<CudaLeafwiseGrower>>(cfg, data, 40, false),
                      ConfigError);
}

TEST_CASE("Resident leafwise matches host-objective GPU under Bernoulli sampling",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident MSE needs a usable CUDA device");
    auto const data       = make_regression(8192, 6, 73);
    Config     cfg        = leaf_cfg();
    cfg.sampler.subsample = 0.7F; // drop ~30% of rows per tree

    auto const both = fit_both_paths<MseBernoulliBooster<CudaLeafwiseGrower>>(
        "leaf-bern", cfg, data, 40);

    // Same rule the depthwise Bernoulli case documents: a row subset reduces
    // serially on the host arm and blocked on the device arm, so the band is
    // wider. Out-of-bag rows are scored by the device route+add either way.
    // The accuracy floor is lower than the identity cases': a leaf budget of
    // 24 on 70% of the rows is a smaller model, and this gate only asks that
    // the fit learned, not that it matched the full-data arm.
    REQUIRE(r2_of(both.res, data.y) > 0.85);
    require_paths_agree(both, data.y, 3e-3, 0.25F);
}

// INVARIANT: device-leaf-renewal-matches-host
// MAE, Huber and Quantile replace each leaf with a statistic of its residuals
// after the tree is built (src/objective.cpp renew_leaf). The resident path
// renews on the device: a radix selection over each leaf's residual keys,
// counted per row or summed by fixed-point weight, Huber's clamped mean, the
// monotone fence. This suite is its cross-check against the host renewal on
// all three planes, weighted and not, to the same tolerance the Newton
// objectives hold.
TEMPLATE_TEST_CASE("ResidentRenewal: renewed leaves match the host on every plane",
                   "[cuda][resident][invariant]", CudaDepthwiseGrower,
                   CudaObliviousGrower, CudaLeafwiseGrower)
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    bool const weighted = GENERATE(false, true);
    CAPTURE(weighted);
    auto const data = make_regression(8192, 6, 59, /*binary=*/false, weighted);
    Config cfg = std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    cfg.objective.huber_delta    = 0.5F;
    cfg.objective.quantile_alpha = 0.75F;
    auto const check             = [&](BothPaths const &both)
    {
        REQUIRE(r2_of(both.res, data.y) > 0.8);
        require_paths_agree(both, data.y, 1e-4, 2e-2F);
    };
    SECTION("mae")
    {
        check(fit_both_paths<MaeBooster<TestType>>("mae", cfg, data, 40));
    }
    SECTION("huber")
    {
        check(fit_both_paths<HuberBooster<TestType>>("huber", cfg, data, 40));
    }
    SECTION("quantile")
    {
        check(fit_both_paths<QuantileBooster<TestType>>("quantile", cfg, data, 40));
    }
}

// INVARIANT: device-weighted-renewal-selects-as-host
// A weighted renewal on the device sums each row's weight as a fixed-point
// integer at a power-of-two scale per leaf and evaluates the host's rank
// predicate on those exact sums. The scale cancels in the predicate, so where
// every weight is exact on the grid the device selects the element the host
// selects, ties included. One round isolates the rule: from round two on the
// resident and host gradients drift apart at rounding level for reasons the
// renewal does not own. Huber's correction is a double sum in partition
// order on the host, so it holds to a tolerance, not to the bit.
TEMPLATE_TEST_CASE("ResidentRenewal: a weighted fit renews leaves as the host does",
                   "[cuda][resident][invariant]", CudaDepthwiseGrower,
                   CudaObliviousGrower, CudaLeafwiseGrower)
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 61, /*binary=*/false, /*weighted=*/true);
    Config cfg = std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    cfg.objective.huber_delta    = 0.5F;
    cfg.objective.quantile_alpha = 0.75F;
    SECTION("mae")
    {
        REQUIRE(one_round_gap<MaeBooster<TestType>>(cfg, data) == 0.0F);
    }
    SECTION("quantile")
    {
        REQUIRE(one_round_gap<QuantileBooster<TestType>>(cfg, data) == 0.0F);
    }
    SECTION("huber")
    {
        REQUIRE(one_round_gap<HuberBooster<TestType>>(cfg, data) < 1e-6F);
    }
    SECTION("equal weights, where the rank lands on a row boundary")
    {
        auto const tied = with_weights(data, std::vector<float>(data.n_rows, 2.0F));
        REQUIRE(one_round_gap<MaeBooster<TestType>>(cfg, tied) == 0.0F);
        REQUIRE(one_round_gap<QuantileBooster<TestType>>(cfg, tied) == 0.0F);
    }
    SECTION("a block of zero weights")
    {
        std::vector<float> weights = data.built.batch.weights;
        std::fill(weights.begin() + 1024, weights.begin() + 3072, 0.0F);
        auto const zeroed = with_weights(data, std::move(weights));
        REQUIRE(one_round_gap<MaeBooster<TestType>>(cfg, zeroed) == 0.0F);
        REQUIRE(one_round_gap<QuantileBooster<TestType>>(cfg, zeroed) == 0.0F);
    }
    SECTION("a scattered view")
    {
        std::vector<row_id_t> ids;
        for (row_id_t r = 0; r < 8192; r += 3)
        {
            ids.push_back(r);
        }
        RowView const rows     = RowView::encode(ids, data.n_rows);
        auto const    view_gap = [&]<typename BoosterT>()
        {
            return max_abs_diff(fit_view<BoosterT>(cfg, data, rows, 1, true),
                                fit_view<BoosterT>(cfg, data, rows, 1, false));
        };
        REQUIRE(view_gap.template operator()<MaeBooster<TestType>>() == 0.0F);
        REQUIRE(view_gap.template operator()<QuantileBooster<TestType>>() == 0.0F);
    }
}

TEMPLATE_TEST_CASE("ResidentRenewal: unit weights renew as no weights",
                   "[cuda][resident]", CudaDepthwiseGrower, CudaObliviousGrower,
                   CudaLeafwiseGrower)
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const plain = make_regression(8192, 6, 67);
    auto const ones  = with_weights(plain, std::vector<float>(plain.n_rows, 1.0F));
    Config cfg = std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    cfg.objective.quantile_alpha = 0.75F;
    auto const gap               = [&]<typename BoosterT>()
    {
        return max_abs_diff(fit_predict<BoosterT>(cfg, plain, 1, false),
                            fit_predict<BoosterT>(cfg, ones, 1, false));
    };
    REQUIRE(gap.template operator()<MaeBooster<TestType>>() == 0.0F);
    REQUIRE(gap.template operator()<QuantileBooster<TestType>>() == 0.0F);
}

TEST_CASE("ResidentRenewal: a leaf of zero-weight rows keeps the grower's value",
          "[cuda][resident][edge]")
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const data                = make_quadrant(8192, 89, 0.0F);
    Config     cfg                 = reg_cfg();
    cfg.tree_config.max_depth      = 2;
    cfg.tree_config.min_child_hess = 0.0F;
    // An oblivious level splits every node on one cut, so the cut that pays in
    // one node isolates the weightless quadrant (a = 0, b = 1) in the other.
    for (bool const host_forced : {true, false})
    {
        CAPTURE(host_forced);
        test::ScopedEnv const           host = test::host_objective(host_forced);
        MaeBooster<CudaObliviousGrower> booster{cfg};
        booster.update_one_iter(data.built.ds);
        std::vector<float> pred(data.n_rows);
        booster.predict(data.view(), floats_out{pred});
        size_t weightless = 0;
        for (size_t r = 0; r < data.n_rows; ++r)
        {
            if (data.built.batch.weights[r] == 0.0F)
            {
                ++weightless;
                REQUIRE(pred[r] == booster.device_plan_input(0).init_score);
            }
        }
        REQUIRE(weightless > 0);
    }
}

TEST_CASE("ResidentRenewal: a leaf far lighter than the plane renews as the host does",
          "[cuda][resident][edge]")
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const data                = make_quadrant(8192, 103, std::ldexp(1.0F, -100));
    Config     cfg                 = reg_cfg();
    cfg.tree_config.max_depth      = 2;
    cfg.tree_config.min_child_hess = 0.0F;
    cfg.objective.quantile_alpha   = 0.75F;
    // The quadrant a = 0, b = 1 becomes its own oblivious leaf with weights
    // about 2^100 below the plane's largest. A fixed-point grid scaled from the
    // plane would round every one of them to the same unit and select the
    // unweighted quantile there.
    REQUIRE(one_round_gap<MaeBooster<CudaObliviousGrower>>(cfg, data) == 0.0F);
    REQUIRE(one_round_gap<QuantileBooster<CudaObliviousGrower>>(cfg, data) == 0.0F);
}

TEST_CASE("ResidentRenewal: a weighted renewal fit renews on the device",
          "[cuda][resident][fit]")
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 83, /*binary=*/false, /*weighted=*/true);
    auto const cfg  = reg_cfg();
    // Every other weighted pin would also pass on a fit routed back to the
    // host. Resident and host fits drift apart at rounding level from round
    // two, so after 20 rounds a fit that armed the device differs from its
    // host-forced twin.
    auto const on_device = [&]<typename BoosterT>()
    {
        return max_abs_diff(fit_predict<BoosterT>(cfg, data, 20, false),
                            fit_predict<BoosterT>(cfg, data, 20, true)) > 0.0F;
    };
    REQUIRE(on_device.template operator()<MaeBooster<CudaDepthwiseGrower>>());
    REQUIRE(on_device.template operator()<HuberBooster<CudaDepthwiseGrower>>());
    REQUIRE(on_device.template operator()<QuantileBooster<CudaObliviousGrower>>());
}

TEMPLATE_TEST_CASE("ResidentRenewal: a weighted fit serializes to identical bytes",
                   "[cuda][resident]", CudaDepthwiseGrower, CudaObliviousGrower,
                   CudaLeafwiseGrower)
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const data = make_regression(8192, 6, 97, /*binary=*/false, /*weighted=*/true);
    Config cfg = std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    auto const same_twice = [&]<typename BoosterT>(char const *objective)
    {
        cfg.dispatch.objective_name = objective;
        return fit_bytes<TestType, BoosterT>(cfg, data, 20, false) ==
               fit_bytes<TestType, BoosterT>(cfg, data, 20, false);
    };
    REQUIRE(same_twice.template operator()<MaeBooster<TestType>>("mae"));
    REQUIRE(same_twice.template operator()<HuberBooster<TestType>>("huber"));
    REQUIRE(same_twice.template operator()<QuantileBooster<TestType>>("quantile"));
}

TEST_CASE("ResidentRenewal: a weighted K-target fit renews leaves as the host does",
          "[cuda][resident][fit]")
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const         data = make_regression(8192, 6, 101, /*binary=*/false,
                                              /*weighted=*/true);
    constexpr size_t   k    = 2;
    std::vector<float> block(data.n_rows * k);
    for (size_t r = 0; r < data.n_rows; ++r)
    {
        block[(r * k) + 0] = data.y[r];
        block[(r * k) + 1] = (2.0F * data.raw[r * data.n_features]) - data.y[r];
    }
    Dataset const wide = Dataset::bin(data.view(), block, data.built.mappers, {},
                                      nullptr, data.built.batch.weights);
    REQUIRE(wide.n_targets() == k);
    Config cfg                   = reg_cfg();
    cfg.objective.n_targets      = k;
    cfg.objective.quantile_alpha = 0.75F;
    auto const fit_wide          = [&]<typename Obj>(bool host_forced)
    {
        test::ScopedEnv const host = test::host_objective(host_forced);
        MultiOutputBooster<Obj, CudaDepthwiseGrower, AllRowsSampler> booster{cfg};
        booster.update_one_iter(wide);
        std::vector<float> pred(data.n_rows * k);
        booster.predict(data.view(), floats_out{pred});
        return pred;
    };
    auto const gap = [&]<typename Obj>()
    {
        return max_abs_diff(fit_wide.template operator()<Obj>(true),
                            fit_wide.template operator()<Obj>(false));
    };
    REQUIRE(gap.template operator()<MAEObjective>() == 0.0F);
    REQUIRE(gap.template operator()<QuantileObjective>() == 0.0F);
}

TEST_CASE("ResidentRenewal: a renewed leaf clamps into its monotone fence",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const data                      = make_regression(8192, 6, 73);
    Config     cfg                       = reg_cfg();
    cfg.tree_config.monotone_constraints = {+1, 0, 0, 0, 0, 0};
    auto const both =
        fit_both_paths<MaeBooster<CudaDepthwiseGrower>>("mae-fence", cfg, data, 40);
    require_paths_agree(both, data.y, 1e-4, 2e-2F);
}

TEST_CASE("ResidentRenewal: an oblivious monotone fit stays on the host",
          "[cuda][resident]")
{
    test::skip_without_cuda("resident renewal needs a usable CUDA device");
    auto const data                      = make_regression(8192, 6, 79);
    Config     cfg                       = reg_cfg();
    cfg.tree_config.monotone_constraints = {+1, 0, 0, 0, 0, 0};
    // The host reprojects the renewed leaf table onto the monotone lattice, a
    // step the device epilogue does not carry, so the booster never arms: the
    // escape hatch has nothing to toggle and the two models are identical bytes.
    auto const def = fit_predict<MaeBooster<CudaObliviousGrower>>(cfg, data, 20, false);
    auto const forced =
        fit_predict<MaeBooster<CudaObliviousGrower>>(cfg, data, 20, true);
    REQUIRE(max_abs_diff(def, forced) == 0.0F);
}

TEST_CASE("Resident labels follow the Dataset, not the shared ingest plane",
          "[cuda][resident][ingest]")
{
    test::skip_without_cuda("resident label keying needs a usable CUDA device");
    auto const data  = make_regression(8192, 6, 23);
    auto       plane = cuda_ingest(data.built.batch, data.built.mappers);
    REQUIRE(plane != nullptr);

    // Two Datasets over ONE plane with negated labels. The plane carries bins
    // only, so the device's dataset key is what tells the two apart; a key
    // left stale by the adopted path makes the second fit reuse the first
    // one's uploaded labels and chase the wrong target.
    detail::ColumnBatch flipped = data.built.batch;
    for (float &v : flipped.labels)
    {
        v = -v;
    }
    Dataset const ds_a = Dataset::bin(data.built.batch, data.built.mappers, {}, plane);
    Dataset const ds_b = Dataset::bin(flipped, data.built.mappers, {}, plane);
    REQUIRE(ds_a.ingest_plane() == ds_b.ingest_plane());
    std::vector<float> const y_b(flipped.labels.begin(), flipped.labels.end());

    auto const            cfg  = reg_cfg();
    test::ScopedEnv const host = test::host_objective(false);

    // Control: ds_b on its own booster, so its key is written on first adopt.
    MseBooster<CudaDepthwiseGrower> control{cfg};
    for (size_t i = 0; i < 60; ++i)
    {
        control.update_one_iter(ds_b);
    }
    std::vector<float> control_pred(data.n_rows);
    control.predict(data.view(), floats_out{control_pred});
    REQUIRE(r2_of(control_pred, y_b) > 0.9);

    // One booster is one engine and one device context: the switch to ds_b
    // re-arms resident mode against a plane the context already adopted.
    MseBooster<CudaDepthwiseGrower> booster{cfg};
    booster.update_one_iter(ds_a);
    for (size_t i = 0; i < 60; ++i)
    {
        booster.update_one_iter(ds_b);
    }
    std::vector<float> pred(data.n_rows);
    booster.predict(data.view(), floats_out{pred});

    // Fitting ds_a's labels while ds_b's were asked for drives r2 against
    // ds_b's target well below zero; a correct key leaves it near the control.
    INFO("switched r2=" << r2_of(pred, y_b)
                        << " control r2=" << r2_of(control_pred, y_b));
    CHECK(r2_of(pred, y_b) > 0.8);
}

// A view fits a subset of the plane. The resident epilogue used to be the
// reason a view was refused residency outright, which cost it the host
// values/leaf_ids allocation and the unsampled routing on every tree; the
// epilogue now walks the view's rows instead of the plane's. These cases are
// the parity that buys: same rows, same target, resident against host.
namespace
{

// r2 over just the rows a view covers: a model fit on a subset is only owed
// accuracy there, and averaging in rows it never saw would hide the signal.
double r2_over(std::vector<float> const &pred, std::vector<float> const &y,
               std::span<row_id_t const> rows)
{
    double mean = 0.0;
    for (row_id_t const r : rows)
    {
        mean += y[r];
    }
    mean /= static_cast<double>(rows.size());
    double ss_res = 0.0;
    double ss_tot = 0.0;
    for (row_id_t const r : rows)
    {
        double const d = static_cast<double>(y[r]) - pred[r];
        ss_res += d * d;
        double const t = static_cast<double>(y[r]) - mean;
        ss_tot += t * t;
    }
    return 1.0 - (ss_res / ss_tot);
}

} // namespace

TEST_CASE("Resident MSE matches host-objective GPU on a contiguous view",
          "[cuda][resident][view]")
{
    test::skip_without_cuda("resident views need a usable CUDA device");
    auto const            data = make_regression(8192, 6, 29);
    auto const            cfg  = reg_cfg();
    std::vector<row_id_t> ids(4096);
    std::iota(ids.begin(), ids.end(), row_id_t{1024});
    RowView const rows = RowView::encode(ids, data.n_rows);
    REQUIRE(rows.is_identity() == false);

    auto const host =
        fit_view<MseBooster<CudaDepthwiseGrower>>(cfg, data, rows, 40, true);
    auto const res =
        fit_view<MseBooster<CudaDepthwiseGrower>>(cfg, data, rows, 40, false);
    INFO("view r2 host=" << r2_over(host, data.y, ids)
                         << " resident=" << r2_over(res, data.y, ids));
    REQUIRE(r2_over(res, data.y, ids) > 0.9);
    REQUIRE(r2_over(res, data.y, ids) ==
            Catch::Approx(r2_over(host, data.y, ids)).margin(1e-4));
}

TEST_CASE("Resident MSE matches host-objective GPU on a scattered view",
          "[cuda][resident][view]")
{
    test::skip_without_cuda("resident views need a usable CUDA device");
    auto const            data = make_regression(8192, 6, 31);
    auto const            cfg  = reg_cfg();
    std::vector<row_id_t> ids;
    for (row_id_t r = 0; r < 8192; r += 3)
    {
        ids.push_back(r);
    }
    RowView const rows = RowView::encode(ids, data.n_rows);

    auto const host =
        fit_view<MseBooster<CudaDepthwiseGrower>>(cfg, data, rows, 40, true);
    auto const res =
        fit_view<MseBooster<CudaDepthwiseGrower>>(cfg, data, rows, 40, false);
    INFO("view r2 host=" << r2_over(host, data.y, ids)
                         << " resident=" << r2_over(res, data.y, ids));
    REQUIRE(r2_over(res, data.y, ids) > 0.9);
    REQUIRE(r2_over(res, data.y, ids) ==
            Catch::Approx(r2_over(host, data.y, ids)).margin(1e-4));
}

TEST_CASE("A resident view leaves the scores of rows outside it alone",
          "[cuda][resident][view]")
{
    test::skip_without_cuda("resident views need a usable CUDA device");
    auto const            data = make_regression(8192, 6, 37);
    auto const            cfg  = reg_cfg();
    std::vector<row_id_t> ids(4096);
    std::iota(ids.begin(), ids.end(), row_id_t{0});
    RowView const rows = RowView::encode(ids, data.n_rows);

    // The epilogue is the only writer of resident scores. If it walked the
    // plane rather than the view it would fold this tree into rows the fit
    // never saw, and the two halves would drift together instead of apart.
    auto const res =
        fit_view<MseBooster<CudaDepthwiseGrower>>(cfg, data, rows, 40, false);
    std::vector<row_id_t> outside(4096);
    std::iota(outside.begin(), outside.end(), row_id_t{4096});
    INFO("inside r2=" << r2_over(res, data.y, ids)
                      << " outside r2=" << r2_over(res, data.y, outside));
    REQUIRE(r2_over(res, data.y, ids) > 0.9);
}

namespace
{

// The saved fits over `viewed` and over its rows gathered into a plane of
// their own, which a view promises are one model.
template <typename G>
void require_fits_as_its_copy(Dataset const &viewed, RegData const &data,
                              bool host_forced)
{
    CAPTURE(host_forced);
    Config const  cfg    = std::same_as<G, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    Dataset const copied = viewed.materialize();
    REQUIRE(copied.plane_n_rows() == viewed.view_n_rows());
    REQUIRE(fit_bytes_on<G>(viewed, cfg, data, 40, host_forced) ==
            fit_bytes_on<G>(copied, cfg, data, 40, host_forced));
}

} // namespace

// INVARIANT: device-view-fits-as-its-copy
// A device tree's fixed-point scale follows the rows the Dataset selects,
// their count and their largest gradient and hessian, not the plane's. A fit
// on a view is therefore the fit on those rows gathered into a plane of their
// own, byte for byte, under the resident objective and under the host's. The
// rows left out here carry labels a million times larger: a scale read off
// the plane would spend its bits on them, and where two columns cut the same
// rows the tie would break one way on the view and the other on the copy.
TEMPLATE_TEST_CASE("CudaGrowers: a view fits as a copy of its rows",
                   "[cuda][resident][view][invariant]", CudaDepthwiseGrower,
                   CudaObliviousGrower, CudaLeafwiseGrower)
{
    test::skip_without_cuda("a view fit needs a usable CUDA device");
    constexpr row_id_t k_first_left_out = 24576;
    auto const         data   = make_regression(32768, 8, 173, /*binary=*/false,
                                                /*weighted=*/true, /*mirrored_pairs=*/3);
    std::vector<float> labels = data.y;
    for (size_t r = k_first_left_out; r < labels.size(); ++r)
    {
        labels[r] *= 1e6F;
    }
    std::vector<row_id_t> ids;
    for (row_id_t r = 0; r < k_first_left_out; r += 3)
    {
        ids.push_back(r);
    }
    Dataset const viewed =
        data.built.ds.with_labels(labels).with_rows(RowView::encode(ids, data.n_rows));
    require_fits_as_its_copy<TestType>(viewed, data, GENERATE(false, true));
}

// INVARIANT: device-view-scores-a-repeated-row-once
// A view may name a row more than once, as a bootstrap does. Each copy counts
// in the histograms, and the row's resident score moves once a tree: the
// device adds a finished tree over the rows the view names, each one time,
// where adding over the list lets two threads write one score and the fit
// stops repeating itself.
TEMPLATE_TEST_CASE("CudaGrowers: a view naming a row twice fits as a copy of its rows",
                   "[cuda][resident][view][invariant]", CudaDepthwiseGrower,
                   CudaObliviousGrower, CudaLeafwiseGrower)
{
    test::skip_without_cuda("a view fit needs a usable CUDA device");
    auto const   data = make_regression(32768, 8, 179, /*binary=*/false,
                                        /*weighted=*/true, /*mirrored_pairs=*/3);
    std::mt19937 rng(7);
    std::uniform_int_distribution<row_id_t> row(0, 16383);
    std::vector<row_id_t>                   ids(12000);
    std::ranges::generate(ids, [&] { return row(rng); });
    Dataset const viewed = data.built.ds.with_rows(RowView::encode(ids, data.n_rows));
    require_fits_as_its_copy<TestType>(viewed, data, GENERATE(false, true));
}

// INVARIANT: device-view-longer-than-its-plane
// A view may name more rows than its plane holds, as an oversampled class or
// a bootstrap larger than its source does. The level growers' partition
// writes one entry a row of the root, so its buffers follow the root's rows:
// sized by the plane, the first level of such a view wrote past them.
TEMPLATE_TEST_CASE(
    "CudaGrowers: a view longer than its plane fits as a copy of its rows",
    "[cuda][resident][view][invariant]", CudaDepthwiseGrower, CudaObliviousGrower,
    CudaLeafwiseGrower)
{
    test::skip_without_cuda("a view fit needs a usable CUDA device");
    auto const   data = make_regression(8192, 8, 181, /*binary=*/false,
                                        /*weighted=*/true, /*mirrored_pairs=*/3);
    std::mt19937 rng(11);
    std::uniform_int_distribution<row_id_t> row(0, 8191);
    std::vector<row_id_t>                   ids(3 * data.n_rows);
    std::ranges::generate(ids, [&] { return row(rng); });
    Dataset const viewed = data.built.ds.with_rows(RowView::encode(ids, data.n_rows));
    require_fits_as_its_copy<TestType>(viewed, data, GENERATE(false, true));
}

// INVARIANT: device-root-cache-holds-the-identity
// An engine keeps the root's row list on the device between trees only when
// the root is every plane row in order. A list of plane length that names
// other rows, as a bootstrap of the plane's size does, is staged from the
// host each time: restored from the cache, it grew its tree over the rows of
// whichever plane-length root the engine staged first.
TEMPLATE_TEST_CASE("CudaGrowers: a root list of plane length is staged on every tree",
                   "[cuda][edge][invariant]", CudaDepthwiseGrower, CudaObliviousGrower,
                   CudaLeafwiseGrower)
{
    test::skip_without_cuda("a device root needs a usable CUDA device");
    auto const   data = make_regression(8192, 6, 191);
    Config const cfg =
        std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    std::vector<float> grad(data.n_rows);
    std::ranges::transform(data.y, grad.begin(), [](float label) { return -label; });
    std::vector<float> const                hess(data.n_rows, 1.0F);
    std::mt19937                            rng(3);
    std::uniform_int_distribution<row_id_t> row(0, 2047);
    std::vector<row_id_t>                   drawn(data.n_rows);
    std::ranges::generate(drawn, [&] { return row(rng); });
    std::vector<row_id_t> every_row(data.n_rows);
    std::iota(every_row.begin(), every_row.end(), row_id_t{0});
    auto const tree_predictions = [&](auto const &tree)
    {
        std::vector<float> out(data.n_rows, 0.0F);
        tree.predict(data.view(), out);
        return out;
    };

    TestType   fresh{cfg.tree_config};
    auto const staged = tree_predictions(
        fresh.grow(data.built.ds, grad, hess, RowSelection{drawn}).tree);
    TestType   reused{cfg.tree_config};
    auto const whole = tree_predictions(
        reused.grow(data.built.ds, grad, hess, {every_row, {.identity = true}}).tree);
    auto const after_every_row = tree_predictions(
        reused.grow(data.built.ds, grad, hess, RowSelection{drawn}).tree);

    REQUIRE(after_every_row == staged);
    REQUIRE(whole != staged);
}

// INVARIANT: device-root-spends-its-host-rows
// A device root carries a host row list only until the engine stages it; from
// begin_root on it is a count and sums, the shape the identity root has from
// the start. A tree that ends at the root therefore stamps nothing on the
// host, which matters in resident mode: the per-row outputs are empty there,
// and a stamp over the staged rows writes past them.
TEMPLATE_TEST_CASE("Resident: a one-leaf tree on a view matches the host path",
                   "[cuda][resident][view][edge]", CudaDepthwiseGrower,
                   CudaObliviousGrower, CudaLeafwiseGrower)
{
    test::skip_without_cuda("resident views need a usable CUDA device");
    auto const data           = make_regression(4096, 6, 71);
    Config     cfg            = leaf_cfg();
    cfg.tree_config.max_depth = 0;
    std::vector<row_id_t> ids;
    for (row_id_t r = 0; r < 4096; r += 2)
    {
        ids.push_back(r);
    }
    RowView const rows = RowView::encode(ids, data.n_rows);
    REQUIRE(rows.is_identity() == false);

    auto const host = fit_view<MseBooster<TestType>>(cfg, data, rows, 3, true);
    auto const res  = fit_view<MseBooster<TestType>>(cfg, data, rows, 3, false);
    REQUIRE(max_abs_diff(host, res) < 1e-4F);
}

// The device column gather, against the host gather it replaces. The seam
// itself is covered on CPU by a fake plane in test_ingest_plane.cpp; what
// only real hardware can answer is whether the kernel writes the tiled
// layout correctly, which is why these compare cell for cell rather than
// checking an r2.
namespace
{

// Every cell of `a` equals the cell the host gather put in `b`.
void require_same_bins(Dataset const &a, Dataset const &b)
{
    REQUIRE(a.n_features() == b.n_features());
    REQUIRE(a.plane_n_rows() == b.plane_n_rows());
    for (size_t f = 0; f < a.n_features(); ++f)
    {
        for (size_t r = 0; r < a.plane_n_rows(); ++r)
        {
            REQUIRE(a.bin_at(f, r) == b.bin_at(f, r));
        }
    }
}

} // namespace

TEST_CASE("A device plane gathers a column selection itself", "[cuda][ingest][view]")
{
    test::skip_without_cuda("the device column gather needs a usable CUDA device");
    auto const data  = make_regression(4096, 10, 43);
    auto       plane = cuda_ingest(data.built.batch, data.built.mappers);
    REQUIRE(plane != nullptr);
    Dataset const dev = Dataset::bin(data.built.batch, data.built.mappers, {}, plane);

    // Three of ten: one destination tile, sources drawn from both of the
    // parent's, and deliberately out of order so a gather that ignored the
    // keep order would land somewhere visible.
    std::vector<feature_id_t> const keep = {7, 1, 4};
    require_same_bins(dev.select_features(keep), data.built.ds.select_features(keep));
}

TEST_CASE("A device column gather fills a tail tile", "[cuda][ingest][view]")
{
    test::skip_without_cuda("the device column gather needs a usable CUDA device");
    auto const data  = make_regression(4096, 10, 47);
    auto       plane = cuda_ingest(data.built.batch, data.built.mappers);
    REQUIRE(plane != nullptr);
    Dataset const dev = Dataset::bin(data.built.batch, data.built.mappers, {}, plane);

    // Nine of ten is one full tile plus a one-wide tail, which is where a
    // strip width taken from the tile rather than the feature count writes
    // past its row.
    std::vector<feature_id_t> const keep = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    require_same_bins(dev.select_features(keep), data.built.ds.select_features(keep));
}

TEST_CASE("A device column gather follows the view's rows", "[cuda][ingest][view]")
{
    test::skip_without_cuda("the device column gather needs a usable CUDA device");
    auto const data  = make_regression(4096, 10, 53);
    auto       plane = cuda_ingest(data.built.batch, data.built.mappers);
    REQUIRE(plane != nullptr);
    Dataset const dev = Dataset::bin(data.built.batch, data.built.mappers, {}, plane);

    // Scattered rows and reordered columns at once: rows renumber from zero
    // in the order the view names them, columns in the order keep names them.
    std::vector<row_id_t> ids;
    for (row_id_t r = 3; r < 4096; r += 7)
    {
        ids.push_back(r);
    }
    RowView const                   rows = RowView::encode(ids, data.n_rows);
    std::vector<feature_id_t> const keep = {9, 2};
    require_same_bins(dev.with_rows(rows).select_features(keep),
                      data.built.ds.with_rows(rows).select_features(keep));
}

// INVARIANT: cuda-training-bit-reproducible
// A device fit is bit-reproducible on one device and one build. Histogram
// cells are int64 fixed point, so every accumulation is an exact integer sum
// whatever order the atomics land in, and everything downstream of the fill
// already ran in a fixed order. Three fits of one dataset serialize to
// identical bytes on every device plane, with the device objective and with
// the host objective forced. Not claimed: cross-device, cross-toolkit, or
// host-vs-device equality, which stay tolerance-bound.
TEST_CASE("CudaGrowers: three fits of one dataset serialize to identical bytes",
          "[cuda][resident][invariant]")
{
    test::skip_without_cuda("bit reproducibility needs a usable CUDA device");
    auto const data = make_regression(16384, 8, 23);
    SECTION("depthwise")
    {
        require_reproducible<CudaDepthwiseGrower>(reg_cfg(), data);
    }
    SECTION("oblivious")
    {
        require_reproducible<CudaObliviousGrower>(reg_cfg(), data);
    }
    SECTION("leafwise")
    {
        require_reproducible<CudaLeafwiseGrower>(leaf_cfg(), data);
    }
}

// INVARIANT: device-row-draw-keeps-the-host-rows
// A drawn selection carries no row ids, so a tree grown from one can only
// have read rows the device staged itself. The scores that tree leaves on
// every row must equal, bit for bit, those of a grower handed the host list
// of the same draw: the draw kernels keep the positions RowDraw::keeps keeps,
// in order, through whole chunks, a partial last chunk, a fraction that
// empties most warps and one that fills them.
TEMPLATE_TEST_CASE("CudaGrowers: a device row draw keeps the host draw's rows",
                   "[cuda][resident][invariant]", CudaDepthwiseGrower,
                   CudaObliviousGrower, CudaLeafwiseGrower)
{
    test::skip_without_cuda("a device row draw needs a usable CUDA device");
    auto const   data = make_regression(5000, 6, 131);
    Config const cfg =
        std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    float const           fraction = GENERATE(0.7F, 0.03F, 0.999F);
    RowDraw const         draw     = RowDraw::of(42, 3, fraction);
    std::vector<row_id_t> host_rows;
    for (row_id_t row = 0; row < data.n_rows; ++row)
    {
        if (draw.has(row))
        {
            host_rows.push_back(row);
        }
    }
    auto const scores_after_one_tree = [&](RowSelection const &selection)
    {
        TestType           grower{cfg.tree_config};
        std::vector<float> scores(data.n_rows, 0.0F);
        REQUIRE(grower.resident_begin(data.built.ds, DeviceMse{},
                                      std::span<float const>{scores}, 0.1F));
        grower.grow(data.built.ds, floats_view{}, floats_view{}, selection);
        grower.resident_end(scores);
        return scores;
    };
    auto const drawn = scores_after_one_tree(RowSelection::of(draw));
    REQUIRE(drawn == scores_after_one_tree(RowSelection{host_rows}));
    REQUIRE(std::ranges::any_of(drawn, [](float score) { return score != 0.0F; }));
}

// The booster's half of the same pin: a resident fit under the bernoulli
// sampler hands the device the draw, BONSAI_HOST_SAMPLE hands it the host
// list, and the two fits are one model.
TEMPLATE_TEST_CASE("CudaGrowers: a fit drawn on the device is its host-drawn twin",
                   "[cuda][resident][fit]", CudaDepthwiseGrower, CudaObliviousGrower,
                   CudaLeafwiseGrower)
{
    test::skip_without_cuda("a device row draw needs a usable CUDA device");
    auto const data = make_regression(16384, 8, 137, /*binary=*/false,
                                      /*weighted=*/true);
    Config cfg = std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    cfg.dispatch.sampler_name            = "bernoulli";
    cfg.sampler.subsample                = 0.8F;
    cfg.tree_config.monotone_constraints = {1, 0, 0, 0, 0, 0, 0, 0};
    auto const fit                       = [&](bool host_sample)
    {
        test::ScopedEnv const host = test::host_sample(host_sample);
        return fit_bytes<TestType, MseBernoulliBooster<TestType>>(cfg, data, 20, false);
    };
    REQUIRE(fit(false) == fit(true));
}

// INVARIANT: device-mvs-draw-weighs-as-the-host-sampler
// One tree from zero scores under the squared loss: the device derives the
// gradient -y its host twin is handed. A device that scores, thresholds,
// draws and weighs a row as MvsSampler does therefore grows the tree a grower
// grows from the sampler's own rows and weighted gradients, over three runs
// with a partial last one, a derived and a stated mvs_reg, and a subsample
// that keeps most rows whole and one that keeps few.
TEMPLATE_TEST_CASE("CudaGrowers: a device MVS draw weighs as the host sampler",
                   "[cuda][resident][invariant]", CudaDepthwiseGrower,
                   CudaObliviousGrower, CudaLeafwiseGrower)
{
    test::skip_without_cuda("a device MVS draw needs a usable CUDA device");
    constexpr size_t k_round     = 3;
    constexpr float  k_tolerance = 1e-5F;
    auto const       data        = make_regression(40000, 6, 151);
    Config cfg = std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    cfg.sampler.subsample = GENERATE(0.6F, 0.05F);
    cfg.sampler.mvs_reg   = GENERATE(MvsSampler::k_reg_from_gradients, 0.5F);
    MvsSampler const sampler{cfg};
    auto const       tree_predictions = [&](auto const &tree)
    {
        std::vector<float> out(data.n_rows, 0.0F);
        tree.predict(data.view(), out);
        return out;
    };

    std::vector<float> grad(data.n_rows);
    std::ranges::transform(data.y, grad.begin(), [](float label) { return -label; });
    std::vector<float>    hess(data.n_rows, 1.0F);
    std::vector<row_id_t> plane(data.n_rows);
    std::iota(plane.begin(), plane.end(), row_id_t{0});
    std::vector<row_id_t> rows(data.n_rows);
    std::mt19937          rng(0);
    rows.resize(sampler.sample(grad, hess, rng, k_round, plane, rows));
    TestType   host_grower{cfg.tree_config};
    auto const host = tree_predictions(
        host_grower.grow(data.built.ds, grad, hess, RowSelection{rows}).tree);

    TestType           grower{cfg.tree_config};
    std::vector<float> scores(data.n_rows, 0.0F);
    REQUIRE(grower.resident_begin(data.built.ds, DeviceMse{},
                                  std::span<float const>{scores}, 0.1F));
    auto const drawn =
        tree_predictions(grower
                             .grow(data.built.ds, floats_view{}, floats_view{},
                                   RowSelection::of(*sampler.draw(k_round)))
                             .tree);
    grower.resident_end(scores);

    CAPTURE(rows.size(), max_abs_diff(host, drawn));
    REQUIRE(max_abs_diff(host, drawn) < k_tolerance);
    REQUIRE(std::ranges::any_of(drawn, [](float value) { return value != 0.0F; }));
}

// The booster's half: an MVS fit whose objective the device holds is drawn
// there, gives one model under its seed, and matches the fit whose objective
// and draw the host runs to the tolerance the all-rows twins hold, under a
// Newton objective with weights and a monotone constraint, a hessian that is
// not one, and a renewal. With the device draw forced off the round is that
// host round itself.
TEMPLATE_TEST_CASE(
    "CudaGrowers: an MVS fit drawn on the device repeats and tracks its host round",
    "[cuda][resident][fit]", CudaDepthwiseGrower, CudaObliviousGrower,
    CudaLeafwiseGrower)
{
    test::skip_without_cuda("a device MVS draw needs a usable CUDA device");
    Config cfg = std::same_as<TestType, CudaLeafwiseGrower> ? leaf_cfg() : reg_cfg();
    cfg.dispatch.sampler_name = "mvs";
    cfg.sampler.subsample     = 0.7F;
    SECTION("mse, weighted, under a monotone constraint")
    {
        using MvsBooster = Booster<MSEObjective, TestType, MvsSampler>;
        auto const data  = make_regression(40000, 8, 157, /*binary=*/false,
                                           /*weighted=*/true);
        cfg.tree_config.monotone_constraints = {1, 0, 0, 0, 0, 0, 0, 0};
        auto const first = fit_bytes<TestType, MvsBooster>(cfg, data, 20, false);
        REQUIRE(fit_bytes<TestType, MvsBooster>(cfg, data, 20, false) == first);
        require_paths_agree(fit_both_paths<MvsBooster>("mvs-mse", cfg, data, 20),
                            data.y, 1e-4, 2e-2F);

        auto const host_round = fit_bytes<TestType, MvsBooster>(cfg, data, 20, true);
        test::ScopedEnv const host_drawn = test::host_sample(true);
        REQUIRE(fit_bytes<TestType, MvsBooster>(cfg, data, 20, false) == host_round);
    }
    SECTION("logloss")
    {
        using MvsBooster = Booster<LogLossObjective, TestType, MvsSampler>;
        auto const data  = make_regression(40000, 8, 163, /*binary=*/true);
        require_paths_agree(fit_both_paths<MvsBooster>("mvs-logloss", cfg, data, 20),
                            data.y, 1e-4, 2e-2F);
    }
    SECTION("mae")
    {
        using MvsBooster = Booster<MAEObjective, TestType, MvsSampler>;
        auto const data  = make_regression(40000, 8, 167);
        require_paths_agree(fit_both_paths<MvsBooster>("mvs-mae", cfg, data, 20),
                            data.y, 1e-4, 2e-2F);
    }
}

TEST_CASE("CudaGrowers: a K-target fit drawn on the device is its host-drawn twin",
          "[cuda][resident][fit]")
{
    test::skip_without_cuda("a device row draw needs a usable CUDA device");
    auto const         data = make_regression(8192, 6, 139);
    constexpr size_t   k    = 2;
    std::vector<float> block(data.n_rows * k);
    for (size_t r = 0; r < data.n_rows; ++r)
    {
        block[(r * k) + 0] = data.y[r];
        block[(r * k) + 1] = (2.0F * data.raw[r * data.n_features]) - data.y[r];
    }
    Dataset const wide = Dataset::bin(data.view(), block, data.built.mappers, {});
    REQUIRE(wide.n_targets() == k);
    Config cfg              = reg_cfg();
    cfg.objective.n_targets = k;
    cfg.sampler.subsample   = 0.6F;
    auto const fit          = [&](bool host_sample)
    {
        test::ScopedEnv const host = test::host_sample(host_sample);
        MultiOutputBooster<MSEObjective, CudaDepthwiseGrower, BernoulliSampler> booster{
            cfg};
        for (int round = 0; round < 10; ++round)
        {
            booster.update_one_iter(wide);
        }
        std::vector<float> pred(data.n_rows * k);
        booster.predict(data.view(), floats_out{pred});
        return pred;
    };
    REQUIRE(fit(false) == fit(true));
}

namespace
{

struct ShrinkArm
{
    char const *mode;
    float       rate;
    bool        init;
};

Config shrunk(Config cfg, ShrinkArm const &arm)
{
    cfg.booster_config.model_shrink_rate = arm.rate;
    cfg.booster_config.model_shrink_mode = arm.mode;
    cfg.booster_config.model_shrink_init = arm.init;
    return cfg;
}

// The resident fit against its host-objective twin under `arm`, and proof the
// arm did shrink: the same fit at rate 0 predicts something else.
template <typename BoosterT>
void require_shrunk_paths_agree(Config const &cfg, ShrinkArm const &arm,
                                RegData const &data)
{
    auto const both = fit_both_paths<BoosterT>(arm.mode, shrunk(cfg, arm), data, 40);
    require_paths_agree(both, data.y, 1e-4, 2e-2F);
    auto const plain = fit_predict<BoosterT>(cfg, data, 40, false);
    REQUIRE(max_abs_diff(plain, both.res) > 0.05F);
}

} // namespace

// INVARIANT: device-shrinkage-matches-host
// Model shrinkage scales the scores the device holds with one kernel whose
// arithmetic is the host's, anchor + factor * (score - anchor), before the
// round's gradients. So a resident fit at a nonzero rate agrees with the same
// fit under the host objective on every device plane, in both modes, with the
// initial score shrunk or kept, and the validation plane's scores shrink with
// them.
TEST_CASE("ModelShrink: a shrunk resident fit matches the host objective's",
          "[cuda][resident][model_shrink][invariant]")
{
    test::skip_without_cuda("device shrinkage needs a usable CUDA device");
    auto const arm =
        GENERATE(ShrinkArm{.mode = "constant", .rate = 1.0F, .init = false},
                 ShrinkArm{.mode = "constant", .rate = 1.0F, .init = true},
                 ShrinkArm{.mode = "decreasing", .rate = 0.5F, .init = false});
    CAPTURE(arm.mode, arm.init);
    auto const data = make_regression(8192, 6, 71);

    SECTION("depthwise")
    {
        require_shrunk_paths_agree<MseBooster<CudaDepthwiseGrower>>(reg_cfg(), arm,
                                                                    data);
    }
    SECTION("levelwise")
    {
        require_shrunk_paths_agree<MseBooster<CudaObliviousGrower>>(reg_cfg(), arm,
                                                                    data);
    }
    SECTION("leafwise")
    {
        require_shrunk_paths_agree<MseBooster<CudaLeafwiseGrower>>(leaf_cfg(), arm,
                                                                   data);
    }
    SECTION("logloss")
    {
        auto const binary = make_regression(8192, 6, 73, true);
        require_shrunk_paths_agree<LogLossBooster<CudaDepthwiseGrower>>(reg_cfg(), arm,
                                                                        binary);
    }
}

TEST_CASE("ModelShrink: a shrunk device fit matches the host grower's",
          "[cuda][resident][model_shrink]")
{
    test::skip_without_cuda("device shrinkage needs a usable CUDA device");
    auto const init = GENERATE(false, true);
    CAPTURE(init);
    auto const   data = make_regression(8192, 6, 79);
    Config const cfg =
        shrunk(reg_cfg(), {.mode = "constant", .rate = 1.0F, .init = init});

    auto const cpu = fit_predict<MseBooster<DepthwiseGrower<CpuHistogramEngine>>>(
        cfg, data, 40, false);
    auto const res = fit_predict<MseBooster<CudaDepthwiseGrower>>(cfg, data, 40, false);
    report("shrink-cpu", cpu, res, data.y);

    REQUIRE(r2_of(res, data.y) == Catch::Approx(r2_of(cpu, data.y)).margin(1e-3));
    REQUIRE(max_abs_diff(cpu, res) < 0.1F);
}

TEST_CASE("ModelShrink: the device validation plane shrinks as the host walk does",
          "[cuda][resident][model_shrink]")
{
    test::skip_without_cuda("device shrinkage needs a usable CUDA device");
    auto const init = GENERATE(false, true);
    CAPTURE(init);
    auto const   data = make_regression(8192, 6, 83);
    Config const cfg =
        shrunk(reg_cfg(), {.mode = "constant", .rate = 1.0F, .init = init});

    MseBooster<CudaDepthwiseGrower> booster{cfg};
    std::vector<float>              host(data.n_rows);
    std::vector<float>              device(data.n_rows);
    for (size_t round = 0; round < 12; ++round)
    {
        booster.update_one_iter(data.built.ds);
        if (round == 0)
        {
            booster.seed_validation_scores(data.view(), host, 0);
            device = host;
            REQUIRE(booster.begin_resident_validation(data.built.ds, device));
        }
        booster.accumulate_last_round_binned(data.built.ds, host);
        std::optional<float> loss;
        REQUIRE(booster.accumulate_last_round_resident(data.built.ds, device, loss));
        REQUIRE(loss.has_value());
        REQUIRE(*loss ==
                Catch::Approx(booster.validation_loss(host, data.y)).epsilon(1e-4));
    }
}
