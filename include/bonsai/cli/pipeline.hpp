#pragma once

#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/booster.hpp"
#include "bonsai/cli/common.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/config/data_config.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/types.hpp"

namespace bonsai::cli
{

// One side of a train/validation pair: the binned Dataset the rounds train
// on and the row-major FeatureBuffer predict reads. A validation set may
// leave the Dataset empty, and the fit bins it once the rounds it has run
// have paid for the pass; one binned with the training set's mappers is
// routed in bin space from the first round. `labels` is read only while the
// Dataset is empty: a binned set's labels are its Dataset's block. Pinned by
// "LabeledData: a binned set reads its labels from the Dataset".
struct LabeledData
{
    Dataset            dataset;
    FeatureBuffer      features;
    std::vector<float> labels;

    floats_view plane_labels() const
    {
        return dataset.plane_n_rows() > 0 ? dataset.labels() : floats_view{labels};
    }
};

struct LoadedTrain
{
    BinMappers  mappers;
    LabeledData train;
};

// Fit bin mappers from `path`, then bin the same file. There is no row-major
// feature buffer, so the result trains but cannot predict.
LoadedTrain load_train_from_csv(Config const &cfg, std::string const &path);

struct LoadedTrainValidation
{
    BinMappers                 mappers;
    LabeledData                train;
    std::optional<LabeledData> validation;
};

// Fit bin mappers on cfg.data.train, bin it, and capture a row-major buffer.
// If cfg.data.valid is non-empty, additionally load valid[0] as the
// validation set. valid[1..] are ignored with a stderr warning.
LoadedTrainValidation load_train_and_validation_from_csv(Config const &cfg);

// Warm-start variant: bin train/validation with EXISTING mappers (from a
// loaded model) instead of refitting them: continuation must see the same
// bins.
LoadedTrainValidation load_train_and_validation_with_mappers(Config const &cfg,
                                                             BinMappers    mappers);

// Per-tick snapshot of model performance during fit. Predictions are RAW
// scores (link not applied yet); the printer decides whether to invert and
// MAY mutate the preds spans in place to do so (they alias scratch buffers
// owned by `train_with_progress` and are overwritten next tick anyway).
// Do not retain any span past the callback call.
struct FitTick
{
    size_t      iter;        // 0-based; 0 == init_score baseline
    size_t      n_iters;     // cfg.booster_config.n_iters
    floats_out  train_preds; // mutable; link-inversion target
    floats_view train_labels;
    floats_out  validation_preds; // empty if no validation set
    floats_view validation_labels;
};

using FitTickFn = std::function<void(FitTick const &)>;

// An optional reference to a caller-owned history vector (no raw pointer,
// no ownership): std::ref(vec) to opt in, default {} to opt out.
using EvalHistoryRef = std::optional<std::reference_wrapper<std::vector<float>>>;

// An optional reference to a validation set: a LabeledData, or an
// optional<LabeledData>, converts in place.
using ValidationRef = std::optional<std::reference_wrapper<LabeledData const>>;

// A warm start continues the loaded booster, so the loaded config is the
// model's: it trains every round and predict reads its learning rate. The
// invocation owns the data, metrics, and parallel sections and booster
// n_iters, early_stopping_rounds, and log_intervals. Any other key it
// stated (config::stated_keys) must equal the loaded value; unstated, it
// inherits that value at its config default and refuses off it. A mismatch
// would save a config for a model never fit, whose reload predicts
// differently. Pinned by "reconcile_warm_start: ..." in test_cli_pipeline.
Config reconcile_warm_start(Config cfg, Config const &loaded_cfg,
                            std::vector<std::string> const &stated_keys = {});

// Full training entry point used by `bonsai fit`. Runs n_iters of
// update_one_iter on train; when log_intervals > 0, invokes on_tick at iter 0
// (init_score baseline), every floor(n_iters/log_intervals) iters, and at the
// final iter. Scratch prediction buffers are owned here; callbacks must not
// retain references past the call. `initial` continues an existing booster
// (warm start); cfg still drives n_iters, ticks and early stopping for it.
// With early stopping on, the returned booster holds the rounds up to its
// best validation loss, whether patience fired or the round budget ended
// first (invariants: early-stopping-keeps-best-round). on_tick doubles as the
// consent to write to stdout: a call without it prints nothing at all.
std::unique_ptr<ITrainableBooster>
train_with_progress(Config const &cfg, LoadedTrainValidation const &loaded,
                    FitTickFn const                   &on_tick      = {},
                    std::unique_ptr<ITrainableBooster> initial      = {},
                    EvalHistoryRef                     eval_history = {});

// Same, but the sets arrive separately instead of inside a
// LoadedTrainValidation. Lets a caller pair a long-lived pre-binned train set
// with a per-call validation set without copying the train LabeledData (the
// copy would also give the bin store a new address, which the device ingest
// cache keys on).
// Without a validation set there is no early stopping and no eval history
// (`eval_history` is left as the caller passed it). With one, `eval_history`,
// when engaged, receives the validation loss after every boosting round (the
// objective's own eval metric), whether or not early stopping is on; DART
// skips it (invariants: dart-excludes-early-stopping). Indices are absolute
// model rounds: a warm start (`initial`) prefixes one quiet-NaN entry per
// pre-existing round, so argmin lines up with n_iters()/truncate()/predict-at-
// round counting.
std::unique_ptr<ITrainableBooster>
train_with_progress(Config const &cfg, LabeledData const &train,
                    ValidationRef validation = {}, FitTickFn const &on_tick = {},
                    std::unique_ptr<ITrainableBooster> initial      = {},
                    EvalHistoryRef                     eval_history = {});

struct ScoredBatch
{
    FeatureBuffer      features;
    std::vector<float> raw_scores;
};

// Parse CSV at `path`, build a row-major feature buffer, predict raw scores.
// No link inverse applied: the caller decides via apply_link_inverse_by_name.
// n_features is the model's own feature count (the mappers' size); a CSV of
// any other width is refused before predict (require_n_features).
ScoredBatch score_csv(IBooster const &booster, std::string const &path,
                      DataConfig const &data_cfg, size_t n_features,
                      size_t n_trees = 0);

struct ScoredAndLabeled
{
    FeatureBuffer      features;
    std::vector<float> raw_scores;
    std::vector<float> labels;
};

// Like score_csv but also extracts the label column for downstream eval.
ScoredAndLabeled score_and_label_csv(IBooster const &booster, std::string const &path,
                                     DataConfig const &data_cfg, size_t n_features);

// Writes a single-column predictions CSV (header "prediction").
void write_predictions(std::FILE *out, std::vector<float> const &y_hat);

} // namespace bonsai::cli
