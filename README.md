<p align="center">
  <img src="https://raw.githubusercontent.com/daniel-m-campos/bonsai/main/docs/assets/bonsai-logo.png" alt="bonsai" width="640">
</p>

<p align="center">
  <b>A histogram gradient-boosted tree library and CLI in modern C++23.</b>
</p>

<p align="center">
  <a href="https://github.com/daniel-m-campos/bonsai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/daniel-m-campos/bonsai/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="C++23" src="https://img.shields.io/badge/C%2B%2B-23-00599C?logo=cplusplus&logoColor=white">
  <img alt="CMake" src="https://img.shields.io/badge/CMake-%E2%89%A5%203.25-064F8C?logo=cmake&logoColor=white">
  <a href="https://github.com/daniel-m-campos/bonsai/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/daniel-m-campos/bonsai"></a>
  <a href="https://github.com/daniel-m-campos/bonsai/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
</p>

<p align="center">
  <a href="https://daniel-m-campos.github.io/bonsai/"><b>Documentation</b></a> &nbsp;·&nbsp;
  <a href="https://daniel-m-campos.github.io/bonsai/api/install/">Install</a> &nbsp;·&nbsp;
  <a href="https://daniel-m-campos.github.io/bonsai/guide/">Guide</a> &nbsp;·&nbsp;
  <a href="https://daniel-m-campos.github.io/bonsai/decisions/">Decisions</a> &nbsp;·&nbsp;
  <a href="https://github.com/daniel-m-campos/bonsai/releases/latest">Releases</a>
</p>

---

## What is bonsai?

bonsai is a from-scratch, histogram-based gradient boosted trees (GBT) library and command-line tool written in C++23. It pairs a small, concept-checked component API (objectives, growers, split finders, samplers) with compile-time dispatch in the training hot path, and ships the benchmark harness that pits it against XGBoost, LightGBM, and CatBoost on real data. The aim is a readable, thoroughly documented GBT: a reference-grade implementation that competes with the production libraries instead of merely tolerating comparison with them.

- **Compile-time dispatch, concept-checked components.** The runtime TOML config resolves once to a monomorphized `Booster<Objective, Grower, Splitter, Sampler>`; no virtual calls in the hot path, and contract violations fail at compile time. Adding a component is a [short recipe](https://daniel-m-campos.github.io/bonsai/api/building/#extending-bonsai).
- **Six growers, one engine.** `depthwise` (XGBoost-style), `leafwise` (LightGBM-style), `levelwise` (CatBoost-style), and their CUDA twins `cuda_depthwise` / `cuda_leafwise` / `cuda_levelwise`; with 7 objectives and 3 samplers the dispatch space is 126 statically-typed combinations, selectable per run from config.
- **Deterministic parallelism.** At a fixed thread count, models are bit-identical across runs and even across CPU architectures (arm64 == x86-64), a property no reference library offers, enforced per-commit in CI. With u16 bins (`max_bin` above 256) they are also bit-identical at any thread count ([the contract](https://daniel-m-campos.github.io/bonsai/learn/determinism-as-a-contract/)).
- **A guide, not just docs.** [The guide](https://daniel-m-campos.github.io/bonsai/guide/) explains gradient boosting chapter by chapter: concept, math, then the ~50 real lines that implement it here, then an experiment against the reference libraries.

## Install

```
pip install bonsai-gbt
```

Wheels cover Linux x86_64/aarch64 and macOS arm64, Python 3.9 to 3.13, no toolchain needed. The linux x86_64 wheel is CUDA-enabled at about 5.4MB: GPU training works out of the box on any NVIDIA driver R525+, it behaves exactly like a CPU wheel on machines without a GPU, and every release's CUDA wheel passes a live GPU validation before it ships ([decision 70](https://daniel-m-campos.github.io/bonsai/decisions/)). The full story, docker image included, is [Install](https://daniel-m-campos.github.io/bonsai/api/install/); everything past a wheel (the CLI binary, development setups, CUDA source builds) is [Building from source](https://daniel-m-campos.github.io/bonsai/api/building/).

## Quick start

```python
import bonsai

model = bonsai.BonsaiRegressor(
    n_iters=200,
    learning_rate=0.05,
    grower="leafwise",
    early_stopping_rounds=20,
    params={"tree.lambda_l1": 0.5},  # any dotted config key the CLI accepts
)
model.fit(X_train, y_train, eval_set=(X_valid, y_valid))
pred = model.predict(X_test)
model.save("model.msgpack")  # loadable by `bonsai predict` and vice versa
```

The CLI (a [source-build artifact](https://daniel-m-campos.github.io/bonsai/api/building/)) drives the same engine with the same keys and the same models:

```
bonsai fit      -c CONFIG --model OUT.msgpack
bonsai predict  -c CONFIG --model IN.msgpack [--data CSV] --out PREDS.csv
bonsai eval     -c CONFIG --model IN.msgpack [--data CSV]
bonsai info                        # list (objective, grower, sampler) combos
bonsai params                      # dump the default config as TOML
```

Any key overrides inline (`bonsai fit -c config.toml --set tree.max_depth=8 --set dispatch.grower_name=levelwise ...`), and `make fit-benchmark` trains and times bonsai against xgboost/lightgbm/catboost on California Housing in one command. The rest of the API is one read: [the quickstart](https://daniel-m-campos.github.io/bonsai/api/quickstart/).

## Results

Two divisions, per the [benchmark charter](https://daniel-m-campos.github.io/bonsai/results/benchmark-protocol/): perf (latency and memory, accuracy as a sanity guard) and quality (accuracy, timing never citable). The evidence is [the results ledger](https://daniel-m-campos.github.io/bonsai/results/results/), one generated page per study.

<!-- standings:begin (generated by scripts/render_results.py) -->

### Perf

A fit total is ingest plus train time. On GPU at the tall scenario (16M rows x 128 features), fit totals run depthwise 3.8s vs XGBoost 20.9s; leafwise 4.2s vs LightGBM 31.6s; levelwise 5.4s vs CatBoost 18.3s. On CPU at the tall scenario (2M rows x 128 features): depthwise 7.3s vs XGBoost 7.7s (tie); leafwise 8.8s vs LightGBM 10.2s (tie); levelwise 7.1s vs CatBoost 8.4s (tie). The wide and extreme scenarios, memory use on the host and the device, and early stopping are on [the scenario panels](https://daniel-m-campos.github.io/bonsai/results/results/perf/).

The panels, and the closed campaigns behind them, are in [the ledger](https://daniel-m-campos.github.io/bonsai/results/results/).

### Quality

On the [Grinsztajn et al. tabular benchmark](https://arxiv.org/abs/2207.08815) (55 OpenML tasks selected by third parties, three seeds, matched knobs, best variant per library), every library on the CPU:

| library | mean rank | outright wins |
|---|--:|--:|
| **bonsai** | **1.49** | **35** |
| lightgbm | 2.42 | 6 |
| xgboost | 2.91 | 5 |
| catboost | 3.18 | 9 |

The same suite with every library on its GPU build:

| library | mean rank | outright wins |
|---|--:|--:|
| **bonsai** | **1.24** | **42** |
| xgboost | 2.29 | 7 |
| catboost | 2.47 | 6 |

`lgbm_cuda` is measured but not ranked: LightGBM's CUDA tree learner does not apply `max_depth` (LightGBM 4.7.0: the only depth check is the serial learner's `BeforeFindBestSplit`, which the CUDA `Train` loop never calls), so at the campaign knobs it grows 63 leaves at any depth where every other arm is capped at depth 6. Ranked among all arms it would read 1.71 with 38 outright wins. Its rows are read in [the ledger](https://daniel-m-campos.github.io/bonsai/results/results/quality-grinsztajn/).

bonsai leafwise against LightGBM head to head on the GPU, both at 63 leaves with no binding depth cap (the regime LightGBM's CUDA learner grows in, [the ledger](https://daniel-m-campos.github.io/bonsai/results/results/quality-grinsztajn/) has the task-by-task table):

| library | mean rank | outright wins |
|---|--:|--:|
| **bonsai** | **1.42** | **32** |
| lightgbm | 1.58 | 23 |

<!-- standings:end -->
bonsai keeps the lead under either reading of the one knob that translates ambiguously between libraries, which [the standings page](https://daniel-m-campos.github.io/bonsai/results/results/quality-grinsztajn/) records; reproduce with `pip install bonsai-gbt[bench]`, then `python -m bonsai.bench.grinsztajn out.jsonl` to run the suite and `python -m bonsai.bench.grinsztajn out.jsonl --report` to render the standings.

Every headline claim links a reproducible run and the decision that records it: [claims and proofs](https://daniel-m-campos.github.io/bonsai/results/).

## Documentation

The home is **[daniel-m-campos.github.io/bonsai](https://daniel-m-campos.github.io/bonsai/)**, three doors:

- **[Learn](https://daniel-m-campos.github.io/bonsai/guide/)**: gradient boosting from intuition to the shipping code, one concept per chapter, each with an experiment against the reference libraries.
- **[API](https://daniel-m-campos.github.io/bonsai/api/install/)**: [install](https://daniel-m-campos.github.io/bonsai/api/install/), [the quickstart](https://daniel-m-campos.github.io/bonsai/api/quickstart/), [parameters](https://daniel-m-campos.github.io/bonsai/api/parameters/), [building from source](https://daniel-m-campos.github.io/bonsai/api/building/).
- **[Results](https://daniel-m-campos.github.io/bonsai/results/)**: the measurement discipline; its rules in the [benchmark charter](https://daniel-m-campos.github.io/bonsai/results/benchmark-protocol/), its evidence in [the results ledger](https://daniel-m-campos.github.io/bonsai/results/results/). [The invariants](https://daniel-m-campos.github.io/bonsai/invariants/) are the contracts the engine holds, generated from the tests that prove them, and the [decisions log](https://daniel-m-campos.github.io/bonsai/decisions/) is the archive behind the numbers.

The early planning records (proposal, context briefing, MVP retrospective) have been retired; git history holds them.

## Project layout

```
include/bonsai/   public headers (Booster, Tree, Grower, Sampler, …)
src/              implementation + CLI (src/cli/)
python/           the bonsai package (bindings, encoding, bonsai.bench)
tests/unit/       Catch2 unit + parity tests (ctest)
benchmarks/       evidence docs + committed results data
scripts/          uv-managed Python: compare.py, probes, render_results.py
configs/          example TOML configs
docs/             the documentation site source + design records
```

## License

MIT © 2026 Daniel M Campos. See [LICENSE](https://github.com/daniel-m-campos/bonsai/blob/main/LICENSE).
