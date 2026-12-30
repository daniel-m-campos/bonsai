# 5. Sampling

## The idea

Histogram building costs rows × features. If each tree trains on fewer rows, each tree is cheaper. Each tree also sees a different random sample of rows, so it differs from the other trees, and that variation reduces overfitting, as in bagging (training each model on a different random sample of the rows). Three disciplines ship:

- **Bernoulli** (uniform): keep each row with the same probability `sampler.subsample` per iteration (default 1.0, meaning all rows). Kept rows are not reweighted. This is the same idea as `subsample` in XGBoost and `bagging_fraction` in LightGBM.
- **GOSS**: Gradient-based One-Side Sampling (LightGBM's invention). Rows with large |gradient| have the largest prediction error, so they move split gains the most. GOSS keeps all of the top `top_rate` fraction of rows by |gradient| (default 20%) and uniformly samples `other_rate` of the total rows (default 10%) from the remainder.
- **MVS**: Minimal Variance Sampling (Ibragimov and Gusev, 2019), the default bootstrap of CatBoost on the CPU. A row is kept with a probability proportional to a score built from its gradient and hessian, capped at one, and a kept row is weighted by one over its probability. `sampler.subsample` is the expected kept fraction.

## The math

GOSS keeps the top $a$ fraction of rows by $|g|$ and uniformly samples $b$ of the total from the remainder. The sampled remainder stands in for $(1-a)$ of the data using only $b$ of it, so its rows are **amplified**:

```math
g_i \leftarrow g_i \cdot \frac{1-a}{b} \qquad
h_i \leftarrow h_i \cdot \frac{1-a}{b} \qquad \text{(sampled rest only)}
```

After the reweighting, the expected gradient and hessian sums in every histogram cell equal the full-data sums. Histogram work drops to $(a + b)$ of the rows, which is 30% at the defaults $a = 0.2$ and $b = 0.1$.

MVS replaces the two groups with one probability per row. Row $i$ scores $s_i = \sqrt{g_i^2 + \lambda h_i^2}$ and is kept with probability $p_i = \min(1, s_i / \mu)$, where the threshold $\mu$ is the value at which the probabilities sum to `subsample` times the number of rows. A kept row is weighted by the inverse:

```math
g_i \leftarrow \frac{g_i}{p_i} \qquad h_i \leftarrow \frac{h_i}{p_i} \qquad \text{(kept rows)}
```

A row scoring above $\mu$ is always kept at weight one. A row scoring below it is kept in proportion to its score and weighted up by the same ratio, so the expected sums in every histogram cell equal the full-data sums, and no weighted gradient exceeds $\mu$. The paper's result is that, among all probabilities with the same expected sample size, these come close to the least variance in the split score. $\lambda$ is `sampler.mvs_reg`: at 0 the draw is importance sampling on $|g|$ alone, and as it grows the draw approaches Bernoulli. The default derives it each round as $(\sum_i |g_i| / \sum_i h_i)^2$, the square of the size a leaf value would have if no gradients canceled.

## In bonsai

A sampler is a C++ type that fills an index buffer with the rows to train on and returns how many it kept ([`include/bonsai/sampler.hpp`](../../include/bonsai/sampler.hpp)). GOSS is about 140 lines in [`src/sampler.cpp`](../../src/sampler.cpp), constructor validation included: `nth_element` to rank by $|g|$, `std::sample` for the rest, amplify in place, emit row ids in the order of the Dataset's row view (ascending for a plain fit, so later memory reads are sequential). On a bootstrap view a row can appear in the candidates more than once. GOSS amplifies such a row once, and a row with copies among both the kept and the picked rows takes the mean factor. A sampler receives the gradients and hessians as mutable spans so GOSS can scale the sampled rows in place; the booster recomputes both from the objective every iteration, so the scaling never outlives its tree.

The Bernoulli draw carries nothing from one row to the next. Row $i$ of round $t$ is kept when a Philox counter generator, keyed on `booster.random_seed` and counted on $(i, t)$, returns a 32-bit word below `sampler.subsample` scaled to $2^{32}$ ([`include/bonsai/row_draw.hpp`](../../include/bonsai/row_draw.hpp)). Any thread can decide any row, so the host fills its list on every thread, and a CUDA grower whose objective runs on the device fills the list in a kernel, with no host list behind it. The same seed keeps the same rows on either plane. A fit resumed at round $t$ draws what an uninterrupted fit drew there, and the targets of one multi-target round share one sample. `sampler.generator = "mt19937"` restores the draw of releases up to 2.13, one variate after another from a single stream, which a model fit there needs to refit to the same bytes.

MVS takes its threshold separately in each run of 16,384 candidate rows (CatBoost does the same in blocks of 8,192), so every thread works on its own run and the kept rows do not depend on the thread count. Within a run the host sorts the scores and walks them upward to the threshold; a CUDA grower reaches the same threshold by iteration, without a sort. The keep decision is the Bernoulli counter draw with the row's own probability in place of `subsample`, so with equal scores MVS keeps exactly the rows Bernoulli keeps, and the same seed gives the same model. Three things differ from CatBoost. The score weights $\lambda$ by $h_i^2$ as the paper does, where CatBoost adds $\lambda$ alone; the two agree on an unweighted loss with a unit hessian, and under row weights a heavier row scores higher. The default $\lambda$ is derived from each round's gradients, where CatBoost reads the gradients in the first round and the previous tree's leaf values after it. And a leaf value comes from the weighted sample, as under every bonsai sampler (the three objectives that renew their leaves from residuals renew them over all rows), where CatBoost's documentation describes its bootstrap as acting on the choice of split. In a multi-target or multiclass round each tree draws by its own target's gradients.

Selection: `dispatch.sampler_name = all_rows | bernoulli | goss | mvs`, with `sampler.subsample` / `sampler.generator` / `sampler.top_rate` / `sampler.other_rate` / `sampler.mvs_reg`.

## Try it

```python {.run}
import numpy as np
import bonsai

rng = np.random.default_rng(0)
X = rng.normal(size=(6000, 12)).astype(np.float32)
y = (X[:, 0] * 2.0 + X[:, 3] + rng.normal(0, 0.1, 6000)).astype(np.float32)

for sampler in ("all_rows", "goss"):
    m = bonsai.BonsaiRegressor(n_iters=100, sampler=sampler).fit(X, y)
    print(f"{sampler:9s}  R2={m.score(X, y):.4f}")
```

On YearPredictionMSD (200 iterations, `top_rate` 0.2, `other_rate` 0.1), GOSS lowered leafwise RMSE from 9.0871 to 9.0757 (-0.13%) and cut fit time by 13% ([the feature-gap record, section 2](https://github.com/daniel-m-campos/bonsai/blob/main/benchmarks/feature-gap-2026-07.md)). LightGBM's GOSS lowered its RMSE by 0.14% on the same data and cut its fit time by 44%.

**Limits**: GOSS shrinks histogram building, not the work around it. Every iteration it still ranks all rows by |gradient| with `nth_element` and scans all rows to build the index buffer, so the fit-time saving is well below the 70% cut in rows: 33% for depthwise and 13% for leafwise in the same record. GOSS reads and reweights host gradients, so it is not eligible for the resident device objective ([decision 77](../decisions.md), [the resident objective](../learn/engine/4-the-resident-objective.md)): on a CUDA grower the host computes the gradients, draws the rows and uploads both each round. MVS reads gradients too, but its draw is a function of a row's own score and its run's threshold, which kernels evaluate, so an MVS fit stays resident. A Jetson fit of 40 rounds at 3.66M rows read 2.0 s under MVS against 1.4 s under Bernoulli, and 6.2 s with the MVS draw forced to the host ([decision 187](../decisions.md)). Measure against `all_rows` on your own data before adopting either.

## Gotchas & war stories

**The out-of-bag stale-score bug**: rows the sampler skipped (out-of-bag rows) once kept a stale score. This made GOSS diverge (RMSE 24.7) and Bernoulli about 2% worse (9.19 vs 8.99). A cross-library benchmark found it, not a unit test (decision 34).

The grower returns each training row's leaf value so the booster can advance `scores_` without re-predicting. Originally it only wrote values for rows *in the tree*: the sampled ones. Out-of-bag rows kept a zero, their running scores silently froze, and the next round's gradients for them were computed against a model missing whole trees.

With Bernoulli, every row was usually sampled again within a round or two, so RMSE was about 2% worse (9.19 vs 8.99). With GOSS the same bug **diverged**: RMSE reached 24.7, worse than predicting the mean. GOSS re-selects rows by |gradient| every round. Frozen rows keep large stale gradients, so GOSS selects them again every round and the error feeds back into the loop.

The fix is `route_unsampled` in [`src/grower_impl.hpp`](../../src/grower_impl.hpp). After growing a tree, it sends every skipped row through the finished tree and records the leaf value as that row's training value. It compares each row's bin index (the bucket its feature value fell into) against the split bin recorded when the tree was grown. This picks the same leaf as the float threshold, because `threshold = cuts[bin]`. The regression test pins the contract: *every row's train value equals the tree's prediction for that row, sampled or not.*

Two lessons: a sampler that reacts to model state (GOSS) turns quiet staleness into a feedback loop; and cross-library benchmarks are correctness tests: LightGBM's GOSS landing at 9.07 while ours sat at 24.7 was the whole diagnosis.
