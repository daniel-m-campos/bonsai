# 6. Regularization & constraints

## The idea

Boosting fits the training set ever more closely unless you limit it. The parameters on this page limit that fit, in four groups:

1. **Shrink the leaves**: L2 (`lambda_l2`) and L1 (`lambda_l1`) penalties on leaf values.
2. **Limit the splits**: six parameters. `min_data_in_leaf` (default 20) lets a node split only if it holds at least twice that many rows. `min_child_hess` (default 1.0) rejects a split when either child has too little hessian (the second derivative of the loss, which counts rows under squared error). `min_gain_to_split` (default 0.0) rejects splits that reduce the loss by less than that amount. `max_depth` (default 6) and `max_leaves` (default 31, leafwise growth only) cap tree size. `feature_fraction` (default 1.0) trains each tree on a random subset of the features. Each one gives up some training fit for lower variance.
3. **Constrain the shape**: monotone constraints (predictions must be non-decreasing/-increasing in a feature) and interaction constraints (features may only combine within declared groups). These encode domain knowledge rather than fight variance.
4. **Shrink the model**: `model_shrink_rate` (default 0) scales the model built so far by a factor just under 1 before every round, so early trees fade and later rounds re-fit what they gave up. It has [its own section](#model-shrinkage) below.

## The math

**L2** appears as the $+\lambda$ in every score and leaf value: it damps leaves supported by little evidence. **L1** soft-thresholds the gradient sum:

```math
T(G, \alpha) = \begin{cases} G - \alpha & G > \alpha \\ G + \alpha & G < -\alpha \\ 0 & \text{otherwise} \end{cases}
\qquad w^{\ast} = -\frac{T(G, \alpha)}{H + \lambda}, \quad
\mathrm{score} = \frac{T(G, \alpha)^2}{H + \lambda}
```

so leaves with $|G| \le \alpha$ are exactly zero (sparsity), and everything else shrinks toward zero by $\alpha$.

**Monotone ($+1$ on feature $j$)**: every split on $j$ must have $w_L \le w_R$, *and* that must keep holding as descendants refine, so after a constrained split, the left subtree's values are capped and the right subtree's floored at the midpoint $(w_L + w_R)/2$. Bounds inherit downward; leaf values clamp into them. Any value in $[w_L, w_R]$ would keep the whole tree monotone in $x_j$; the midpoint just splits the remaining headroom evenly, so neither subtree starts already pinned to its bound.

**Interaction groups**: a node may split on feature $f$ only if some declared group contains $f$ together with *every* feature already used on the path from the root (features outside all groups may keep splitting alone). Prediction becomes a sum of functions over the groups only.

## In bonsai

- **L1/L2**: `l1_thresholded`, the four-argument `score`, and `bounded_leaf_weight` in [`include/bonsai/split.hpp`](../../include/bonsai/split.hpp). The same three functions serve the finders and the growers, so gain and leaf values can't disagree about the penalty.
- **feature_fraction** (default 1.0): each tree trains on a random subset of the features, which decorrelates trees. A strong feature can be missing from some trees. `feature_sample` in [`include/bonsai/grower.hpp`](../../include/bonsai/grower.hpp) draws the subset for each tree. The draw is seeded from `booster.random_seed` together with `tree.feature_seed`. The finders skip the features a tree did not draw.
- **Monotone**: two touch points on the node-splitting growers (depthwise, leafwise). Levelwise (one shared split per level) takes a different route, described below.
    - Rejection: the candidate loop in [`src/split.cpp`](../../src/split.cpp) skips a split when $\text{mc} \cdot (w_R - w_L) < 0$, using *bounded* child weights. A split that survives is scored on its unbounded children. XGBoost and LightGBM score it at the bounded values instead, and matched fits show no gap for that to close ([decision 184](../decisions.md#184-the-node-growers-do-not-score-a-constrained-split-at-its-clamped-child-values-declined-by-measurement)).
    - Propagation: `propagate_monotone_bounds` in `src/grower_impl.hpp` sets the midpoint of the two child weights as a bound through `SplitInput::lo/hi`. For mc = +1 the left child gets an upper bound and the right child a lower bound. For mc = -1 the two bounds swap sides. `finalize_as_leaf` clamps leaf values into the bounds.
    - Config: `tree.monotone_constraints = [1, 0, -1, ...]` (or `--set tree.monotone_constraints=1,0,-1`).
    - Python: the key also takes a mapping by feature name, `{"age": 1, "debt": -1}`. The Python layer resolves it against the training data's feature names and passes the core the same positional list. Features the mapping omits are free (0). A name the data does not carry raises, listing the offenders.
- **Interaction**: `SplitInput::allowed/path` carry the permitted set down the tree; `allowed_features` / `propagate_interaction_state` (`src/grower_impl.hpp`) recompute it per split; the finder masks excluded features. Config: `tree.interaction_constraints = ["0,1", "2,3"]` (CLI: `0+1,2+3`).

The levelwise grower rejects interaction constraints at construction instead of ignoring them. It honors monotone constraints by projecting its leaf table, and chooses each level on the projected table's score, described [below](#levelwise-gets-there-a-different-way).

## Try it

```python {.run}
import numpy as np
import bonsai

rng = np.random.default_rng(0)
X = rng.normal(size=(4000, 8)).astype(np.float32)
y = (X[:, 0] * 2.0 + X[:, 1] + rng.normal(0, 0.1, 4000)).astype(np.float32)

# Monotone: prediction non-decreasing in feature 0.
mono = bonsai.BonsaiRegressor(
    n_iters=60, grower="depthwise", params={"tree.monotone_constraints": "1,0,0,0,0,0,0,0"}
).fit(X, y)

# The same constraint by name. A plain array is named f0..fN; a Dataset built
# with feature_names=, a fit on a frame with string columns, or fit(X, y,
# feature_names=...) carries the names you gave it.
named = bonsai.BonsaiRegressor(
    n_iters=60, grower="depthwise", params={"tree.monotone_constraints": {"f0": 1}}
).fit(X, y)

# Interaction: features 0-3 may not mix with 4-7 on any path.
inter = bonsai.BonsaiRegressor(
    n_iters=60, grower="depthwise", params={"tree.interaction_constraints": "0+1+2+3,4+5+6+7"}
).fit(X, y)

print("monotone    R2:", round(mono.score(X, y), 4))
print("by name     R2:", round(named.score(X, y), 4))
print("interaction R2:", round(inter.score(X, y), 4))
```

The unit tests are readable specs: `[grower][monotone]` asserts a non-monotone dataset yields a provably monotone prediction curve; `[grower][interaction]` walks every root-to-leaf path and asserts groups never mix ([tests/unit/test_grower.cpp](../../tests/unit/test_grower.cpp)).

## Levelwise gets there a different way

Levelwise grows a monotone model by projecting each tree's leaf table onto the nearest ordered table, since a levelwise (oblivious) tree, one split shared by every node at a level, has no per-node bound to inherit. The end-to-end violation is exactly zero (2.0.0 and later). Interaction constraints are still rejected.

Because every node at a level shares one split, a leaf's index is the list of its level outcomes (one bit per level), so the leaves form a lattice (a set where any two elements have a defined meet and join). Bits from constrained features put some leaves in a partial order (leaf A must not exceed leaf B), and bits from free features cut the leaves into groups that are independent of each other. Within a group, weighted isotonic regression (fitting the closest sequence that never moves against the constraint direction, weighting each leaf by its hessian plus `lambda_l2`) gives a leaf table that satisfies every constraint.

That is [`src/monotone.cpp`](../../src/monotone.cpp), called once per tree between building the leaf table and stamping rows. The weights are each leaf's hessian sum plus `lambda_l2`, because isotonic regression on the Newton step under those weights is the constrained minimizer of the same regularized second-order objective the splits are scored under. The leaf table is built on the host for both the CPU and the GPU grower, so this final projection runs before the table is uploaded to the device.

The projection also decides which cut a level makes. A cut can look good unconstrained because it separates a high value on the left from a low one on the right; under a `+1` constraint the projection pools those two leaves back together and the gain is gone, while the level it cost is spent. So the level finder scores a candidate on the table it would leave after projection: it takes the children's Newton steps, pools each chain where the order is violated, and sums the score of the pooled blocks. A block of pooled leaves scores as one leaf holding their summed statistics, so a cut that the constraint leaves alone scores exactly what it scores unconstrained, and a cut the projection would undo scores as if it had not been made. The gain is that score minus the same score for the frontier as it stands. Until a tree cuts a constrained feature only the constrained features are scored this way; after it does, every candidate is, because every candidate's children then sit in a chain. The GPU level finder runs the same arithmetic in its own kernel, so `cuda_levelwise` chooses the cuts `levelwise` does. Releases through 2.12.2 scored every cut unconstrained and ran the projection only at the end, which on California Housing with `+1` on MedInc left the constrained fit at R² 0.792 where it is now 0.825 and CatBoost's is 0.825 ([decision 181](../decisions.md#181-levelwise-scores-a-level-on-its-projected-leaf-table-adopted)).

### A worked example

Take 2,000 rows under squared error with `lambda_l2` at 0, so a leaf's value is the mean residual of its rows and a group of $n$ rows whose residuals average $m$ scores $n m^2$. The residuals average 0, feature `income` carries a `+1` constraint, and two cuts are on offer for the first level:

| cut | left, 1,000 rows | right, 1,000 rows | unconstrained gain | gain after projection |
|---|---|---|---|---|
| `income` | mean +1.0 | mean -1.0 | 2,000 | 0 |
| `age` | mean -0.5 | mean +0.5 | 500 | 500 |

The `income` cut has four times the gain, but its low side sits above its high side, which a `+1` constraint forbids. The projection pools the two leaves to their weighted mean, 0, and a cut whose two sides hold one value is no cut at all. Scored unconstrained, the level takes `income` for 2,000 and delivers nothing. Scored on the projected table, `income` is worth 0 and the level takes `age`:

```python {.run}
import numpy as np
import bonsai

# 500 rows in each of the four cells, so either cut splits the rows in half.
income = np.tile([0.0, 0.0, 1.0, 1.0], 500)
age = np.tile([0.0, 1.0, 0.0, 1.0], 500)
X = np.column_stack([income, age]).astype(np.float32)
y = (1.0 - 2.0 * income + age - 0.5).astype(np.float32)

one_level = dict(n_iters=1, learning_rate=1.0, max_depth=1, grower="levelwise")
free = bonsai.BonsaiRegressor(**one_level, params={"tree.lambda_l2": 0.0}).fit(X, y)
held = bonsai.BonsaiRegressor(
    **one_level, params={"tree.lambda_l2": 0.0, "tree.monotone_constraints": [1, 0]}
).fit(X, y)

cells = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
print("no constraint cuts income:", free.predict(cells).round(2))
print("+1 on income cuts age:    ", held.predict(cells).round(2))
```

Once a level has cut a constrained feature, a cut on a free feature is pooled too, because it splits leaves that sit on either side of that level. Say the first level cut `income` into a low side averaging -0.8 and a high side averaging +0.8, 1,000 rows each, and the second level considers `age`:

| leaf | income | age | rows | mean residual | after projection |
|---|---|---|---|---|---|
| 1 | low | under 20 | 500 | +0.4 | 0 |
| 2 | high | under 20 | 500 | -0.4 | 0 |
| 3 | low | 20 and over | 500 | -2.0 | -2.0 |
| 4 | high | 20 and over | 500 | +2.0 | +2.0 |

Leaves 1 and 2 differ only in `income` and run the wrong way, so they pool; leaves 3 and 4 are in order and stay. Unconstrained, the four leaves score 80 + 80 + 2,000 + 2,000 = 4,160 against the frontier's 1,280, a gain of 2,880. Projected, they score 4,000, a gain of 2,720. The cut is still worth making, and the 160 it gives up is what leaves 1 and 2 would have lost at the end of the tree anyway.

A pooled block's value is computed as any leaf's is. With `lambda_l2` at 10, a leaf of 10 rows whose residuals sum to 20 holds 20 / (10 + 10) = 1.0, and a leaf of 30 rows whose residuals sum to 0 holds 0. Pooled, the block holds the summed statistics of both leaves, each with its own `lambda_l2`: (20 + 0) / (20 + 40) = 0.33. Weighting the two values by row count alone gives 0.25, the minimizer of an objective with no L2 term in it, which is not the objective the cuts are scored under.

Per-tree is enough for the whole model. Monotone functions are closed under addition and multiplication by a positive number, and a boosted model is `init + lr * sum(trees)` with `lr > 0`, so every tree monotone implies the ensemble monotone. The end-to-end violation is exactly zero, not merely small.

Levelwise monotone constraints have two limits. First, with two or more constrained features the leaves form a partial order rather than a chain, and the projection runs along one linear extension of it: every constraint holds, but the result is not quite the L2-nearest monotone table (a single constrained feature is exact). Second, a level is scored on projected leaves only while the tree holds fewer than six levels that cut a constrained feature, which keeps a candidate's chain at 64 leaves; a deeper constrained tree scores its remaining levels unconstrained, as releases through 2.12.2 scored every level, and the final projection still makes it monotone. Interaction constraints are still rejected on levelwise, because they constrain which features may share a path rather than how leaf values are ordered, and no projection can express that.

CatBoost supports monotone constraints on its `SymmetricTree` grow policy and, per decision 115, not on its non-symmetric ones. bonsai was the other way round until 2.0.0: depthwise and leafwise honored the constraint and levelwise, which builds symmetric (oblivious) trees, refused it ([decision 115](../decisions.md#115-levelwise-honours-monotone-constraints-by-projecting-its-leaves-adopted)).

## Model shrinkage

`booster.model_shrink_rate` (default 0, off) makes the model give back a little of what it has learned at the start of every round. From its second round on, a round multiplies the model built so far by a factor just under 1, takes its gradients against the shrunk model, and grows its tree on those. `booster.model_shrink_mode` picks the factor: `constant` (the default) is `1 - model_shrink_rate * learning_rate` every round, and `decreasing` is `1 - model_shrink_rate / round`, which is strong in the first rounds and fades. A constant rate has to keep `model_shrink_rate * learning_rate` under 1 and a decreasing rate has to stay under 1; the fit refuses anything else.

**The update.** Write $F_t$ for the model after round $t$, $b$ for the initial score, $\eta$ for the learning rate, $s$ for the rate and $h_t$ for the tree of round $t$. Plain boosting is $F_t = F_{t-1} + \eta\, h_t$. With the constant factor $c = 1 - s\eta$, a round from the second on is

```math
\tilde F_{t-1} = b + c\,(F_{t-1} - b), \qquad F_t = \tilde F_{t-1} + \eta\, h_t
```

with $h_t$ grown on the gradients at $\tilde F_{t-1}$. Unrolled over $T$ rounds,

```math
F_T = b + \eta \sum_{t=1}^{T} c^{\,T-t}\, h_t
```

which is why the learning rate cannot stand in for the rate: $\eta$ scales every tree alike, and the factor weighs a tree by its age.

Two things follow from the factor. A tree grown at round `t` of `T`, counting from 1, ends up weighing `c^(T-t)` in constant mode, so an early tree counts for less than a late one: at rate 0.01 and learning rate 0.08 over 880 rounds the first tree ends at about half the value it was fitted with. And every round re-fits the slice of the model the factor just took away, so the model keeps correcting its early rounds where plain boosting only adds to them. It is the same parameter CatBoost calls `model_shrink_rate`, and CatBoost turns it on (0.01) by itself whenever a monotone constraint is set. bonsai never sets it for you.

It pays where early trees commit to something later rounds cannot take back, and a constrained levelwise fit is the measured case. Levelwise, depth 6, learning rate 0.08, 400 rounds, five random splits of California Housing, R²:

| constraint | rate 0 | rate 0.01 | CatBoost, rate 0.01 |
|---|---|---|---|
| none | 0.8370 | 0.8370 | 0.8361 |
| `+1` MedInc | 0.8251 | **0.8347** | 0.8343 |
| `+1` MedInc, `+1` AveRooms, `-1` AveOccup | 0.8198 | **0.8322** | 0.8319 |

A constrained fit gains on every split and an unconstrained one does not move, so treat it as a knob to try beside a monotone constraint, not a default.

The node-splitting growers gain more, given the rounds to show it. Depthwise at depth 6 and leafwise at 31 leaves on the same data, each arm read at its best round of 1,000:

| constraint | depthwise, rate 0 | depthwise, rate 0.01 | leafwise, rate 0 | leafwise, rate 0.01 |
|---|---|---|---|---|
| none | 0.8461 | 0.8486 | 0.8473 | **0.8550** |
| `+1` MedInc | 0.8292 | 0.8502 | 0.8319 | **0.8557** |
| `+1` MedInc, `+1` AveRooms, `-1` AveOccup | 0.8210 | 0.8533 | 0.8241 | **0.8552** |

A constrained fit at rate 0.01 reads as well as an unconstrained one here, and a learning rate four times smaller over four times the rounds recovers 0.002 of the gain, so the learning rate does not stand in for the rate. Three things to know before trying it. It needs rounds: the plain constrained fit peaks near round 400 and the shrunk one is still rising at 1,000, so a fit of a few hundred rounds sees part of the gain or none. More is not better: rate 0.03 gives most of it back. And it is not free everywhere: on a synthetic target with little noise every unconstrained fit lost 0.003 to 0.007, so read it on held-out data ([decision 184](../decisions.md#184-the-node-growers-do-not-score-a-constrained-split-at-its-clamped-child-values-declined-by-measurement) has the other datasets).

**It is a penalty on the distance from the initial score.** The shrink step is $\tilde F = F - \eta s\,(F - b)$, one gradient step of size $\eta$ on $\tfrac{s}{2}(F - b)^2$, which is why the factor carries the learning rate. Plain boosting under squared error runs toward the training target $y$ at any learning rate. A shrunk fit settles short of it: with a tree that fits its residuals exactly, at $b + (y - b) / (1 + s - s\eta)$, which is the ridge answer $b + (y - b)/(1 + s)$ as the learning rate goes to 0. The learning rate sets how fast a fit moves and the rate sets where it stops. One row followed by hand at rate 0.4 and learning rate 0.5 (a factor of 0.8), from an initial score of 0 toward a target of 10:

| round | model before | after the factor | residual | added | model after |
|---|---|---|---|---|---|
| 1 | 0 | no factor in round 1 | 10 | 5 | 5 |
| 2 | 5 | 4 | 6 | 3 | 7 |
| 3 | 7 | 5.6 | 4.4 | 2.2 | 7.8 |

The model is heading for 10 / 1.2 = 8.33, and after three rounds the first tree's 5 counts for $5 \times 0.8^2 = 3.2$. The same settling point on a fit, where one binary feature and a depth-1 tree let every round fit its residuals exactly, and the initial score is 5:

```python {.run}
import numpy as np
import bonsai

X = np.repeat([0.0, 1.0], 500).astype(np.float32).reshape(-1, 1)
y = np.where(X[:, 0] > 0.5, 7.0, 3.0).astype(np.float32)
ends = np.array([[0.0], [1.0]], dtype=np.float32)

for rate in (0.0, 0.4):
    params = {"tree.lambda_l2": 0.0, "booster.model_shrink_rate": rate}
    model = bonsai.BonsaiRegressor(n_iters=80, learning_rate=0.5, max_depth=1, params=params)
    model.fit(X, y)
    # Rate 0 reaches the targets; rate 0.4 stops at 5 -/+ 2 / 1.2.
    print(f"rate {rate}: settles at", model.predict(ends).round(3))
```

**The initial score stays put by default.** The trees shrink toward the initial score, `F <- init + c * (F - init)`, so the model's level is never part of what a round gives back. `booster.model_shrink_init=true` scales the initial score with the trees, `F <- c * F`, which is what CatBoost does and what to set when you need to reproduce a CatBoost model. In the penalty's terms that form pulls the model toward zero where the default pulls it toward the initial score. The two agree when the target's mean is near zero. They do not when it is far from zero: on YearPredictionMSD, whose target is a year near 1998, the default reads R² 0.296 and the CatBoost form reads -2.55 on bonsai and on CatBoost alike, because every round has to re-learn the part of the mean the factor took away and never catches up.

**The saved model is still a plain sum of trees.** When the fit ends the factors are folded into the leaf values once, in double precision, so `init + learning_rate * sum(trees)` is the model and nothing that reads a model file needs to know shrinkage happened. The model also keeps each round's running product, so a model cut at round `k` is exactly the model a `k`-round fit returns: `predict(num_iteration=k)`, `staged_predict`, the round early stopping keeps, and a warm start that continues the fit all read it. One limit comes with storing leaves as floats: a cut whose rounds have faded past 2^64 against the model's last round raises instead of answering. At rate 0.01 and learning rate 0.08 that is 55,000 rounds back; at a factor of one half it is 64.

```python {.run}
import numpy as np
import bonsai

rng = np.random.default_rng(0)
X = rng.normal(size=(4000, 8)).astype(np.float32)
y = (np.sin(2.0 * X[:, 0]) + X[:, 1] + rng.normal(0, 0.3, 4000)).astype(np.float32)

shrink = {"booster.model_shrink_rate": 0.5}
full = bonsai.BonsaiRegressor(n_iters=100, learning_rate=0.1, params=shrink).fit(X, y)
short = bonsai.BonsaiRegressor(n_iters=40, learning_rate=0.1, params=shrink).fit(X, y)

# A 100-round model cut at round 40 is the 40-round fit.
print(
    "cut == short fit:",
    bool(np.allclose(full.predict(X, num_iteration=40), short.predict(X), atol=1e-4)),
)
```

Shrinkage lives in the booster, so it works with every grower and objective, on the host and on a CUDA grower, where it is one pass over the scores the device already holds. It cannot be combined with DART, which rescales earlier trees by its own rule. On a device-resident `Dataset`, predicting a shrunk model cut short of its full length takes the host walk; the whole model predicts on the device as any other ([decision 182](../decisions.md#182-model-shrinkage-in-the-booster-trees-shrink-toward-the-initial-score-adopted)).

## Gotchas & war stories

- **Rejecting the split isn't enough for monotonicity.** A split on an *unconstrained* feature can still create descendants that later violate the constrained feature's ordering; that's what the inherited `lo/hi` bounds prevent. A grower that vetoes violating splits but passes no bounds down produces trees that are monotone at each split and non-monotone end to end.
- **Leaf renewal would undo a monotone constraint without a second step.** MAE, Huber and Quantile replace every leaf value with a robust statistic of its residuals *after* the tree is grown, and that statistic has no reason to respect an ordering the growth-time machinery established. Levelwise handles it by projecting a second time, over the renewed table, with row counts as weights, since a renewed value is not a Newton step. The depthwise and leafwise growers hand each leaf's monotone bounds out with the tree and renewal clamps the renewed value back into them, so their violation is exactly zero as well.
- **Set `lambda_l1` relative to your leaf gradient sums.** The penalty subtracts a fixed amount from each sum, so a value that matters on one dataset can do nothing on another. On YearPredictionMSD, where sums run into the thousands, `lambda_l1=100` moved RMSE by under 0.1% for every library that has the knob ([the feature-gap record](https://github.com/daniel-m-campos/bonsai/blob/main/benchmarks/feature-gap-2026-07.md), section 4).
- **A feature outside every interaction group isn't banned**: it can still split, just never *with* anything else on the path.
