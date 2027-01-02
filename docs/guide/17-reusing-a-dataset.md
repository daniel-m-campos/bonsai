# 17. Reusing a Dataset: subsets, windows and memory

## The idea

Building a `Dataset` is two jobs: finding the cut points of every feature, and binning every cell under them. Both are paid once, and most real work then fits many models over pieces of the same matrix: a rolling window that moves forward a day at a time, the folds of a cross-validation, a feature-selection loop that drops columns, a grid of label sets over the same rows. This chapter is about paying for the matrix once across all of that, and about what each way of doing it holds in memory.

Three calls reuse a Dataset, and each does one thing:

| call | reuses | copies | result |
|---|---|---|---|
| `Dataset(X2, y2, reference=ds)` | the cut points | nothing; bins the new rows | a Dataset of other rows under the same cuts |
| `ds.subset(rows=..., columns=...)` | the bins | the kept cells, one byte each (two above 255 bins) | a Dataset of some of the rows and columns |
| `ds.with_labels(y2, weight=w2)` | the bins, in place | nothing | the same rows under other labels |

One rule covers all three, and it is the contract the rest of the chapter leans on: **a Dataset owns the binned data of exactly its rows and columns.** A subset is not a window onto its parent. It is a smaller Dataset, it fits at the speed of one, and a fit on it is the fit on `Dataset(X[rows], y[rows], reference=ds)`: on the CPU the two saved models are equal byte for byte. Only `with_labels` shares bins, because the labels and weights are all it changes. In the code these are `Dataset::select` and `Dataset::with_labels` in [`include/bonsai/dataset.hpp`](../../include/bonsai/dataset.hpp).

## What each call costs

One L40S, one window of 4.16 million rows by 2,160 float32 columns (9 GB of bins), bonsai 2.15.1:

| how the window's Dataset is made | seconds |
|---|---|
| `Dataset(X, y)`, finding its own cut points | 2.61 |
| `Dataset(X, y, bin_edges=...)`, edges for every column | 2.44 |
| `Dataset(X, y, reference=ds)`, `ds` on the host | 1.93 to 2.04 |
| `ds.subset(rows=...)`, `ds` on the device | pending |

<!-- lead: device gather time from the GPU run -->

Three things to take from it.

- **Cut points are worth sharing.** `reference=` was the fastest of the three builds, 0.57 to 0.68 s under the one that found its own cuts. It is also what makes two Datasets comparable: a model routes a Dataset by its bins only when the two share cut points, and has to go back to the raw rows otherwise.
- **A subset skips the binning.** It copies bins that already exist, on the device when the parent is there, and does not read the raw floats.
- **A build is paid once a window and a fit once a model.** With many fits a window, choose between the calls by memory and by what you still hold, not by build time.

## Recipes

### A rolling window, many fits per window

The raw matrix is at hand and each window is a contiguous slice of it. Bin each window as its own Dataset under shared cuts, and let go of it before the next one:

```python
# every params in grid names a CUDA grower, such as {"dispatch.grower_name": "cuda_depthwise"}
bins = bonsai.Dataset(X, y, weight=w)  # on the host, once: the cuts every window shares

for a, b in windows:
    ds = bonsai.Dataset(X[a:b], y[a:b], weight=w[a:b], reference=bins, device="cuda")
    models = [bonsai.train(params, ds) for params in grid]
    save(models)
    del ds, models  # the window's memory is reused by the next one
```

This holds one window on the device at a time. The reference stays on the host, where it costs host memory and no device memory. If the host Dataset over every row is too large or too slow to build, a device Dataset over a sample of rows serves as the reference instead; the cuts then come from the sample, so the models differ slightly from the ones the full reference gives.

### A window out of a Dataset that is already on the device

When the parent is already built and the raw rows are not at hand, or the windows are not contiguous, copy the window out of the parent:

```python
parent = bonsai.Dataset(X, y, weight=w, device="cuda")

for a, b in windows:
    ds = parent.subset(rows=slice(a, b))
    models = [bonsai.train(params, ds) for params in grid]
    save(models)
    del ds, models
```

The copy is made on the device and never passes through the host. The parent and one window are held together, so this needs the memory of both.

### Several label sets over the same rows

`with_labels` shares the bins, so any number of label sets over one window hold its bins once. Take the subset first and relabel it, so the rows are copied once and not once per label set:

```python
fold = parent.subset(rows=rows)
models = [
    bonsai.train(params, fold.with_labels(y_k[rows], weight=w_k[rows])) for y_k, w_k in targets
]
```

### Cross-validation folds

A fold is a subset. Scattered rows cost nothing extra at fit time, because the copy lays them out contiguously:

```python {.run}
import numpy as np
import bonsai

rng = np.random.default_rng(0)
X = rng.normal(size=(6000, 12)).astype(np.float32)
y = (X[:, 0] * 2.0 + X[:, 3] + rng.normal(0, 0.2, 6000)).astype(np.float32)
ds = bonsai.Dataset(X, y)

fold_of = rng.integers(0, 5, len(X))
params = {"booster.n_iters": 50, "tree.max_depth": 5}
for k in range(5):
    train = ds.subset(rows=fold_of != k)
    held = ds.subset(rows=fold_of == k)
    model = bonsai.train(params, train, eval_set=held)
    print(f"fold {k}: {train.n_rows} rows, held-out mse {model.eval_history[-1]:.4f}")

rows = np.flatnonzero(fold_of != 0)
again = bonsai.Dataset(X[rows], y[rows], reference=ds)
same = np.array_equal(
    bonsai.train(params, ds.subset(rows=rows)).predict(X),
    bonsai.train(params, again).predict(X),
)
print("a subset fits as a Dataset of its rows:", same)
```

### Dropping columns

`subset(columns=...)` keeps the named features, in the order given, renumbered from zero. A feature-selection loop ([chapter 14](14-feature-selection.md)) can therefore bin once and take a column subset for each feature set it tries. Passing both `rows=` and `columns=` makes one copy, where two calls make two.

## Memory

A binned cell is one byte, or two above 255 bins, so the bins of 4 million rows by 2,000 columns are 8 GB wherever they live. Four things decide what a process holds on the device:

1. **Every live Dataset holds its bins.** A subset holds its own next to its parent's until the parent is dropped.
2. **A `Model` keeps the Dataset it was trained on alive on the device.** Deleting the Dataset is not enough while a model trained on it is still referenced.
3. **bonsai keeps the device memory it frees**, and hands it to the next buffer that fits. `nvidia-smi` therefore counts freed blocks as well as live ones. `bonsai.cuda.memory_allocated()` reads what is in live buffers and `bonsai.cuda.memory_reserved()` what the process has taken from the driver.
4. **A device build from a host array first copies the raw floats to the device when they fit**, four bytes a cell, and frees that copy into the same pool. `Dataset(..., release_memory=True)` returns it to the driver when the build ends, with every other freed block ([chapter 10](10-gpu-training.md)).

The second point is the one that surprises. On one L40S, rolling three windows of 4.16 million rows by 2,160 columns (9 GB of bins each) with a new Dataset per window:

| what stays referenced between windows | device memory after windows 1, 2, 3 |
|---|---|
| nothing (`del ds, models`) | 9.7, 9.8, 9.8 GB |
| each window's Dataset and models | 10.2, 19.4, 28.6 GB |
| one model from the window before | 10.3, 19.0, 19.1 GB |

The last row came from a loop variable that still named the previous window's last model.

## Gotchas

- **A subset is a copy, so it costs memory.** Making ten folds of a Dataset and keeping all ten holds the bins ten times over. Make a fold, fit it, let it go.
- **A row named twice becomes two rows.** `subset(rows=bootstrap_draw)` is the Dataset of that draw: its copies take their own labels under `with_labels`, and a sampler draws among them as it would among any rows.
- **Raw rows are gathered late.** A subset of a Dataset built from a host array keeps its selection of that array and reads the floats only when something asks for raw rows: `predict` under a model of other cut points, or an `eval_set` scored under a warm start or above 255 bins. A fit never does. Leave the array unchanged until then, and expect a live subset to keep the whole array in host memory.
- **`.base` is always `None`.** No Dataset is a view of another. Code written when `subset(rows=...)` returned a view, which cost no memory and kept its parent alive, should read the recipes above.
