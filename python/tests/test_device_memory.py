"""Tests for ``bonsai.cuda``'s memory figures and ``Dataset(release_memory=...)``.

The figures are the process's CUDA memory pool as the runtime counts it, so a
host-only build reads zero and the device cases need a card.
"""

from __future__ import annotations

import bonsai
import numpy as np
import pytest
from bonsai import _bonsai

requires_cuda = pytest.mark.skipif(
    not bonsai.cuda_available(), reason="no CUDA build or no visible device"
)

_PAIRS = {"booster.n_iters": "20", "tree.max_depth": "5", "dispatch.grower_name": "cuda_levelwise"}


def _wide_data(n=1_000_000, f=64, seed=0):
    """(X, y) whose float32 matrix is four times its one-byte binned plane."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, f), dtype=np.float32)
    return X, (X[:, 0] - X[:, 1]).astype(np.float32)


@pytest.mark.skipif(bonsai.cuda_available(), reason="a device is present")
def test_the_figures_read_zero_without_a_device():
    X, y = _wide_data(n=500, f=4)
    assert bonsai.Dataset(X, y, release_memory=True).device == "cpu"
    assert bonsai.cuda.memory_allocated() == 0
    assert bonsai.cuda.memory_reserved() == 0


@requires_cuda
@pytest.mark.parametrize("release_memory", [False, True])
def test_a_device_build_returns_its_raw_copy_when_asked(release_memory):
    """Binning a host array on the device copies the floats there first, four
    times the plane. The freed copy stays pooled for the next build by
    default, and ``release_memory=True`` returns it to the driver, so the
    process then holds about the plane. Either Dataset trains."""
    X, y = _wide_data()
    plane = X.size
    _bonsai._cuda_empty_cache()
    allocated = bonsai.cuda.memory_allocated()
    reserved = bonsai.cuda.memory_reserved()
    dataset = bonsai.Dataset(X, y, device="cuda", release_memory=release_memory)
    assert dataset.device == "cuda"
    assert plane <= bonsai.cuda.memory_allocated() - allocated < 2 * plane
    held = bonsai.cuda.memory_reserved() - reserved
    assert held < X.nbytes // 2 if release_memory else held >= X.nbytes
    assert bonsai.train(_PAIRS, dataset).predict(X[:8]).shape == (8,)


def _idle_bytes():
    return bonsai.cuda.memory_reserved() - bonsai.cuda.memory_allocated()


# INVARIANT: device-release-leaves-nothing-idle
@requires_cuda
def test_a_releasing_build_returns_an_earlier_pooled_copy():
    """A default build leaves its copy pooled, and the pool lends it to the
    next build's copy. A releasing build returns that too: it leaves the
    process holding what is in use, not what it held before plus its plane."""
    X, y = _wide_data()
    _bonsai._cuda_empty_cache()
    kept = bonsai.Dataset(X, y, device="cuda")
    assert _idle_bytes() >= X.nbytes // 2
    released = bonsai.Dataset(X, y, device="cuda", release_memory=True)
    assert kept.device == released.device == "cuda"
    assert _idle_bytes() < X.nbytes // 2


@requires_cuda
def test_releasing_builds_in_a_loop_do_not_accumulate():
    """Dropping a Dataset and building another must not climb back to what
    the process holds without the release."""
    X, y = _wide_data()
    _bonsai._cuda_empty_cache()
    for _ in range(4):
        dataset = bonsai.Dataset(X, y, device="cuda", release_memory=True)
        idle = _idle_bytes()
        del dataset
    assert idle < X.nbytes // 4
