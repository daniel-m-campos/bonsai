"""The device memory a process holds on a CUDA device.

bonsai keeps the device blocks it frees and gives them to the next buffer,
because returning each one to the driver stalls a fit on some drivers. A
process therefore holds more than it is using. ``memory_reserved`` is what it
has taken from the driver, the figure ``nvidia-smi`` shows, and
``memory_allocated`` is the part in live buffers. The names are
``torch.cuda``'s for the same two figures. The largest block the pool keeps
is a Dataset build's copy of the raw matrix. ``Dataset(..., release_memory=True)``
returns it when the build ends, with every other block nothing is using.

    >>> import bonsai
    >>> ds = bonsai.Dataset(X, y, device="cuda")
    >>> bonsai.cuda.memory_allocated()  # the binned plane, one byte a value
    >>> bonsai.cuda.memory_reserved()  # the plane and the pooled raw copy
"""

from __future__ import annotations

from bonsai import _bonsai


def memory_allocated(device_id: int = 0) -> int:
    """Bytes of device memory in this process's live buffers.

    Live buffers are binned Datasets, and a fit's working buffers while it
    runs.

    Parameters
    ----------
    device_id : int, default 0
        The CUDA device to read.

    Returns
    -------
    int
        Bytes in use. Zero without a CUDA build or a device.
    """
    allocated, _ = _bonsai._cuda_memory(device_id)
    return allocated


def memory_reserved(device_id: int = 0) -> int:
    """Bytes this process holds from the device's driver.

    This is the figure ``nvidia-smi`` shows for the process. It stays above
    ``memory_allocated`` by what builds and fits have used and released,
    which the pool keeps for the next buffer.

    Parameters
    ----------
    device_id : int, default 0
        The CUDA device to read.

    Returns
    -------
    int
        Bytes held. Zero without a CUDA build or a device.
    """
    _, reserved = _bonsai._cuda_memory(device_id)
    return reserved
