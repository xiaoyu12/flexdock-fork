"""
Interrupt-safe on-disk caching for the truncated-series precomputations used by
the SO(3) and torus manifolds.

The precomputations in ``so3.py`` and ``torus.py`` run at import time and take
minutes, so their results are cached as ``.npy`` files in the current working
directory. Two properties matter and are provided here:

* **All-or-nothing reads.** A cache set is only used when *every* file in it
  loads successfully. Guarding on a single file and then loading its siblings
  means a process killed between two ``np.save`` calls poisons every later
  import with ``FileNotFoundError``.
* **Atomic writes.** Each array is written to a temporary file in the same
  directory and then ``os.replace``-d into place, which is atomic on POSIX.
  A reader therefore never observes a half-written file, and concurrent
  writers (e.g. DDP ranks racing on first import) cannot corrupt each other.
"""

import os

import numpy as np


def load_cache(names: list[str]) -> list[np.ndarray] | None:
    """Load every array in ``names``, or return ``None``.

    Returns ``None`` if any file is missing, truncated or otherwise unreadable,
    which signals the caller to recompute and overwrite the whole set.
    """
    if not all(os.path.exists(name) for name in names):
        return None

    arrays = []
    for name in names:
        try:
            arrays.append(np.load(name))
        except Exception:
            # Truncated or corrupt (e.g. killed mid-write by an older version
            # of this code). Treat the whole set as absent.
            return None
    return arrays


def save_cache(arrays: dict[str, np.ndarray]) -> None:
    """Atomically write ``{filename: array}``.

    Best-effort: a failure to persist the cache (read-only directory, full
    disk) must not take down a run that has already done the computation.
    """
    for name, array in arrays.items():
        # Keep the .npy suffix so np.save doesn't append one, and keep the temp
        # file in the destination directory so os.replace stays within a single
        # filesystem.
        tmp_name = f"{name}.{os.getpid()}.tmp.npy"
        try:
            np.save(tmp_name, array)
            os.replace(tmp_name, name)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
