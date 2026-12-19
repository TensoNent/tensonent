"""Consensus ADMM for low-rank completion and robust tensor PCA."""

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import fold, tensor_norm, unfold

from ._common import iterations, observed


def _shrink(tensor, mode, cutoff):
    left, values, right = np.linalg.svd(unfold(tensor, mode), full_matrices=False)
    return fold((left * np.maximum(values - cutoff, 0)) @ right, mode, tensor.shape)


def _consensus(estimate, data, known, cutoff):
    if cutoff is None:
        return np.where(known, data, estimate)
    # Proximal step for the observed L1 residual, including complex magnitudes.
    difference = data - estimate
    return np.where(
        known,
        estimate + difference * (cutoff / np.maximum(np.abs(difference), cutoff)),
        estimate,
    )


def _recover(data, known, penalty, steps, tol):
    scale = tensor_norm(data) or 1.0
    data = data / scale
    current = data
    dual = np.zeros((data.ndim, *data.shape), dtype=data.dtype)
    rho = 1.0
    for _ in steps:
        blocks = np.stack(
            [
                _shrink(current - u, axis, 1 / (rho * data.ndim))
                for axis, u in enumerate(dual)
            ]
        )
        previous = current
        # There is one quadratic penalty per split, but only one data term.
        cutoff = None if penalty is None else penalty / (rho * data.ndim)
        current = _consensus(np.mean(blocks + dual, axis=0), data, known, cutoff)
        dual += blocks - current
        primal = tensor_norm(blocks - current) / np.sqrt(data.ndim)
        change = rho * tensor_norm(current - previous)
        if max(primal, change) <= tol:
            break
        # Balance primal and dual residuals, keeping unscaled multipliers fixed.
        if primal > 10 * change:
            rho *= 2
            dual /= 2
        elif change > 10 * primal:
            rho /= 2
            dual *= 2
    return current * scale


def tensor_completion(
    tensor: ArrayLike,
    mask: ArrayLike,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> np.ndarray:
    """Fill missing entries by minimizing the mean unfolding nuclear norm.

    True marks observed entries. Preserve those values exactly. False entries
    may contain NaNs. Each step computes one SVD per mode.
    """
    data, known = observed(tensor, mask)
    estimate = _recover(data, known, None, iterations(max_iter, tol), tol)
    return np.where(known, data, estimate)


def robust_pca(
    tensor: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    sparsity: float | None = None,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate low-rank signal and sparse errors with optional missing entries.

    Minimize the mean unfolding nuclear norm plus sparsity times the observed
    entrywise L1 error. By default average the inverse square roots of the
    larger dimensions of each unfolding. Off-mask errors are always zero.
    """
    if mask is None:
        mask = np.ones(np.shape(tensor), dtype=bool)
    data, known = observed(tensor, mask)
    if sparsity is None:
        sparsity = float(
            np.mean([1 / np.sqrt(max(n, data.size // n)) for n in data.shape])
        )
    if not np.isfinite(sparsity) or sparsity <= 0:
        raise ValueError("sparsity must be positive and finite")
    low = _recover(data, known, sparsity, iterations(max_iter, tol), tol)
    return low, np.where(known, data - low, 0)
