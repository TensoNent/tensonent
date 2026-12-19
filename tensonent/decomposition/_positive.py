"""Nonnegative Tucker factorization with alternating block updates."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import (
    mode_n_product,
    multi_mode_product,
    tensor_norm,
    unfold,
)

from ._common import as_tensor, iterations
from ._cp import _initialize, _nonnegative_update, _normalize, _ratio
from ._tucker import _sizes, tucker_to_tensor


def _factor_step(array, core, factors, mode, method):
    projected = core
    for axis, matrix in enumerate(factors):
        if axis != mode:
            projected = mode_n_product(projected, matrix, axis)
    design = unfold(projected, mode).T
    target = unfold(array, mode)
    current = factors[mode]
    if method == "hals":
        update = _nonnegative_update(target, design, current)
    else:
        update = current * _ratio(target @ design, current @ (design.T @ design))
    weights, factors[mode] = _normalize(update)
    np.moveaxis(core, mode, -1)[:] *= weights


def _update_core(array, core, factors):
    numerator = multi_mode_product(array, [f.T for f in factors])
    denominator = multi_mode_product(core, [f.T @ f for f in factors])
    core *= _ratio(numerator, denominator)


def nonnegative_tucker(
    tensor: ArrayLike,
    rank: int | Sequence[int],
    *,
    method: str = "hals",
    max_iter: int = 500,
    tol: float = 1e-8,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Fit nonnegative factors and core to real nonnegative data.

    Use HALS or multiplicative ('mu') factor updates and multiplicative core
    updates. Stop on small relative residual or change in relative residual.
    """
    array = as_tensor(tensor)
    if np.iscomplexobj(array) or np.any(array < 0):
        raise ValueError("expected a real nonnegative tensor")
    if method not in ("hals", "mu"):
        raise ValueError("method must be 'hals' or 'mu'")
    sizes = _sizes(array.shape, rank)
    scale = array.max() or 1.0
    array = array / scale
    rng = np.random.default_rng(0)
    factors = _initialize(array, sizes, rng, True)
    core = rng.uniform(0.5, 1.5, size=sizes)
    _update_core(array, core, factors)
    threshold = tol * tensor_norm(array)
    previous = np.inf
    for _ in iterations(max_iter, tol):
        for mode in range(array.ndim):
            _factor_step(array, core, factors, mode, method)
        _update_core(array, core, factors)
        error = tensor_norm(array - tucker_to_tensor(core, factors))
        if error <= threshold or abs(previous - error) <= threshold:
            break
        previous = error
    return core * scale, tuple(factors)
