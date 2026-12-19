"""Sampled, partially observed and mode-constrained CP least squares."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import sample_khatri_rao, tensor_norm, unfold

from ._common import as_tensor, iterations, observed, positive
from ._cp import (
    CPResult,
    _design,
    _initialize,
    _nonnegative_update,
    _normalize,
    cp_to_tensor,
)


def randomized_cp(
    tensor: ArrayLike,
    rank: int,
    n_samples: int,
    *,
    max_iter: int = 100,
    random_state: int | None = 0,
) -> CPResult:
    """Perform a fixed number of CP sweeps on uniformly sampled mode fibers.

    Each subproblem draws n_samples rows with replacement. Memory for the
    design scales with the sample count. Use substantially more rows than rank.
    """
    array = as_tensor(tensor)
    rank = positive(rank, "rank")
    if positive(n_samples, "n_samples") < rank:
        raise ValueError("use at least rank samples")
    rng = np.random.default_rng(random_state)
    factors = [_normalize(rng.normal(size=(size, rank)))[1] for size in array.shape]
    weights = np.zeros(rank)
    for _ in range(positive(max_iter, "max_iter")):
        for mode in range(array.ndim):
            design, indices = sample_khatri_rao(
                factors[:mode] + factors[mode + 1 :], n_samples, random_state=rng
            )
            fibers = np.moveaxis(array, mode, 0)[(slice(None), *indices)]
            # A sample can miss all the signal, especially on sparse inputs.
            if not np.any(fibers) or not np.any(design):
                continue
            update = np.linalg.lstsq(design, fibers.T, rcond=None)[0].T
            weights, factors[mode] = _normalize(update)
    return weights, tuple(factors)


def _masked_step(array, known, factors, mode):
    design = _design(factors[:mode] + factors[mode + 1 :])
    rows = unfold(array, mode)
    masks = unfold(known, mode)
    if not masks.any(axis=1).all():
        raise ValueError("every mode index needs at least one observation")
    update = np.stack(
        [
            np.linalg.lstsq(design[mask], row[mask], rcond=None)[0]
            for row, mask in zip(rows, masks, strict=True)
        ]
    )
    return _normalize(update)


def masked_cp(
    tensor: ArrayLike,
    rank: int,
    mask: ArrayLike,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> CPResult:
    """Fit CP to observed entries only. False mask entries may contain NaNs.

    Every mode index must have observations. Use cp_to_tensor to predict
    missing entries. Sparse observation patterns may give nonunique solutions.
    """
    array, known = observed(tensor, mask)
    rank = positive(rank, "rank")
    factors = _initialize(array, (rank,) * array.ndim, np.random.default_rng(0), False)
    previous = np.inf
    threshold = tol * tensor_norm(array)
    for _ in iterations(max_iter, tol):
        for mode in range(array.ndim):
            weights, factors[mode] = _masked_step(array, known, factors, mode)
        error = tensor_norm((array - cp_to_tensor(weights, factors))[known])
        if error <= threshold or abs(error - previous) <= threshold:
            break
        previous = error
    return weights, tuple(factors)


def _check_constraints(array, rank, constraints):
    if np.iscomplexobj(array) or len(constraints) != array.ndim:
        raise ValueError("use real data and one constraint per mode")
    for size, constraint in zip(array.shape, constraints, strict=True):
        if constraint not in (None, "nonnegative", "orthogonal"):
            raise ValueError("unsupported constraint")
        if constraint == "orthogonal" and size < rank:
            raise ValueError("orthogonal rank exceeds axis length")


def _constrained_step(target, design, current, weights, constraint):
    if constraint == "orthogonal":
        cross = target @ design
        relative = weights / (weights.max() or 1.0)
        left, _, right = np.linalg.svd(cross * relative, full_matrices=False)
        basis = left @ right
        # The new outer products are orthogonal. Absorb signs in the free signs
        # of the orthogonal columns, leaving nonnegative weights for other modes.
        scales = np.sum(basis * cross, axis=0)
        return np.abs(scales), basis * np.where(scales < 0, -1, 1)
    if constraint == "nonnegative":
        update = _nonnegative_update(target, design, current * weights)
    else:
        update = np.linalg.lstsq(design, target.T, rcond=None)[0].T
    return _normalize(update)


def constrained_cp(
    tensor: ArrayLike,
    rank: int,
    constraints: Sequence[str | None],
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> CPResult:
    """Fit real CP with independent constraints per mode.

    Use None for least squares, 'nonnegative' for HALS or 'orthogonal'
    for an orthogonal Procrustes update with orthonormal columns.
    """
    array = as_tensor(tensor)
    rank = positive(rank, "rank")
    _check_constraints(array, rank, constraints)
    factors = _initialize(array, (rank,) * array.ndim, np.random.default_rng(0), False)
    for i, constraint in enumerate(constraints):
        if constraint == "nonnegative":
            factors[i] = abs(factors[i])
    weights = np.ones(rank)
    previous = np.inf
    threshold = tol * tensor_norm(array)
    for _ in iterations(max_iter, tol):
        for mode, constraint in enumerate(constraints):
            design = _design(factors[:mode] + factors[mode + 1 :])
            weights, factors[mode] = _constrained_step(
                unfold(array, mode), design, factors[mode], weights, constraint
            )
        error = tensor_norm(array - cp_to_tensor(weights, factors))
        if error <= threshold or abs(previous - error) <= threshold:
            break
        previous = error
    return weights, tuple(factors)
