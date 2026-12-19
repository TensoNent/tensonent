"""Greedy CP decomposition by rank-one power iteration and deflation."""

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import inner, mode_n_product, outer, tensor_norm

from ._common import as_tensor, positive
from ._cp import CPResult


def _direction(array, vectors, skip):
    value = array
    for axis in reversed(range(array.ndim)):
        if axis != skip:
            value = mode_n_product(value, vectors[axis].conj(), axis)
    norm = tensor_norm(value)
    return value / norm if norm else vectors[skip]


def _component(array, symmetric, steps, rng):
    vectors = [rng.normal(size=n) for n in array.shape]
    vectors = [v / tensor_norm(v) for v in vectors]
    if symmetric:
        vectors = [vectors[0]] * array.ndim
    for _ in steps:
        old = vectors.copy()
        if symmetric:
            vectors = [_direction(array, vectors, 0)] * array.ndim
        else:
            for axis in range(array.ndim):
                vectors[axis] = _direction(array, vectors, axis)
        # Compare directions up to sign or phase.
        if all(
            abs(inner(v, w)) >= 1 - 1e-14 for v, w in zip(old, vectors, strict=True)
        ):
            break
    return inner(outer(*vectors), array), vectors


def _power(array, rank, symmetric, steps, starts):
    residual = array.copy()
    weights = []
    factors = [[] for _ in array.shape]
    for _ in range(rank):
        rng, restarts = starts
        trials = (_component(residual, symmetric, steps, rng) for _ in restarts)
        weight, vectors = max(trials, key=lambda item: abs(item[0]))
        residual -= weight * outer(*vectors)
        weights.append(weight)
        for columns, vector in zip(factors, vectors, strict=True):
            columns.append(vector)
    return np.asarray(weights), tuple(np.column_stack(columns) for columns in factors)


def _starts(n_restarts, random_state):
    rng = np.random.default_rng(random_state)
    return rng, range(positive(n_restarts, "n_restarts"))


def cp_power(
    tensor: ArrayLike,
    rank: int,
    *,
    max_iter: int = 100,
    n_restarts: int = 10,
    random_state: int | None = 0,
) -> CPResult:
    """Extract rank-one terms by alternating power iteration and deflation.

    Keep the largest absolute projection across random restarts per component.
    Greedy deflation is best suited to separated, orthogonal components.
    """
    return _power(
        as_tensor(tensor),
        positive(rank, "rank"),
        False,
        range(positive(max_iter, "max_iter")),
        _starts(n_restarts, random_state),
    )


def symmetric_cp(
    tensor: ArrayLike,
    rank: int,
    *,
    max_iter: int = 100,
    n_restarts: int = 10,
    random_state: int | None = 0,
) -> CPResult:
    """Fit real symmetric data with a shared direction in every mode.

    Return signed weights and one copy of the shared factor per mode.
    Matrices use an exact symmetric eigendecomposition and require rank
    no larger than the matrix dimension.
    """
    array = as_tensor(tensor)
    rank = positive(rank, "rank")
    steps = range(positive(max_iter, "max_iter"))
    starts = _starts(n_restarts, random_state)
    if (
        np.iscomplexobj(array)
        or len(set(array.shape)) != 1
        or any(
            not np.allclose(array, array.swapaxes(0, i), rtol=1e-10, atol=0)
            for i in range(1, array.ndim)
        )
    ):
        raise ValueError("expected a real symmetric tensor")
    if array.ndim == 2:
        if rank > len(array):
            raise ValueError("matrix rank exceeds the number of eigenvectors")
        weights, basis = np.linalg.eigh(array)
        indices = np.argsort(-np.abs(weights))[:rank]
        return weights[indices], (basis[:, indices], basis[:, indices])
    return _power(array, rank, True, steps, starts)
