"""Direct PARAFAC2 fitting for real matrix slices of unequal height."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import tensor_norm

from ._common import as_tensor, iterations, positive
from ._cp import _sweep


def parafac2_to_slices(
    factors: Sequence[ArrayLike], projections: Sequence[ArrayLike]
) -> tuple[np.ndarray, ...]:
    """Return each (P_i B diag(A_i) C transpose) as a separate matrix."""
    if len(factors) != 3 or any(np.ndim(f) != 2 for f in factors):
        raise ValueError("expected three factor matrices")
    a, b, c = (np.asarray(f) for f in factors)
    rank = a.shape[1]
    if not rank or b.shape != (rank, rank) or c.shape[1] != rank:
        raise ValueError("incompatible PARAFAC2 factor ranks")
    if len(projections) != len(a) or any(
        np.ndim(p) != 2 or np.shape(p)[1] != rank for p in projections
    ):
        raise ValueError("expected one projection with rank columns per slice")
    return tuple(((p @ b) * row) @ c.T for p, row in zip(projections, a, strict=True))


def _matrices(slices, rank):
    matrices = tuple(as_tensor(x) for x in slices)
    if not matrices or any(
        x.ndim != 2
        or np.iscomplexobj(x)
        or min(x.shape) < rank
        or x.shape[1] != matrices[0].shape[1]
        for x in matrices
    ):
        raise ValueError(
            "use real matrices with shared width and sufficient dimensions"
        )
    return matrices


def _project(x, row, b, c):
    left, _, right = np.linalg.svd((x @ c * row) @ b.T, full_matrices=False)
    return left @ right


def _update(matrices, factors):
    a, b, c = factors
    projections = tuple(
        _project(x, row, b, c) for x, row in zip(matrices, a, strict=True)
    )
    reduced = np.stack([p.T @ x for p, x in zip(projections, matrices, strict=True)])
    weights = np.ones(len(b))
    for _ in range(5):
        weights, _ = _sweep(reduced, weights, factors, "als")
    factors[0] *= weights
    return projections


def _residual(matrices, factors, projections):
    fitted = parafac2_to_slices(factors, projections)
    return np.sqrt(
        sum(tensor_norm(x - y) ** 2 for x, y in zip(matrices, fitted, strict=True))
    )


def parafac2(
    slices: Sequence[ArrayLike], rank: int, *, max_iter: int = 200, tol: float = 1e-8
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Fit variable-height slices with orthonormal projections and inner CP-ALS.

    Return (A, B, C) and one projection P_i per slice. The factors P_i B have
    a common Gram matrix across slices. Input matrices must share their width.
    """
    rank = positive(rank, "rank")
    matrices = _matrices(slices, rank)
    scale = max(abs(x).max() for x in matrices) or 1.0
    matrices = tuple(x / scale for x in matrices)
    _, _, right = np.linalg.svd(np.vstack(matrices), full_matrices=False)
    factors = [np.ones((len(matrices), rank)), np.eye(rank), right[:rank].T]
    previous = np.inf
    threshold = tol * np.sqrt(sum(tensor_norm(x) ** 2 for x in matrices))
    for _ in iterations(max_iter, tol):
        projections = _update(matrices, factors)
        error = _residual(matrices, factors, projections)
        if error <= threshold or abs(error - previous) <= threshold:
            break
        previous = error
    factors[0] *= scale
    return tuple(factors), projections
