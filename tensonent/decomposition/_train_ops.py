"""Arithmetic on tensor train cores without dense reconstruction."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._train import _train_cores


def _pairs(left, right, order=3):
    a, b = _train_cores(left, order), _train_cores(right)
    if tuple(x.shape[-2] for x in a) != tuple(y.shape[1] for y in b):
        raise ValueError("train orders and contracted mode sizes must agree")
    return tuple(zip(a, b, strict=True))


def tt_inner(left: Sequence[ArrayLike], right: Sequence[ArrayLike]) -> np.number:
    """Contract two trains to a scalar, conjugating the first train."""
    pairs = _pairs(left, right)
    state = np.ones((1, 1), dtype=np.result_type(*pairs[0]))
    for a, b in pairs:
        state = np.einsum("ab,aic,bid->cd", state, a.conj(), b, optimize=True)
    return state[0, 0]


def tt_add(
    left: Sequence[ArrayLike], right: Sequence[ArrayLike]
) -> tuple[np.ndarray, ...]:
    """Add two trains with block-diagonal internal cores and summed bond ranks."""
    pairs = _pairs(left, right)
    if len(pairs) == 1:
        return (pairs[0][0] + pairs[0][1],)
    cores = [np.concatenate(pairs[0], axis=2)]
    for a, b in pairs[1:-1]:
        core = np.zeros(
            (len(a) + len(b), a.shape[1], a.shape[2] + b.shape[2]),
            dtype=np.result_type(a, b),
        )
        core[: len(a), :, : a.shape[2]] = a
        core[len(a) :, :, a.shape[2] :] = b
        cores.append(core)
    cores.append(np.concatenate(pairs[-1], axis=0))
    return tuple(cores)


def _combine(product):
    a, b, size, c, d = product.shape
    return product.reshape(a * b, size, c * d)


def tt_hadamard(
    left: Sequence[ArrayLike], right: Sequence[ArrayLike]
) -> tuple[np.ndarray, ...]:
    """Multiply two trains entrywise, taking products of the bond ranks."""
    return tuple(
        _combine(np.einsum("aic,bid->abicd", a, b)) for a, b in _pairs(left, right)
    )


def tt_matvec(
    operator: Sequence[ArrayLike], vector: Sequence[ArrayLike]
) -> tuple[np.ndarray, ...]:
    """Apply a TT matrix to a tensor train with matching column mode sizes."""
    return tuple(
        _combine(np.einsum("aijc,bjd->abicd", a, b))
        for a, b in _pairs(operator, vector, 4)
    )
