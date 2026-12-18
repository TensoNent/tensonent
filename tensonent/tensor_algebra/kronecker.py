"""Kronecker products of two or more operands."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike

Operand = ArrayLike | Iterator[ArrayLike]


def _as_operand(value: Operand) -> ArrayLike:
    """Materialize one-shot iterators that NumPy would treat as object scalars."""
    return tuple(value) if isinstance(value, Iterator) else value


def kronecker(p_1: Operand, p_2: Operand, *args: Operand) -> np.ndarray | np.generic:
    """Return the Kronecker product in the order the operands are given.

    Each operand can be a numeric scalar, an array-like object, or a finite
    iterator of values. Iterators are consumed once. Additional operands are
    combined from left to right using `numpy.kron`.

    The result is a NumPy scalar for scalar inputs and an array otherwise.
    NumPy aligns shapes by prepending axes of size one to lower-rank inputs,
    then multiplies the sizes along each axis.

    >>> kronecker([1, 2], [3, 4], -1).tolist()
    [-3, -4, -6, -8]
    """
    result = np.kron(_as_operand(p_1), _as_operand(p_2))
    for operand in args:
        result = np.kron(result, _as_operand(operand))
    return result
