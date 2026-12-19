"""Independent numerical checks of tensor algebra conventions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.tensor_algebra import (
    contract,
    fold,
    hadamard,
    khatri_rao,
    mode_n_product,
    tensor_norm,
    unfold,
)


def test_khatri_rao():
    """Each column is a Kronecker product in operand order."""
    first = np.array([[1, 0], [3, -1]])
    second = np.array([[2, 6], [3, 5], [-1, 1]])
    third = np.array([[1, 1j], [2, -1]])
    expected = np.column_stack(
        [np.kron(np.kron(first[:, j], second[:, j]), third[:, j]) for j in range(2)]
    )
    assert_array_equal(khatri_rao(first, second, third), expected)
    assert khatri_rao(np.empty((2, 0)), np.empty((3, 0))).shape == (6, 0)


def test_hadamard():
    """Elementwise multiplication preserves the inputs and rejects broadcasting."""
    first = np.array([[2, -1], [1, 0]])
    other = [[1j, 2], [-3, 5]]
    assert_array_equal(hadamard(first, other, first), [[4j, 2], [-3, 0]])
    assert_array_equal(first, [[2, -1], [1, 0]])
    assert hadamard(4, -2) == -8
    with pytest.raises(ValueError):
        hadamard(first, [1, 2])


@pytest.mark.parametrize("shape", [(3,), (2, 3, 4), (1, 3, 1, 2), (3, 0, 4)])
def test_fold_round_trip(shape):
    """Negative modes and non-contiguous arrays round-trip, including empty axes."""
    tensor = np.arange(np.prod(shape)).reshape(shape)[::-1]
    for mode, size in enumerate(shape):
        matrix = unfold(tensor, mode - tensor.ndim)
        assert matrix.shape[0] == size
        assert_array_equal(fold(matrix, mode, shape), tensor)


def test_unfold_order():
    """The remaining indices advance in C order."""
    tensor = np.arange(12).reshape(2, 3, 2)
    assert_array_equal(unfold(tensor, 1), [[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]])


def test_mode_n_product():
    """Matrices replace one axis and vectors remove it without conjugation."""
    tensor = np.arange(24).reshape(2, 3, 4)
    matrix = np.arange(15).reshape(5, 3)
    vector = np.array([1j, 0, -1])
    assert_array_equal(
        mode_n_product(tensor, matrix, -2), np.einsum("ijk,lj->ilk", tensor, matrix)
    )
    assert_array_equal(
        mode_n_product(tensor, vector, 1), np.einsum("ijk,j->ik", tensor, vector)
    )
    assert mode_n_product([1, 2], [3, 4], 0) == 11


def test_contraction():
    """Check matrix products, a permutation of two axes, and an outer product."""
    tensor = np.arange(24).reshape(2, 3, 4)
    other = np.arange(60).reshape(4, 5, 3)
    assert_array_equal(
        contract(tensor, other, axes=([1, 2], [-1, 0])),
        np.einsum("ijk,klj->il", tensor, other),
    )
    assert_array_equal(contract([[2, 4]], [[1], [3]]), [[14]])
    assert_array_equal(contract([2, 4], [1, 3], 0), [[2, 6], [4, 12]])
    assert contract(tensor, tensor, 3) == (tensor**2).sum()


@pytest.mark.parametrize("scale", [1.0, 1e-250, 1e250])
def test_tensor_norm(scale):
    """Large and tiny complex values should not overflow or underflow."""
    assert_allclose(tensor_norm(np.array([3j, -4]) * scale), 5 * scale, atol=0)
    assert tensor_norm([]) == 0
    assert tensor_norm(np.zeros((3, 1, 2))) == 0
    assert tensor_norm(np.int8(-128)) == 128


@pytest.mark.parametrize(
    ("operation", "args"),
    [
        (khatri_rao, ([1, 2], [[1], [2]])),
        (khatri_rao, ([[1]], [[2, 3]])),
        (fold, ([[1]], 0, (1, -1))),
        (fold, ([[1, 2]], 0, (2, 1))),
        (fold, ([1, 2], 0, (2,))),
        (unfold, (1, 0)),
        (unfold, ([[1]], -3)),
        (unfold, ([[1]], 2)),
        (mode_n_product, ([[1]], [[1, 2]], 0)),
        (mode_n_product, ([[1]], 3, 0)),
        (mode_n_product, ([[1]], [[[1]]], 0)),
        (contract, ([1], [2], -1)),
        (contract, ([1], [2], 2)),
        (contract, ([1], [1, 2], 1)),
    ],
)
def test_invalid_shapes(operation, args):
    """Fail early for inconsistent shapes or modes."""
    with pytest.raises(ValueError):
        operation(*args)


@pytest.mark.parametrize("mode", [False, np.bool_(True), 0.5])
def test_invalid_mode_type(mode):
    """Mode indices must be integers."""
    with pytest.raises(TypeError):
        unfold([1], mode)
