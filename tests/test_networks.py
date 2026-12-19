"""Numerical properties of TT matrices, rounding and cyclic networks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import (
    tensor_ring,
    tensor_ring_als,
    tensor_train,
    tensor_train_matrix,
    tr_to_tensor,
    tt_matrix_to_matrix,
    tt_round,
    tt_to_tensor,
)


def test_matrix_product_operator():
    """Row and column indices stay paired even for distinct mode sizes."""
    a = np.arange(6).reshape(2, 3) + 1j
    b = np.arange(8).reshape(4, 2)
    x = np.kron(a, b)
    cores = tensor_train_matrix(x, (2, 4), (3, 2), rank=1)
    assert [c.shape for c in cores] == [(1, 2, 3, 1), (1, 4, 2, 1)]
    assert_allclose(tt_matrix_to_matrix(cores), x, atol=1e-12)
    full = np.random.default_rng(42).normal(size=(12, 24))
    assert_allclose(
        tt_matrix_to_matrix(tensor_train_matrix(full, [3, 2, 2], [2, 3, 4])),
        full,
        atol=1e-12,
    )


def test_invalid_operator():
    """An operator needs matching orders and valid physical dimensions."""
    for rows, cols in [([2, 2], [4]), ([1, 2], [2, 2]), ([4], [4]), ([4, 0], [4, 1])]:
        with pytest.raises(ValueError):
            tensor_train_matrix(np.eye(4), rows, cols)
    with pytest.raises(ValueError):
        tt_matrix_to_matrix([np.ones((1, 2, 1))])


def test_tt_round():
    """Round a redundant complex train without modifying its cores."""
    rng = np.random.default_rng(77)
    x = np.einsum(
        "ia,ja,k->ijk", rng.normal(size=(5, 2)), rng.normal(size=(6, 2)), [1j, 3, 1]
    )
    cores = tensor_train(x)
    before = [c.copy() for c in cores]
    compressed = tt_round(cores, (2, 1))
    assert [c.shape[-1] for c in compressed] == [2, 1, 1]
    assert_allclose(tt_to_tensor(compressed), x, atol=1e-12)
    for old, new in zip(before, cores, strict=True):
        assert_array_equal(old, new)
    for core in compressed[1:]:
        matrix = core.reshape(core.shape[0], -1)
        assert_allclose(matrix @ matrix.conj().T, np.eye(len(matrix)), atol=1e-12)
    with pytest.raises(ValueError):
        tt_round([np.ones((1, 2, 2)), np.ones((3, 2, 1))], 1)


def test_cyclic_trace():
    """Compare contraction with a direct trace over a non-unit closure."""
    rng = np.random.default_rng(9)
    cores = [rng.normal(size=s) for s in ((2, 4, 3), (3, 2, 5), (5, 3, 2))]
    expected = np.einsum("aib,bjc,cka->ijk", *cores)
    assert_allclose(tr_to_tensor(cores), expected)
    with pytest.raises(ValueError):
        tr_to_tensor(cores[::-1])
    with pytest.raises(ValueError):
        tr_to_tensor(cores[:-1])
    with pytest.raises(ValueError):
        tr_to_tensor([np.eye(3)])


@pytest.mark.parametrize(
    "shape,ranks",
    [((4, 4), (2, 2)), ((4, 3, 4), (2, 2, 6, 2)), ((6, 3, 2, 5), (2, 3, 9, 10))],
)
def test_ring_svd(shape, ranks):
    """Sufficient cyclic bonds preserve an arbitrary complex array."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    cores = tensor_ring(x, ranks)
    assert cores[0].shape[0] == cores[-1].shape[-1] == 2
    assert_allclose(tr_to_tensor(cores), x, atol=1e-12)


def test_ring_fitting():
    """Rank-one and noisy cyclic fits obey the prescribed bond sizes."""
    x = np.einsum("i,j,k->ijk", [1, 2j], [3j, 2], [1, 3, 4])
    for method in (tensor_ring, tensor_ring_als):
        assert_allclose(tr_to_tensor(method(x, 1)), x, atol=1e-12)
    noisy = np.random.default_rng(12).normal(size=(3, 4, 5, 3))

    def fit(steps):
        cores = tensor_ring_als(noisy, [2, 1, 2, 2], max_iter=steps, tol=0)
        assert [c.shape[0] for c in cores] == [2, 1, 2, 2]
        return np.linalg.norm(noisy - tr_to_tensor(cores))

    assert fit(8) < fit(1)
    for ranks in ([2, 1], [1, 2, 2, 3], 3):
        with pytest.raises(ValueError):
            tensor_ring(x, ranks)
