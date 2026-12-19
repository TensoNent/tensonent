"""Tensor train cores and rank truncation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import tensor_train, tt_to_tensor


def test_tensor_train_exact():
    """Full TT-SVD preserves all modes and gives left-orthogonal cores."""
    rng = np.random.default_rng(81)
    tensor = rng.normal(size=(2, 3, 4, 2)) + 1j * rng.normal(size=(2, 3, 4, 2))
    cores = tensor_train(tensor)
    assert [core.shape for core in cores] == [
        (1, 2, 2),
        (2, 3, 6),
        (6, 4, 2),
        (2, 2, 1),
    ]
    for core in cores[:-1]:
        left = core.reshape(-1, core.shape[-1])
        assert_allclose(left.conj().T @ left, np.eye(left.shape[1]), atol=1e-12)
    assert_allclose(tt_to_tensor(cores), tensor, atol=1e-12)


@pytest.mark.parametrize("rank", [1, (1, 1), (1, 1, 1, 1)])
def test_tensor_train_rank_one(rank):
    """Support uniform ranks, internal ranks and explicit unit boundaries."""
    tensor = np.einsum("i,j,k->ijk", [1, 2], [3, 4, 5], [-2, 0, 1])
    cores = tensor_train(tensor, rank)
    assert [core.shape for core in cores] == [(1, 2, 1), (1, 3, 1), (1, 3, 1)]
    assert_allclose(tt_to_tensor(cores), tensor, atol=1e-12)


def test_truncated_matrix():
    """Rank-one TT-SVD on a matrix retains its dominant singular value."""
    tensor = np.diag([8, 3, 1])
    approx = tt_to_tensor(tensor_train(tensor, 1))
    assert_allclose(approx, np.diag([8, 0, 0]), atol=1e-12)
    assert_allclose(tt_to_tensor(tensor_train(tensor, 10)), tensor)


def test_reconstruct_cores():
    """Contraction must keep physical axes in order, even for singleton modes."""
    first = np.arange(6).reshape(1, 3, 2)
    middle = np.ones((2, 1, 3))
    last = np.arange(12).reshape(3, 4, 1)
    expected = np.einsum("ia,ajb,bk->ijk", first[0], middle, last[:, :, 0])
    assert_array_equal(tt_to_tensor([first, middle, last]), expected)


@pytest.mark.parametrize("rank", [0, (1,), (2, 3, 2, 1), (1, 3, 2, 2)])
def test_invalid_train_rank(rank):
    """Check bond counts and boundary ranks."""
    with pytest.raises(ValueError):
        tensor_train(np.ones((3, 2, 5)), rank)


@pytest.mark.parametrize(
    "cores",
    [
        [],
        [np.ones((2, 3))],
        [np.ones((2, 3, 1))],
        [np.ones((1, 2, 3))],
        [np.ones((1, 3, 2)), np.ones((3, 5, 1))],
    ],
)
def test_invalid_cores(cores):
    """Reject malformed chains before reconstruction."""
    with pytest.raises(ValueError):
        tt_to_tensor(cores)
