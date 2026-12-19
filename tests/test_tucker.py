"""Tucker reconstruction, subspaces and alternating refinement."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import hooi, hosvd, tucker, tucker_to_tensor


def test_tucker_formula():
    """Each factor applies to the matching axis of the core."""
    rng = np.random.default_rng(42)
    core = rng.normal(size=(2, 1, 3))
    factors = [rng.normal(size=s) for s in [(4, 2), (5, 1), (6, 3)]]
    expected = np.einsum("abc,ia,jb,kc->ijk", core, *factors)
    assert_allclose(tucker_to_tensor(core, factors), expected)


@pytest.mark.parametrize("shape", [(3, 5), (3, 2, 4), (7, 1, 2, 1)])
def test_full_hosvd(shape):
    """Full HOSVD preserves complex tensors even for tall unfoldings."""
    rng = np.random.default_rng(73)
    tensor = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    core, factors = hosvd(tensor)
    assert core.shape == shape
    for size, factor in zip(shape, factors, strict=True):
        assert_allclose(factor.conj().T @ factor, np.eye(size), atol=1e-12)
    assert_allclose(tucker_to_tensor(core, factors), tensor, atol=1e-12)


@pytest.mark.parametrize("method", [hosvd, hooi, tucker])
def test_multilinear_rank(method):
    """Recover a nonsymmetric tensor with known multilinear rank."""
    rng = np.random.default_rng(19)
    tensor = np.einsum(
        "ia,ja,k->ijk", rng.normal(size=(4, 2)), rng.normal(size=(5, 2)), [1j, 2, 3]
    )
    original = tensor.copy()
    core, factors = method(tensor, rank=(2, 2, 1))
    assert core.shape == (2, 2, 1)
    assert [factor.shape for factor in factors] == [(4, 2), (5, 2), (3, 1)]
    assert_allclose(tucker_to_tensor(core, factors), tensor, atol=1e-12)
    assert_array_equal(tensor, original)


def test_refinement():
    """Alternating optimization improves a noisy rank-limited fit."""
    tensor = np.random.default_rng(9).normal(size=(6, 5, 4))
    initial = tucker_to_tensor(*hosvd(tensor, 2))
    refined = tucker_to_tensor(*hooi(tensor, 2, max_iter=5, tol=0))
    assert np.linalg.norm(tensor - refined) < np.linalg.norm(tensor - initial)


def test_hooi_zero_input():
    """A zero tensor has a well-defined orthogonal representation."""
    tensor = np.zeros((4, 2, 3))
    assert_array_equal(tucker_to_tensor(*hooi(tensor, (3, 1, 1))), tensor)


@pytest.mark.parametrize("rank", [0, -1, 3, (1, 1), (1, 1, 4)])
def test_invalid_rank(rank):
    """Reject invalid or incompatible Tucker ranks."""
    with pytest.raises(ValueError):
        hosvd(np.ones((2, 3, 2)), rank)


@pytest.mark.parametrize("tensor", [[1, 2], np.empty((0, 3)), [[np.inf]], [[np.nan]]])
def test_invalid_input(tensor):
    """Decompositions require a finite nonempty tensor of order at least two."""
    with pytest.raises(ValueError):
        hosvd(tensor)


@pytest.mark.parametrize("kwargs", [{"max_iter": 0}, {"tol": -1}, {"tol": np.nan}])
def test_invalid_options(kwargs):
    """Reject invalid stopping criteria."""
    with pytest.raises(ValueError):
        hooi(np.ones((2, 3)), 1, **kwargs)


def test_invalid_tucker_factors():
    """Missing factors and vectors cannot reconstruct a Tucker tensor."""
    with pytest.raises(ValueError):
        tucker_to_tensor(np.eye(2), [np.eye(2)])
    with pytest.raises(ValueError):
        tucker_to_tensor(np.eye(2), [np.eye(2), [1, 2]])
