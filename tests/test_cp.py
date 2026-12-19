"""Independent CP reconstruction, convergence and nonnegative factor checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import cp_als, cp_to_tensor, nonnegative_cp


def test_cp_formula():
    """Scale each outer product exactly once and keep complex phases."""
    weights = np.array([3, -2j])
    factors = [np.eye(2), np.array([[1, 2], [3j, 4], [0, -2]]), np.array([[4, 5]])]
    expected = np.einsum("r,ir,jr,kr->ijk", weights, *factors)
    assert_allclose(cp_to_tensor(weights, factors), expected)


def test_complex_rank_one():
    """Recover a fourth-order complex rank-one tensor up to factor ambiguity."""
    tensor = np.einsum("i,j,k,l->ijkl", [1j, 2], [-3, 5j, 1], [1, 2j], [3])
    original = tensor.copy()
    weights, factors = cp_als(tensor, rank=1)
    assert_allclose(cp_to_tensor(weights, factors), tensor, atol=1e-12)
    assert_array_equal(tensor, original)
    assert_allclose(weights, [np.linalg.norm(tensor)])


@pytest.mark.parametrize("method", [cp_als, nonnegative_cp])
def test_separated_components(method):
    """Every independent diagonal component must survive initialization."""
    data = np.zeros((5, 5, 5))
    idx = np.arange(5)
    data[idx, idx, idx] = idx + 1
    result = method(data, rank=5)
    assert_allclose(cp_to_tensor(*result), data, atol=1e-7)


def test_complex_rank_two():
    """The least squares solve also preserves phases in coupled components."""
    rng = np.random.default_rng(0)
    factors = [
        rng.normal(size=(size, 2)) + 1j * rng.normal(size=(size, 2))
        for size in (4, 5, 6)
    ]
    data = np.einsum("ir,jr,kr->ijk", *factors)
    fit = cp_als(data, rank=2, max_iter=250, tol=1e-10)
    assert_allclose(cp_to_tensor(*fit), data, atol=1e-7)


@pytest.mark.parametrize("scale", [1e-220, 1e220])
@pytest.mark.parametrize("method", [cp_als, nonnegative_cp])
def test_terms_are_scaled_before_fitting(method, scale):
    """The input magnitude must not erase a small term or overflow a large one."""
    data = scale * np.einsum("i,j,k->ijk", [0, 3], [2, 1, 0], [1, 2])
    fit = cp_to_tensor(*method(data, rank=1))
    assert_allclose(fit / scale, data / scale, atol=1e-10)


def test_cp_als_rank_two():
    """Fit two coupled nonorthogonal components of a rectangular tensor."""
    rng = np.random.default_rng(42)
    original = [rng.normal(size=(size, 2)) for size in (5, 6, 4)]
    tensor = np.einsum("ir,jr,kr->ijk", *original)
    weights, factors = cp_als(tensor, rank=2, max_iter=500, tol=1e-12)
    assert weights.shape == (2,)
    assert [factor.shape for factor in factors] == [(5, 2), (6, 2), (4, 2)]
    for factor in factors:
        assert_allclose(np.linalg.norm(factor, axis=0), np.ones(2))
    assert_allclose(cp_to_tensor(weights, factors), tensor, atol=1e-8)


@pytest.mark.parametrize("method", [cp_als, nonnegative_cp])
def test_matrix_and_overcomplete_rank(method):
    """The two-mode case uses a single design factor."""
    matrix = np.array([[2, 1, 3], [4, 2, 6]])
    result = method(matrix, rank=3, max_iter=500, tol=1e-12)
    assert_allclose(cp_to_tensor(*result), matrix, atol=1e-7)


@pytest.mark.parametrize("method", [cp_als, nonnegative_cp])
def test_zero_tensor(method):
    """Zero input should not introduce NaNs in normalized factors."""
    tensor = np.zeros((2, 3, 4))
    weights, factors = method(tensor, rank=2)
    assert_array_equal(weights, [0, 0])
    assert_array_equal(cp_to_tensor(weights, factors), tensor)


def test_nonnegative_cp():
    """Recover two nonnegative components including structural zeros."""
    tensor = np.einsum(
        "ir,jr,kr->ijk",
        [[2, 0], [1, 1], [0, 2]],
        [[3, 0], [0, 4], [2, 1]],
        [[2, 1], [0, 2], [4, 0], [1, 3]],
    )
    weights, factors = nonnegative_cp(tensor, rank=2, max_iter=500, tol=1e-11)
    assert np.all(weights >= 0)
    assert all(np.all(factor >= 0) for factor in factors)
    assert_allclose(cp_to_tensor(weights, factors), tensor, atol=1e-6)


@pytest.mark.parametrize("method", [cp_als, nonnegative_cp])
def test_fixed_seed_and_iteration_limit(method):
    """A fixed seed produces the same limited fit for noisy inputs."""
    tensor = np.random.default_rng(11).random((3, 4, 5))

    def fit(seed):
        return cp_to_tensor(*method(tensor, 2, random_state=seed, max_iter=1))

    first = fit(19)
    assert_allclose(fit(19), first)
    assert not np.allclose(first, fit(20))
    assert np.linalg.norm(first - tensor) < np.linalg.norm(tensor)


@pytest.mark.parametrize("tensor", [[[-1.0]], [[1 + 0j]]])
def test_invalid_nonnegative_tensor(tensor):
    """Only nonnegative real data can be decomposed by nonnegative CP."""
    with pytest.raises(ValueError):
        nonnegative_cp(tensor, rank=1)


@pytest.mark.parametrize(
    "weights,factors",
    [
        ([1], []),
        ([1], [[[1]]]),
        ([[1]], [[[1]], [[1]]]),
        ([], [[], []]),
        ([1, 2], [np.eye(2), [[1]]]),
        ([1], [[1], [1]]),
    ],
)
def test_invalid_cp_shapes(weights, factors):
    """Require one weight per component and at least two aligned factor matrices."""
    with pytest.raises(ValueError):
        cp_to_tensor(weights, factors)


def test_invalid_cp_inputs():
    """Reject nonnumeric data, nonintegral ranks and nonpositive budgets."""
    with pytest.raises(TypeError):
        cp_als([["word"]], 1)
    with pytest.raises(TypeError):
        cp_als([[1]], 1.5)
    with pytest.raises(ValueError):
        cp_als([[1]], 0)
    with pytest.raises(ValueError):
        nonnegative_cp([[1]], 1, max_iter=0)
