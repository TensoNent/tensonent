"""Independent data and constraint checks for CP variants."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import (
    constrained_cp,
    cp_power,
    cp_to_tensor,
    masked_cp,
    nonnegative_cp_mu,
    randomized_cp,
    symmetric_cp,
)


def test_short_budget():
    """Approximate solutions are usable even before convergence."""
    data = np.random.default_rng(98).normal(size=(3, 4, 5))
    for model in (
        masked_cp(data, 1, data != 0, max_iter=1),
        constrained_cp(data, 1, [None] * 3, max_iter=1),
        cp_power(data, 1, max_iter=1),
    ):
        assert np.linalg.norm(data - cp_to_tensor(*model)) < np.linalg.norm(data)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_symmetric_power(order):
    """Signed weights recover orthogonal components even for even order."""
    basis = np.linalg.qr(np.random.default_rng(42).normal(size=(4, 2)))[0]
    x = cp_to_tensor([-5, 3], [basis] * order)
    weights, factors = symmetric_cp(x, 2)
    assert_allclose(cp_to_tensor(weights, factors), x, atol=1e-8)
    for factor in factors:
        assert_array_equal(factors[0], factor)
        assert_allclose(factor.T @ factor, np.eye(2), atol=1e-8)


def test_power_complex():
    """Power updates conjugate every mode except the current one."""
    x = np.einsum("i,j,k->ijk", [1j, 3], [2, 1j, 4], [5, -1])
    assert_allclose(cp_to_tensor(*cp_power(x, 1)), x, atol=1e-10)
    zeros = np.zeros_like(x)
    assert_array_equal(cp_to_tensor(*cp_power(zeros, 2)), zeros)
    x = np.zeros((3, 4, 5))
    x[0, 1, 2], x[1, 2, 3] = 4, -2
    assert_allclose(cp_to_tensor(*cp_power(x, 2)), x, atol=1e-10)
    for invalid in [
        np.eye(3, dtype=complex),
        np.ones((2, 3)),
        np.arange(8).reshape(2, 2, 2),
    ]:
        with pytest.raises(ValueError):
            symmetric_cp(invalid, 1)


def test_symmetric_matrix_rank():
    """A matrix cannot provide more eigenvectors than its dimension."""
    with pytest.raises(ValueError):
        symmetric_cp(np.eye(3), 4)


def test_randomized_sparse():
    """Uninformative samples must not erase a component already recovered."""
    data = np.zeros((4, 5, 6))
    data[1, 2, 3] = 2
    result = cp_to_tensor(*randomized_cp(data, 1, 20))
    assert_allclose(result, data, atol=1e-12)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_extreme_magnitudes(scale):
    """Unit factors and accurate reconstruction survive very large scale changes."""
    data = np.ones((3, 4, 5)) * scale
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for model in (
            masked_cp(data, 1, data != 0),
            randomized_cp(data, 1, 10, max_iter=5),
            constrained_cp(data, 1, [None, "orthogonal", "nonnegative"]),
        ):
            assert_allclose(cp_to_tensor(*model) / scale, 1, atol=1e-12)


def test_randomized():
    """A sampled solve recovers independent components, including complex data."""
    rng = np.random.default_rng(2)
    factors = [rng.normal(size=(size, 2)) for size in (6, 7, 8)]
    factors[1] = factors[1] + 1j * rng.normal(size=(7, 2))
    x = np.einsum("ir,jr,kr->ijk", *factors)
    fit = randomized_cp(x, 2, 80, max_iter=70)
    assert_allclose(cp_to_tensor(*fit), x, atol=1e-7)
    assert_allclose(cp_to_tensor(*randomized_cp(np.zeros_like(x), 1, 10)), 0)
    with pytest.raises(ValueError):
        randomized_cp(x, 3, 2)


def test_masked_fit():
    """Missing values do not contribute to any of the row solves."""
    x = np.einsum("i,j,k->ijk", [1j, 3, 2], [2, 1j, 4], [5, -1, 3])
    mask = np.ones_like(x, dtype=bool)
    mask[0, 0, 0] = mask[2, 1, 2] = False
    observed = np.where(mask, x, np.nan)
    fit = masked_cp(observed, 1, mask, tol=1e-12)
    assert_allclose(cp_to_tensor(*fit), x, atol=1e-8)
    for invalid in [mask[0], mask.astype(int), ~mask]:
        with pytest.raises(ValueError):
            masked_cp(x, 1, invalid)
    with pytest.raises(ValueError):
        masked_cp(observed, 1, np.ones_like(mask))


def test_nonnegative_mu():
    """Multiplicative updates handle structural zeros and invalid data."""
    x = np.einsum("i,j,k->ijk", [0, 1, 3], [2, 1, 4], [5, 1])
    weights, factors = nonnegative_cp_mu(x, 1)
    assert all((f >= 0).all() for f in factors)
    assert_allclose(cp_to_tensor(weights, factors), x, atol=1e-10)
    with pytest.raises(ValueError):
        nonnegative_cp_mu(-x, 1)


def test_mode_constraints():
    """The Procrustes and nonnegative steps impose independent constraints."""
    rng = np.random.default_rng(4)
    a = rng.random((5, 2))
    b = np.linalg.qr(rng.normal(size=(6, 2)))[0]
    c = rng.normal(size=(7, 2))
    x = np.einsum("ir,jr,kr->ijk", a, b, c)
    weights, factors = constrained_cp(x, 2, ["nonnegative", "orthogonal", None])
    assert (factors[0] >= 0).all()
    assert_allclose(factors[1].T @ factors[1], np.eye(2), atol=1e-12)
    assert_allclose(cp_to_tensor(weights, factors), x, atol=1e-5)
    for constraints in ([None], [None, None, "bad"], ["orthogonal"] * 3):
        with pytest.raises(ValueError):
            constrained_cp(x, 6, constraints)
    with pytest.raises(ValueError):
        constrained_cp(x + 1j, 2, [None] * 3)
