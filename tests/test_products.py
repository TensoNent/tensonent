"""Check multilinear and Fourier products against direct formulas."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import t_svd, t_svd_to_tensor
from tensonent.tensor_algebra import (
    inner,
    mttkrp,
    multi_mode_product,
    outer,
    sample_khatri_rao,
    t_product,
    t_transpose,
)


def test_multiple_modes():
    """Contract vectors using original axis numbers even out of order."""
    x = np.arange(24).reshape(2, 3, 4)
    factors = [[1, 2], np.eye(3), [1, 1, 2, 3]]
    expected = np.einsum("ijk,i,aj,k->a", x, *factors)
    assert_array_equal(multi_mode_product(x, factors), expected)
    assert_array_equal(multi_mode_product(x, factors[::-1], [-1, 1, 0]), expected)
    with pytest.raises(ValueError):
        multi_mode_product(x, factors, [0, 1])
    with pytest.raises(ValueError):
        multi_mode_product(x, factors, [0, 1, -3])


def test_inner_outer():
    """Only inner products conjugate their first operand."""
    x = outer([1j, 1], [1, 2], [3j])
    assert_array_equal(x, [[[-3], [-6]], [[3j], [6j]]])
    assert inner(x, 1j * x) == 90j
    with pytest.raises(ValueError):
        inner(x, x.ravel())
    with pytest.raises(ValueError):
        outer([1], np.eye(2))


def test_mttkrp():
    """The selected mode is omitted and all remaining columns conjugated."""
    x = np.arange(24).reshape(2, 3, 4)
    a, b, c = np.eye(2) * 1j, np.ones((3, 2)), np.arange(8).reshape(4, 2)
    expected = np.einsum("ijk,ir,kr->jr", x, a.conj(), c)
    assert_allclose(mttkrp(x, [a, b, c], -2), expected)
    assert_allclose(mttkrp(x[0], [b, c], 0), x[0] @ c)
    for factors in ([a], [a, b, b], [a, b, c[:, :1]], [a, b, c[:, 0]]):
        with pytest.raises(ValueError):
            mttkrp(x, factors, 0)


def test_sampling():
    """Sampled rows and indices agree without constructing the full design."""
    a, b = np.arange(6).reshape(3, 2), np.arange(8).reshape(4, 2)
    rows, (i, j) = sample_khatri_rao([a, b], 20, random_state=10)
    assert_array_equal(rows, a[i] * b[j])
    assert rows.shape == (20, 2)
    for factors in ([], [b[:, 0]], [a, b[:, :1]], [a[:0]]):
        with pytest.raises(ValueError):
            sample_khatri_rao(factors, 1)
    with pytest.raises(ValueError):
        sample_khatri_rao([a], 0)


@pytest.mark.parametrize("depth", [1, 4, 5])
@pytest.mark.parametrize("complex_data", [True, False])
def test_t_product(depth, complex_data):
    """The tube product is circular convolution of matrix slices."""
    rng = np.random.default_rng(depth)
    x = rng.normal(size=(4, 3, depth))
    if complex_data:
        x = x + 1j * rng.normal(size=x.shape)
    y = rng.normal(size=(3, 2, depth))
    expected = np.stack(
        [
            sum(x[:, :, j] @ y[:, :, (i - j) % depth] for j in range(depth))
            for i in range(depth)
        ],
        axis=2,
    )
    assert_allclose(t_product(x, y), expected, atol=1e-12)
    assert_allclose(
        t_transpose(expected), t_product(t_transpose(y), t_transpose(x)), atol=1e-12
    )
    left, sigma, right = t_svd(x)
    assert left.shape == x.shape
    assert np.iscomplexobj(left) == complex_data
    assert_allclose(t_svd_to_tensor(left, sigma, right), x, atol=1e-12)
    identity = np.zeros_like(sigma)
    identity[:, :, 0] = np.eye(3)
    assert_allclose(t_product(t_transpose(left), left), identity, atol=1e-12)


def test_tubal_rank():
    """A rank-one t-product has one nonzero singular tube."""
    rng = np.random.default_rng(42)
    x = t_product(rng.normal(size=(3, 1, 5)), rng.normal(size=(1, 4, 5)))
    model = t_svd(x, 1)
    assert model[1].shape == (1, 1, 5)
    assert_allclose(t_svd_to_tensor(*model), x, atol=1e-12)
    with pytest.raises(ValueError):
        t_svd(x, 4)
    with pytest.raises(ValueError):
        t_svd(np.eye(3))
    with pytest.raises(ValueError):
        t_product(x, x)
    with pytest.raises(ValueError):
        t_transpose(np.eye(3))
