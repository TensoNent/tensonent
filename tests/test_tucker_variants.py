"""Exercise sequential, partial and nonnegative Tucker models."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import (
    nonnegative_tucker,
    partial_tucker,
    partial_tucker_to_tensor,
    st_hosvd,
    tucker_to_tensor,
)


def test_sequential_truncation():
    """Sequential bases use the previous projection and preserve complex phases."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 4, 3)) + 1j * rng.normal(size=(2, 4, 3))
    assert_allclose(tucker_to_tensor(*st_hosvd(x)), x, atol=1e-12)
    core, factors = st_hosvd(x, (1, 2, 2))
    assert core.shape == (1, 2, 2)
    projected = np.einsum("ijk,ia->ajk", x, factors[0].conj())
    basis = np.linalg.svd(projected[0], full_matrices=False)[0][:, :2]
    assert_allclose(factors[1] @ factors[1].conj().T, basis @ basis.conj().T)


def test_partial_modes():
    """Ranks and output factors follow user order, including negative axes."""
    rng = np.random.default_rng(42)
    x = np.einsum(
        "ia,aj,k->ijk", rng.normal(size=(5, 2)), rng.normal(size=(2, 4)), [1, 2j, 3]
    )
    core, factors = partial_tucker(x, (1, 2), [-1, 0])
    assert core.shape == (2, 4, 1)
    assert [f.shape for f in factors] == [(3, 1), (5, 2)]
    assert_allclose(partial_tucker_to_tensor(core, factors, [2, 0]), x)
    with pytest.raises(ValueError):
        partial_tucker(x, 2, [0, -3])
    with pytest.raises(ValueError):
        partial_tucker(x, (2, 3), [1])
    with pytest.raises(ValueError):
        partial_tucker_to_tensor(core, [[1]], [2])


@pytest.mark.parametrize("method", ["mu", "hals"])
def test_nonnegative_tucker(method):
    """Both factor updates fit exact data and improve noisy approximations."""
    x = np.einsum("i,j,k->ijk", [0, 2, 1], [1, 4, 3], [3, 1])
    original = x.copy()
    model = nonnegative_tucker(x, 1, method=method)
    assert_allclose(tucker_to_tensor(*model), x, atol=1e-7)
    assert_array_equal(x, original)
    x = np.random.default_rng(123).random((4, 5, 3))
    core, factors = nonnegative_tucker(x, 2, method=method, max_iter=40, tol=0)
    assert all((f >= 0).all() for f in (core, *factors))
    first = nonnegative_tucker(x, 2, method=method, max_iter=1)
    assert np.linalg.norm(x - tucker_to_tensor(core, factors)) < np.linalg.norm(
        x - tucker_to_tensor(*first)
    )
    zeros = np.zeros_like(x)
    assert_array_equal(
        tucker_to_tensor(*nonnegative_tucker(zeros, 2, method=method)), zeros
    )


def test_nonnegative_limits():
    """Validate positivity and the update method."""
    for x in (-np.eye(3), np.eye(3, dtype=complex)):
        with pytest.raises(ValueError):
            nonnegative_tucker(x, 2)
    with pytest.raises(ValueError):
        nonnegative_tucker(np.eye(3), 2, method="unknown")
