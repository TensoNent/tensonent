"""Low-rank and sparse separation, completion and irregular matrix slices."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import (
    parafac2,
    parafac2_to_slices,
    robust_pca,
    tensor_completion,
)


@pytest.mark.parametrize("shape", [(10, 12), (6, 7, 8)])
@pytest.mark.parametrize("phase", [1, 1j])
def test_separate_outliers(shape, phase):
    """Distinguish a dense constant signal from sparse large perturbations."""
    clean = np.full(shape, phase, dtype=np.result_type(phase, 1.0))
    corrupt = clean.copy()
    corrupt.flat[3] += 9
    corrupt.flat[-4] -= 6 * phase
    low, spikes = robust_pca(corrupt, tol=1e-9)
    assert_allclose(low, clean, atol=2e-6)
    assert_allclose(spikes, corrupt - clean, atol=2e-6)
    assert_allclose(low + spikes, corrupt)


def test_missing_recovery():
    """Both solvers ignore missing NaNs and maintain observed-entry identities."""
    x = np.ones((6, 7, 8))
    x[:, 1, :] = 1.25
    mask = np.random.default_rng(7).random(x.shape) > 0.1
    observed = np.where(mask, x, np.nan)
    completed = tensor_completion(observed, mask, tol=1e-10)
    assert_allclose(completed, x, atol=1e-6)
    assert_array_equal(completed[mask], x[mask])
    observed[0, 0, 0] = 9
    low, sparse = robust_pca(observed, mask=mask, sparsity=0.15, tol=1e-9)
    assert_allclose(low, x, atol=1e-5)
    assert_array_equal(sparse[~mask], 0)
    assert_allclose((low + sparse)[mask], observed[mask])


def test_recovery_limits():
    """The all-zero solution, invalid penalty and early termination are defined."""
    x = np.zeros((4, 5))
    assert_array_equal(robust_pca(x)[0], x)
    for penalty in (0, -1, np.nan):
        with pytest.raises(ValueError):
            robust_pca(x, sparsity=penalty)
    with pytest.raises(ValueError):
        tensor_completion(x, x != 0)
    x = np.eye(4)
    low, sparse = robust_pca(x, max_iter=1)
    assert_allclose(low + sparse, x)
    low, sparse = robust_pca(x, sparsity=0.01)
    assert_allclose(low, 0, atol=1e-7)
    assert_allclose(sparse, x, atol=1e-7)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_sparse_penalty_scale(order):
    """For a single spike, both the mean nuclear norm and the L1 norm are one."""
    data = np.zeros((2,) * order)
    data.flat[0] = 1.0
    low, sparse = robust_pca(data, sparsity=0.8)
    assert_allclose(low, 0, atol=1e-7)
    assert_allclose(sparse, data, atol=1e-7)
    low, sparse = robust_pca(data, sparsity=2.0)
    assert_allclose(low, data, atol=1e-7)
    assert_allclose(sparse, 0, atol=1e-7)


def test_variable_slices():
    """Fitted projections are orthonormal and shared factors fit variable rows."""
    rng = np.random.default_rng(19)
    right = rng.normal(size=(5, 2))
    basis = np.array([[1.0, 0.2], [0.2, 1.0]])
    scales = [[1, 2], [4, 1], [1, 1], [1, 5], [2, 3]]
    slices = [
        (np.linalg.qr(rng.normal(size=(i + 3, 2)))[0] @ basis * row) @ right.T
        for i, row in enumerate(scales)
    ]
    early = parafac2_to_slices(*parafac2(slices, 2, max_iter=1))
    assert not np.allclose(early[0], slices[0])
    model = parafac2(slices, 2, max_iter=500, tol=1e-11)
    fitted = parafac2_to_slices(*model)
    for projection, original, fit in zip(model[1], slices, fitted, strict=True):
        assert_allclose(projection.T @ projection, np.eye(2), atol=1e-12)
        assert_allclose(original, fit, atol=1e-6)
    for x in (np.zeros((2, 3, 4)), np.ones((2, 3, 4))):
        assert_allclose(parafac2_to_slices(*parafac2(x, 1)), x)


def test_slice_validation():
    """All slices share a column count and must admit the projection rank."""
    for slices in (
        [],
        [np.eye(3), np.eye(2)],
        [np.eye(3, dtype=complex)],
        [np.ones((2, 3, 4))],
        [np.eye(1)],
    ):
        with pytest.raises(ValueError):
            parafac2(slices, 2)
    a, b, c = np.ones((3, 1)), np.eye(1), np.ones((4, 1))
    projections = [np.eye(2, 1)] * 3
    for factors, matrices in [
        ((a, b), projections),
        ((a, b, c), projections[:1]),
        ((a, b, c), [np.eye(3)] * 3),
        ((a, b, np.eye(3)), projections),
    ]:
        with pytest.raises(ValueError):
            parafac2_to_slices(factors, matrices)
