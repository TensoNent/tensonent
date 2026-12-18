"""Numerical and public API checks for the Kronecker product."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.tensor_algebra import kronecker


def test_three_matrices():
    """Check all 144 entries from the original regression case."""
    first = np.array([[1, 2, 3], [4, 5, 6]])
    second = np.array([[1, 2], [3, 4]])
    third = np.array([[5, 6], [7, 8], [9, 10]])

    # Group row indices, then column indices, to form the product's blocks.
    expected = np.einsum("ij,kl,mn->ikmjln", first, second, third).reshape(12, 12)
    assert_array_equal(kronecker(first, second, third), expected, strict=True)


@pytest.mark.parametrize(
    ("operands", "expected"),
    [
        pytest.param(([0, -2, 3], (4, 5)), [0, 0, -8, -10, 12, 15], id="vectors"),
        pytest.param(([[1, 2], [-1, 0]], 3), [[3, 6], [-3, 0]], id="scale"),
        pytest.param(([1, 2], [[3], [4]]), [[3, 6], [4, 8]], id="mixed-ranks"),
        pytest.param(([[[1]], [[2]]], [[3, 4]]), [[[3, 4]], [[6, 8]]], id="tensor"),
        pytest.param(
            ([1, 2], [3], [4, 5], [-1, 0]),
            [-12, 0, -15, 0, -24, 0, -30, 0],
            id="four-factors",
        ),
        pytest.param(([1j, 2], [1 + 1j]), [-1 + 1j, 2 + 2j], id="complex"),
    ],
)
def test_product_values_and_shape(operands, expected):
    """Preserve factor order, including for higher ranks and extra operands."""
    result = kronecker(*operands)
    assert result.shape == np.shape(expected)
    assert_array_equal(result, expected)


def test_scalars():
    """All scalar inputs produce a scalar, including keyword arguments."""
    result = kronecker(p_1=2, p_2=-1.5)
    assert np.isscalar(result)
    assert result == -3


def test_float_precision_and_dtype():
    """Keep the precision of single-precision arrays."""
    data = np.array([0.1, 0.3], dtype=np.float32)
    result = kronecker(data, data)
    assert result.dtype == np.float32
    assert_allclose(result, [0.01, 0.03, 0.03, 0.09], rtol=1e-6)


def test_empty_dimension():
    """An empty axis still contributes to the result shape."""
    result = kronecker(np.empty((2, 0)), np.ones((3, 4)))
    assert result.shape == (6, 0)


def test_iterators():
    """Accept one-shot iterators in every argument position."""
    result = kronecker(iter([1, 2]), (x for x in [3, 4]), iter([5]))
    assert_array_equal(result, [15, 20, 30, 40])


def test_ragged_input():
    """Surface NumPy's error when a sequence cannot form a regular array."""
    with pytest.raises(ValueError):
        kronecker([[1], [2, 3]], [1, 2])
