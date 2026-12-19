"""Tree-structured cores and sums of Tucker blocks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tensonent.decomposition import (
    HTNode,
    block_term,
    block_term_to_tensor,
    hierarchical_tucker,
    ht_to_tensor,
    tensor_train,
    tensor_train_matrix,
    tt_add,
    tt_hadamard,
    tt_inner,
    tt_matvec,
    tt_to_tensor,
)


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4), (2, 1, 3, 4, 2)])
def test_nested_bases(shape):
    """Balanced recursive splits unroll to the original axis order."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    tree = hierarchical_tucker(x)
    assert tree.basis.shape[-1] == 1
    assert_allclose(ht_to_tensor(tree), x, atol=1e-12)


def test_hierarchical_truncation():
    """Cap internal transfer tensors as well as leaf ranks."""
    x = np.einsum("i,j,k,l->ijkl", [1, 2], [4, 5, 6], [1j, 3], [2, 1])
    tree = hierarchical_tucker(x, 1)
    assert tree.left.basis.shape == (1, 1, 1)
    assert tree.right.left.basis.shape == (2, 1)
    assert_allclose(ht_to_tensor(tree), x, atol=1e-12)
    for invalid in [
        tree.left.left,
        HTNode(np.ones((1, 1, 1)), tree.left),
        HTNode(np.ones((1, 2, 1)), tree.left, tree.right),
        HTNode(np.ones((1, 1, 2)), tree.left, tree.right),
    ]:
        with pytest.raises(ValueError):
            ht_to_tensor(invalid)


def test_block_terms():
    """Each fitted block has its own multilinear ranks and core."""
    x = np.zeros((5, 4, 4), dtype=complex)
    x[0, 0, 0], x[1, 1, 0], x[2, 2, 2] = 5, 4j, 2
    terms = block_term(x, [(2, 2, 1), 1])
    assert [core.shape for core, _ in terms] == [(2, 2, 1), (1, 1, 1)]
    assert_allclose(block_term_to_tensor(terms), x, atol=1e-12)
    x = np.random.default_rng(0).normal(size=(4, 4, 4))

    def error(steps):
        return np.linalg.norm(
            x - block_term_to_tensor(block_term(x, [1, 1], max_iter=steps))
        )

    assert error(5) < error(1)
    with pytest.raises(ValueError):
        block_term(x, [])
    with pytest.raises(ValueError):
        block_term_to_tensor([])
    with pytest.raises(ValueError):
        block_term_to_tensor([terms[0], (np.eye(3), [np.eye(3)] * 2)])


@pytest.mark.parametrize("shape", [(2, 3), (3, 2, 4, 2)])
def test_compressed_arithmetic(shape):
    """Compare operations on the cores with arithmetic on dense complex arrays."""
    rng = np.random.default_rng(33)
    x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    y = rng.normal(size=shape)
    a, b = tensor_train(x), tensor_train(y, 1)
    y = tt_to_tensor(b)
    assert_allclose(tt_inner(a, b), np.vdot(x, y), atol=1e-12)
    assert_allclose(tt_to_tensor(tt_hadamard(a, b)), x * y, atol=1e-12)
    assert_allclose(tt_to_tensor(tt_add(a, b)), x + y, atol=1e-12)
    rows = (2,) * len(shape)
    op = rng.normal(size=(np.prod(rows), x.size))
    result = tt_matvec(tensor_train_matrix(op, rows, shape), a)
    assert_allclose(tt_to_tensor(result).ravel(), op @ x.ravel(), atol=1e-12)


def test_train_edges():
    """Single-core sums and incompatible physical axes."""
    a = [np.ones((1, 4, 1))]
    assert_array_equal(tt_to_tensor(tt_add(a, a)), np.full(4, 2))
    with pytest.raises(ValueError):
        tt_add(a, tensor_train(np.eye(4)))
    with pytest.raises(ValueError):
        tt_inner(a, [np.ones((1, 2, 1))])
    with pytest.raises(ValueError):
        tt_matvec([np.ones((1, 3, 3, 1))], a)
