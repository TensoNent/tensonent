"""Balanced hierarchical subspaces and block-term Tucker models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import mode_n_product, tensor_norm, unfold

from ._common import as_tensor, iterations, positive
from ._tucker import hooi, tucker_to_tensor

Block = tuple[np.ndarray, tuple[np.ndarray, ...]]


class HTNode(NamedTuple):
    """Leaf matrix or transfer tensor with its two child subspaces."""

    basis: np.ndarray
    left: HTNode | None = None
    right: HTNode | None = None


def _compress(array, axis, count, rank):
    # After compressing a subtree its full span occupies exactly one axis.
    children = ()
    if count > 1:
        split = count // 2
        array, left = _compress(array, axis, split, rank)
        array, right = _compress(array, axis + 1, count - split, rank)
        children = (left, right)
        shape = array.shape
        array = array.reshape(*shape[:axis], -1, *shape[axis + 2 :])
    vectors, _, _ = np.linalg.svd(unfold(array, axis), full_matrices=False)
    basis = vectors[:, :rank].copy()
    reduced = mode_n_product(array, basis.conj().T, axis)
    if children:
        basis = basis.reshape(*shape[axis : axis + 2], -1)
    return reduced, HTNode(basis, *children)


def hierarchical_tucker(tensor: ArrayLike, rank: int | None = None) -> HTNode:
    """Project onto nested SVD bases over a balanced binary dimension tree.

    Compress consecutive axes bottom-up in left-to-right order. A scalar
    rank caps each non-root edge. Omit it to keep all singular directions.
    """
    array = as_tensor(tensor)
    if rank is not None:
        rank = positive(rank, "rank")
    split = array.ndim // 2
    partial, left = _compress(array, 0, split, rank)
    core, right = _compress(partial, 1, array.ndim - split, rank)
    return HTNode(core[..., None], left, right)


def _expand(node):
    if node.left is None and node.right is None and node.basis.ndim == 2:
        return node.basis
    if node.left is None or node.right is None or node.basis.ndim != 3:
        raise ValueError(
            "expected a leaf matrix or a transfer tensor with two children"
        )
    left, right = _expand(node.left), _expand(node.right)
    if node.basis.shape[:2] != (left.shape[-1], right.shape[-1]):
        raise ValueError("child ranks do not match transfer tensor")
    partial = np.tensordot(left, node.basis, axes=1)
    return np.moveaxis(np.tensordot(partial, right, axes=([-2], [-1])), -right.ndim, -1)


def ht_to_tensor(root: HTNode) -> np.ndarray:
    """Expand a hierarchical Tucker tree, removing its unit root rank."""
    if root.basis.ndim != 3 or root.basis.shape[-1] != 1:
        raise ValueError("expected a transfer tensor with a unit root rank")
    return _expand(root)[..., 0]


def block_term_to_tensor(terms: Sequence[Block]) -> np.ndarray:
    """Sum Tucker terms of identical expanded shape."""
    if not terms:
        raise ValueError("expected at least one block")
    result = tucker_to_tensor(*terms[0])
    for term in terms[1:]:
        block = tucker_to_tensor(*term)
        if result.shape != block.shape:
            raise ValueError("all terms must expand to the same shape")
        result = result + block
    return result


def _refit(residual, terms, index, rank):
    if index < len(terms):
        previous = terms[index]
        residual = residual + tucker_to_tensor(*previous)
        candidate = hooi(residual, rank, max_iter=5)
        # The previous core was fitted to a different residual.
        terms[index] = min(
            (candidate, previous),
            key=lambda term: tensor_norm(residual - tucker_to_tensor(*term)),
        )
    else:
        terms.append(hooi(residual, rank, max_iter=5))
    return residual - tucker_to_tensor(*terms[index])


def block_term(
    tensor: ArrayLike,
    ranks: Sequence[int | Sequence[int]],
    *,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> tuple[Block, ...]:
    """Fit a sum of Tucker blocks by cyclic residual minimization.

    Supply a uniform or multilinear rank for each block. Each block update
    takes up to five HOOI sweeps. Return one (core, factors) pair per block.
    """
    if len(ranks) == 0:
        raise ValueError("provide a rank for each block")
    residual = as_tensor(tensor)
    threshold = tol * tensor_norm(residual)
    previous = np.inf
    terms = []
    for _ in iterations(max_iter, tol):
        for index, rank in enumerate(ranks):
            residual = _refit(residual, terms, index, rank)
        error = tensor_norm(residual)
        if error <= threshold or abs(previous - error) <= threshold:
            break
        previous = error
    return tuple(terms)
