Choosing a model
================

Use :doc:`decomposition` for standard CP, HOSVD, HOOI and TT-SVD examples.
All examples below run with NumPy as the only runtime dependency. Iterative
methods can stop at local solutions. Compare reconstruction errors or evaluate
held-out entries when choosing ranks.

CP variants
-----------

All CP solvers return weights and one factor matrix per mode. Use
``cp_power`` for greedy rank-one extraction. For a real symmetric tensor,
``symmetric_cp`` returns signed weights and identical factors. The rank is
the number of terms in the sum.

>>> import numpy as np
>>> import tensonent.decomposition as td
>>> from tensonent.tensor_algebra import outer, tensor_norm
>>> vector = np.array([1., -2., 3.])
>>> symmetric = -outer(vector, vector, vector)
>>> fit = td.symmetric_cp(symmetric, 1)
>>> np.testing.assert_allclose(td.cp_to_tensor(*fit), symmetric, atol=1e-10)

For real nonnegative data choose between the HALS updates in
``nonnegative_cp`` and multiplicative updates in ``nonnegative_cp_mu``.
Use ``constrained_cp`` to select constraints independently for each mode.
A nonnegative factor can coexist with a signed factor.

>>> x = outer([1., 2., 3.], [1., 3., 2.], [-1., 2.])
>>> fit = td.constrained_cp(x, 1, ["nonnegative", "orthogonal", None])
>>> np.testing.assert_allclose(td.cp_to_tensor(*fit), x, atol=1e-8)
>>> bool((fit[1][0] >= 0).all())
True

When the full Khatri-Rao matrix is large, ``randomized_cp`` samples mode
fibers. It runs a fixed number of sweeps. Increase the sample count if
informative entries are rare. Individual samples can miss a component.
The input tensor still needs to fit in memory.

>>> sampled = td.randomized_cp(x, 1, n_samples=16, max_iter=5)
>>> np.testing.assert_allclose(td.cp_to_tensor(*sampled), x, atol=1e-10)

Incomplete and corrupted data
-----------------------------

A boolean mask has the same shape as the data. True means observed. Values
outside the mask are ignored, including NaNs. When the CP rank is known,
``masked_cp`` solves a separate least-squares problem for each factor row.
Hold out a few known entries to check predictive accuracy.

>>> known = np.ones(x.shape, dtype=bool)
>>> known[0, 0, 0] = False
>>> incomplete = np.where(known, x, np.nan)
>>> model = td.masked_cp(incomplete, 1, known)
>>> prediction = td.cp_to_tensor(*model)
>>> np.testing.assert_allclose(prediction[~known], x[~known], atol=1e-6)

Use ``tensor_completion`` for a rank-free fit that preserves the observed
values. Use ``robust_pca`` when observations can contain sparse outliers.
Increasing the sparsity penalty discourages assigning entries to the sparse
part. Both methods compute an SVD per mode per iteration and store multiple
arrays of the input size. A mask alone cannot guarantee unique recovery.

>>> clean = np.ones((6, 7, 8))
>>> mask = np.ones(clean.shape, dtype=bool)
>>> mask[1, 2, 0] = False
>>> filled = td.tensor_completion(np.where(mask, clean, np.nan), mask)
>>> np.testing.assert_allclose(filled, clean, atol=1e-6)
>>> noisy = clean.copy()
>>> noisy[1, 2, 0] += 9
>>> low, sparse = td.robust_pca(noisy)
>>> np.testing.assert_allclose(low, clean, atol=1e-5)
>>> np.testing.assert_allclose(low + sparse, noisy)

Matrices of different heights
-----------------------------

For real observations with a common set of columns and different row counts,
PARAFAC2 fits one orthonormal projection per slice. The returned factor
matrices have shapes (number of slices, R), (R, R) and (columns, R). The
projection of each slice has as many rows as the original and R columns.

>>> slices = [np.outer(np.arange(1, n + 1), [1., 2.]) for n in (3, 5, 4)]
>>> factors, projections = td.parafac2(slices, 1)
>>> restored = td.parafac2_to_slices(factors, projections)
>>> for expected, actual in zip(slices, restored, strict=True):
...     np.testing.assert_allclose(expected, actual, atol=1e-10)

Tucker variants
---------------

Sequential truncation with ``st_hosvd`` reduces the data before computing
each subsequent basis. Use ``partial_tucker`` to leave some axes untouched.
The order of modes determines the order of ranks and factors.

>>> modes = [2, 0]
>>> core, bases = td.partial_tucker(x, (1, 1), modes)
>>> core.shape
(1, 3, 1)
>>> np.testing.assert_allclose(td.partial_tucker_to_tensor(core, bases, modes), x)

For nonnegative inputs, ``nonnegative_tucker`` supports both HALS and
multiplicative factor updates. The core is always nonnegative.

>>> model = td.nonnegative_tucker(abs(x), 1, method="mu")
>>> np.testing.assert_allclose(td.tucker_to_tensor(*model), abs(x), atol=1e-8)

A hierarchical model groups consecutive modes in a balanced tree.
A block-term model sums Tucker tensors. Each block has its own rank.

>>> tree = td.hierarchical_tucker(x, rank=1)
>>> np.testing.assert_allclose(td.ht_to_tensor(tree), x)
>>> terms = td.block_term(np.diag([5., 2., 0.]), ranks=[1, 1])
>>> np.testing.assert_allclose(td.block_term_to_tensor(terms), np.diag([5., 2., 0.]))

Trains, operators and rings
---------------------------

A TT matrix pairs one row dimension and one column dimension per core.
The column dimensions must match the input vector's mode sizes. Sum and
product operations can grow bond ranks. Use ``tt_round`` to compress the
result, checking the approximation error after a rank reduction.

>>> train = td.tensor_train(x, 1)
>>> identity = td.tensor_train_matrix(np.eye(x.size), x.shape, x.shape, rank=1)
>>> applied = td.tt_matvec(identity, train)
>>> doubled = td.tt_round(td.tt_add(train, applied), rank=1)
>>> np.testing.assert_allclose(td.tt_to_tensor(doubled), 2 * x)
>>> np.testing.assert_allclose(td.tt_inner(train, train), tensor_norm(x)**2)

A tensor ring connects the first and last cores. For TR-SVD the product of
the first two ranks must fit the smaller dimension of the mode-zero
unfolding. ALS can fit prescribed ranks without this first-split restriction.

>>> ring = td.tensor_ring(x, rank=(1, 1, 1))
>>> np.testing.assert_allclose(td.tr_to_tensor(ring), x)

Third-order tensors with periodic tubes
---------------------------------------

The t-product treats the final axis as periodic. The tubal rank caps the
matrix rank of each frequency slice. The third output of ``t_svd`` is
already the adjoint right factor.

>>> from tensonent.tensor_algebra import t_product
>>> u, s, vh = td.t_svd(x, rank=1)
>>> np.testing.assert_allclose(t_product(t_product(u, s), vh), x, atol=1e-10)

Further reading
---------------

* `TensorLy decomposition reference <https://tensorly.org/stable/modules/api.html>`_
* `PARAFAC2 model and references <https://tensorly.org/stable/modules/generated/tensorly.decomposition.parafac2.html>`_
* `Tensor Ring Decomposition <https://arxiv.org/abs/1606.05535>`_
* `Tensor-Tensor Product Toolbox <https://arxiv.org/abs/1806.07247>`_

API reference
-------------

.. currentmodule:: tensonent.decomposition

.. autofunction:: cp_power
.. autofunction:: symmetric_cp
.. autofunction:: constrained_cp
.. autofunction:: randomized_cp
.. autofunction:: nonnegative_cp_mu
.. autofunction:: masked_cp
.. autofunction:: tensor_completion
.. autofunction:: robust_pca
.. autofunction:: parafac2
.. autofunction:: parafac2_to_slices
.. autofunction:: st_hosvd
.. autofunction:: partial_tucker
.. autofunction:: partial_tucker_to_tensor
.. autofunction:: nonnegative_tucker
.. autoclass:: HTNode
.. autofunction:: hierarchical_tucker
.. autofunction:: ht_to_tensor
.. autofunction:: block_term
.. autofunction:: block_term_to_tensor
.. autofunction:: tensor_train_matrix
.. autofunction:: tt_matrix_to_matrix
.. autofunction:: tt_add
.. autofunction:: tt_hadamard
.. autofunction:: tt_inner
.. autofunction:: tt_matvec
.. autofunction:: tt_round
.. autofunction:: tensor_ring
.. autofunction:: tensor_ring_als
.. autofunction:: tr_to_tensor
.. autofunction:: t_svd
.. autofunction:: t_svd_to_tensor
