Fitting and reconstructing tensors
==================================

The methods on this page accept finite, nonempty numeric arrays with at least two axes.
They use double precision and preserve complex values, except for
nonnegative CP, which requires real, nonnegative inputs. Models are dense.
Reconstructing a compressed model allocates an array of the original size.
See :doc:`models` for alternative solvers, constraints, structured data and
missing entries.

CP decomposition
----------------

A rank-R CP model sums R outer products. Each factor has one row per entry
in its mode and R columns. The weights carry the magnitudes of the terms.

>>> import numpy as np
>>> from tensonent.decomposition import cp_als, cp_to_tensor, nonnegative_cp
>>> from tensonent.tensor_algebra import tensor_norm
>>> x = np.einsum("i,j,k->ijk", [1, 2], [3, 4, 5], [2, -1])
>>> weights, factors = cp_als(x, rank=1)
>>> [factor.shape for factor in factors]
[(2, 1), (3, 1), (2, 1)]
>>> fitted = cp_to_tensor(weights, factors)
>>> tensor_norm(x - fitted) / tensor_norm(x) < 1e-10
True
>>> weights, factors = nonnegative_cp(abs(x), rank=1)
>>> all(np.all(factor >= 0) for factor in factors)
True
>>> np.testing.assert_allclose(cp_to_tensor(weights, factors), abs(x))

Both CP methods start from perturbed singular vectors. They run for at most
1,000 sweeps by default and can stop earlier. Use a fixed
``random_state`` for reproducibility. Different initializations can produce
different fits. For noisy data, compare reconstruction errors across seeds
and ranks. Compare reconstructed tensors because column order and signs
or phases can differ between equivalent decompositions.

Tucker decomposition
--------------------

Specify one rank per mode, each no greater than the corresponding dimension.
A single integer applies the same rank to every mode. HOSVD computes the
initial subspaces. HOOI, also exported as ``tucker``, refines them iteratively.

>>> from tensonent.decomposition import hosvd, tucker, tucker_to_tensor
>>> full = hosvd(x)
>>> np.testing.assert_allclose(tucker_to_tensor(*full), x)
>>> core, factors = tucker(x, rank=(1, 1, 1))
>>> core.shape
(1, 1, 1)
>>> np.testing.assert_allclose(tucker_to_tensor(core, factors), x)

For iterative fits, ``max_iter`` caps the number of sweeps. The stopping
tolerance measures progress. A small change between sweeps can occur even
when a chosen rank is too low to fit the data well.

Tensor train
------------

A train stores one three-dimensional core per mode. The two outside ranks
are one. For a tensor with N axes, specify N - 1 internal rank limits or
one limit for all bonds. Omitting the limits retains all singular values.

>>> from tensonent.decomposition import tensor_train, tt_to_tensor
>>> cores = tensor_train(x, rank=(1, 1))
>>> [core.shape for core in cores]
[(1, 2, 1), (1, 3, 1), (1, 2, 1)]
>>> np.testing.assert_allclose(tt_to_tensor(cores), x)

Decomposition reference
-----------------------

.. autofunction:: tensonent.decomposition.cp_als
.. autofunction:: tensonent.decomposition.nonnegative_cp
.. autofunction:: tensonent.decomposition.cp_to_tensor
.. autofunction:: tensonent.decomposition.hosvd
.. autofunction:: tensonent.decomposition.hooi
.. autofunction:: tensonent.decomposition.tucker_to_tensor
.. autofunction:: tensonent.decomposition.tensor_train
.. autofunction:: tensonent.decomposition.tt_to_tensor
