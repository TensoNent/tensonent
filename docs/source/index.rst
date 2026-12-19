TensoNent |release|
===================

TensoNent provides dense tensor algebra, factorization and reconstruction
using NumPy. Install it from the repository root
with Python 3.11 or newer. The installer will also install NumPy.

.. code-block:: console

   $ python -m pip install .

.. toctree::
   :maxdepth: 1

   decomposition
   models

Working with blocks
-------------------

Each entry of the first matrix scales a copy of the second matrix.
For example, the identity matrix places two copies of a row on the diagonal.

>>> import numpy as np
>>> from tensonent.tensor_algebra import kronecker
>>> identity = np.eye(2, dtype=int)
>>> kronecker(identity, [[2, 3]]).tolist()
[[2, 3, 0, 0], [0, 0, 2, 3]]

The order of the factors matters. When a vector is combined with a matrix,
NumPy treats the vector as a single row.

>>> kronecker([1, 2], [[3, 4]]).tolist()
[[3, 4, 6, 8]]
>>> kronecker([[3, 4]], [1, 2]).tolist()
[[3, 6, 4, 8]]

The full product is allocated in memory. Its element count is the product
of the input element counts. Check the dimensions before combining large
arrays.

Tensor operations
-----------------

Modes are zero-based. Negative modes count from the last axis. Unfolding
moves one axis to the front, then flattens the remaining axes in C order.
Keep the original shape to reverse the operation.

>>> from tensonent.tensor_algebra import fold, unfold, mode_n_product
>>> x = np.arange(12).reshape(2, 3, 2)
>>> unfold(x, 1).tolist()
[[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]]
>>> np.testing.assert_array_equal(fold(unfold(x, 1), 1, x.shape), x)
>>> mode_n_product(x, [1, 0, -1], 1).tolist()
[[-4, -4], [-4, -4]]

The Khatri-Rao product combines corresponding columns using Kronecker
products. The Hadamard product multiplies corresponding entries.

>>> from tensonent.tensor_algebra import contract, hadamard, khatri_rao, tensor_norm
>>> a, b = [[1, 2], [3, 4]], [[1, 0], [2, 1]]
>>> khatri_rao(a, b).tolist()
[[1, 0], [2, 2], [3, 0], [6, 4]]
>>> hadamard(a, b).tolist()
[[1, 0], [6, 4]]
>>> contract(a, b).tolist()
[[5, 2], [11, 4]]
>>> tensor_norm([3, 4j])
5.0

Use the original mode numbers when applying several vectors or matrices.
The inner product conjugates its first argument. The outer product and mode
products apply no conjugation.

>>> from tensonent.tensor_algebra import inner, outer, multi_mode_product
>>> outer([1, 2], [3, 4]).tolist()
[[3, 4], [6, 8]]
>>> inner([1j, 2], [1j, 2]).item()
(5+0j)
>>> multi_mode_product(x, [[1, 0], [0, 1]], modes=[0, -1]).tolist()
[1, 3, 5]

Algebra reference
-----------------

.. autofunction:: tensonent.tensor_algebra.kronecker
.. autofunction:: tensonent.tensor_algebra.khatri_rao
.. autofunction:: tensonent.tensor_algebra.hadamard
.. autofunction:: tensonent.tensor_algebra.unfold
.. autofunction:: tensonent.tensor_algebra.fold
.. autofunction:: tensonent.tensor_algebra.mode_n_product
.. autofunction:: tensonent.tensor_algebra.contract
.. autofunction:: tensonent.tensor_algebra.tensor_norm
.. autofunction:: tensonent.tensor_algebra.inner
.. autofunction:: tensonent.tensor_algebra.outer
.. autofunction:: tensonent.tensor_algebra.multi_mode_product
.. autofunction:: tensonent.tensor_algebra.mttkrp
.. autofunction:: tensonent.tensor_algebra.sample_khatri_rao
.. autofunction:: tensonent.tensor_algebra.t_product
.. autofunction:: tensonent.tensor_algebra.t_transpose
