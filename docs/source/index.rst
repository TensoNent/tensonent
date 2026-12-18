TensoNent |release|
===================

TensoNent computes Kronecker products of two or more scalars, vectors,
matrices or higher-dimensional arrays. Install it from the repository root
with Python 3.11 or newer. The installer will also install NumPy.

.. code-block:: console

   $ python -m pip install .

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

API reference
-------------

.. autofunction:: tensonent.tensor_algebra.kronecker
