![TensoNent](https://raw.githubusercontent.com/TensoNent/tensonent/master/logo.png)

# TensoNent

[![CI](https://github.com/TensoNent/tensonent/actions/workflows/pythonpackage.yml/badge.svg?branch=master)](https://github.com/TensoNent/tensonent/actions/workflows/pythonpackage.yml)

TensoNent is a NumPy library for dense tensor algebra and decomposition.
It fits CP, PARAFAC2, Tucker, block-term, tensor train, tensor ring and
t-SVD models. It also recovers missing entries and separates sparse errors.

## Installation

TensoNent 0.2.0 requires Python 3.11 or newer and installs NumPy 1.24 or newer
as its only runtime dependency. See the [changelog](https://github.com/TensoNent/tensonent/blob/master/CHANGELOG.md)
for compatibility notes.

To install the latest [published version](https://pypi.org/project/tensonent/)
in an active virtual environment, run the following command.

```sh
python -m pip install tensonent
```

If you install 0.1.3, install NumPy separately with `python -m pip install numpy`.

To try the development version, install the repository checkout.

```sh
git clone https://github.com/TensoNent/tensonent.git
cd tensonent
python -m pip install .
```

## Tensor algebra

```python
from tensonent.tensor_algebra import kronecker

blocks = kronecker([[1, 0], [0, 1]], [[2, 3]])
print(blocks.tolist())  # [[2, 3, 0, 0], [0, 0, 2, 3]]

values = kronecker([1, 2], [3, 4], -1)
print(values.tolist())  # [-3, -4, -6, -8]
```

The function accepts numeric scalars, arrays, regular nested sequences and
finite iterators. It combines factors from left to right. Scalar inputs return
a scalar. Array inputs produce a dense array, so memory use grows with the
product of the input sizes.

The [algebra guide](docs/source/index.rst) covers Khatri-Rao and Hadamard
products, sampling, MTTKRP, inner and outer products, contractions and
mode products. Modes are zero-based and support negative indices.
Unfolding keeps the other axes in C order.

## Tensor decomposition

Fit a rank-one CP model and check the reconstruction error.

```python
import numpy as np

from tensonent.decomposition import cp_als, cp_to_tensor
from tensonent.tensor_algebra import tensor_norm

x = np.einsum("i,j,k->ijk", [1, 2], [3, 4, 5], [2, -1])
weights, factors = cp_als(x, rank=1)
estimate = cp_to_tensor(weights, factors)
assert tensor_norm(x - estimate) / tensor_norm(x) < 1e-10
```

| Model | Fit | Reconstruct |
| --- | --- | --- |
| CP with alternating least squares | `cp_als(x, rank)` | `cp_to_tensor(weights, factors)` |
| Nonnegative CP | `nonnegative_cp` (HALS) or `nonnegative_cp_mu` | `cp_to_tensor(weights, factors)` |
| Greedy or symmetric CP | `cp_power` or `symmetric_cp` | `cp_to_tensor(weights, factors)` |
| Sampled, constrained or incomplete CP | `randomized_cp`, `constrained_cp` or `masked_cp` | `cp_to_tensor(weights, factors)` |
| Unequal matrix heights | `parafac2(slices, rank)` | `parafac2_to_slices(factors, projections)` |
| Higher-order SVD | `hosvd` or `st_hosvd` | `tucker_to_tensor(core, factors)` |
| Tucker with orthogonal iteration | `tucker(x, rank)` or `hooi(x, rank)` | `tucker_to_tensor(core, factors)` |
| Selected axes | `partial_tucker(x, rank, modes)` | `partial_tucker_to_tensor(core, factors, modes)` |
| Nonnegative Tucker | `nonnegative_tucker(x, rank)` | `tucker_to_tensor(core, factors)` |
| Hierarchical Tucker | `hierarchical_tucker(x, rank)` | `ht_to_tensor(tree)` |
| Sum of Tucker blocks | `block_term(x, ranks)` | `block_term_to_tensor(terms)` |
| Tensor train | `tensor_train(x, rank)` | `tt_to_tensor(cores)` |
| Tensor train matrix | `tensor_train_matrix(x, rows, cols, rank)` | `tt_matrix_to_matrix(cores)` |
| Tensor ring | `tensor_ring` or `tensor_ring_als` | `tr_to_tensor(cores)` |
| Circular convolution along tubes | `t_svd(x, rank)` | `t_svd_to_tensor(u, s, vh)` |

Use the [decomposition guide](docs/source/decomposition.rst) to choose ranks
and interpret approximation errors. The [extended examples](docs/source/models.rst)
cover the additional models, arithmetic on compressed trains, low-rank
completion and robust PCA.

## Development

From the repository root, install the development tools and run the tests.

```sh
python -m pip install -r requirements.txt
python -m pytest --cov
```

See the [contributing guide](https://github.com/TensoNent/tensonent/blob/master/CONTRIBUTING.md) for environment setup, style
checks and packaging. The [API guide](https://github.com/TensoNent/tensonent/blob/master/docs/source/index.rst) includes examples
and notes on shapes. Report bugs on the [issue tracker](https://github.com/TensoNent/tensonent/issues).

## Authors and license

Created by [Milad Sadeghi.DM](https://github.com/EverLookNeverSee) with
[contributors](https://github.com/TensoNent/tensonent/graphs/contributors).
Distributed under the [MIT license](https://github.com/TensoNent/tensonent/blob/master/LICENSE).

## Contact

- [Email](mailto:TensoNent@Gmail.com)
- [Telegram](https://t.me/TensoNent)
