![TensoNent](https://raw.githubusercontent.com/TensoNent/tensonent/master/logo.png)

# TensoNent

[![CI](https://github.com/TensoNent/tensonent/actions/workflows/pythonpackage.yml/badge.svg?branch=master)](https://github.com/TensoNent/tensonent/actions/workflows/pythonpackage.yml)

TensoNent is a Python library for tensor algebra. Its current operation,
`kronecker`, computes the Kronecker product of two or more operands using NumPy.

## Installation

Use Python 3.11 or newer. To install this revision in a virtual environment,
run the following commands in a terminal with the environment activated.

```sh
git clone https://github.com/TensoNent/tensonent.git
cd tensonent
python -m pip install .
```

NumPy 1.24 or newer is the only runtime dependency. For published releases,
see [TensoNent on PyPI](https://pypi.org/project/tensonent/).

## Example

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

## Development

From the repository root, install the development tools and run the tests.

```sh
python -m pip install -r requirements.txt
python -m pytest --cov
```

See the [contributing guide](CONTRIBUTING.md) for environment setup, style
checks and packaging. The [API guide](docs/source/index.rst) includes examples
and notes on shapes. Report bugs on the [issue tracker](https://github.com/TensoNent/tensonent/issues).

## Authors and license

Created by [Milad Sadeghi.DM](https://github.com/EverLookNeverSee) with
[contributors](https://github.com/TensoNent/tensonent/graphs/contributors).
Distributed under the [MIT license](LICENSE).

## Contact

- [Email](mailto:TensoNent@Gmail.com)
- [Telegram](https://t.me/TensoNent)
