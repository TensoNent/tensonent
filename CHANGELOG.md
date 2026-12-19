# Changelog

## 0.2.0

### Compatibility

- Requires Python 3.11 or newer and NumPy 1.24 or newer. Users on older
  Python versions can continue to use 0.1.3 with a compatible NumPy installation.
- The public import remains `from tensonent.tensor_algebra import kronecker`.

### Changes

- Accept finite iterators and generators in any operand position.
- Declare NumPy as a runtime dependency so that clean installations work.
- Separate test and documentation dependencies from the installed library.
- Replace the old truth-value check with numerical and shape checks that
  cover the original three-matrix example and additional edge cases.
- Build the API reference from the installed version and run the examples in CI.

## 0.1.3

See the [previous release](https://github.com/TensoNent/tensonent/releases/tag/0.1.3).
