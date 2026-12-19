"""Validation shared by tensor algebra and decomposition routines."""

from numbers import Integral


def as_integer(value: int, name: str) -> int:
    """Accept Python and NumPy integer indices, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)
