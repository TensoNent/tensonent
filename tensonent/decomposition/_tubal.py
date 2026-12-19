"""Singular value decomposition under the circular t-product."""

import numpy as np
from numpy.typing import ArrayLike

from tensonent.tensor_algebra import t_product
from tensonent.tensor_algebra._products import _tubes

from ._common import as_tensor, positive


def t_svd(
    tensor: ArrayLike, rank: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return U, S and V adjoint for a third-order tensor, optionally truncated.

    The third axis contains tubes. S is diagonal in each frontal slice.
    The returned right factor already includes the t-transpose.
    """
    x = _tubes(as_tensor(tensor))
    limit = min(x.shape[:2])
    size = limit if rank is None else positive(rank, "rank")
    if size > limit:
        raise ValueError("rank exceeds the smaller matrix dimension")
    transform, inverse = (
        (np.fft.rfft, np.fft.irfft) if np.isrealobj(x) else (np.fft.fft, np.fft.ifft)
    )
    left, values, right = np.linalg.svd(
        np.moveaxis(transform(x), -1, 0), full_matrices=False
    )
    sigma = values[:, :size, None] * np.eye(size)

    def restore(frequencies):
        return inverse(np.moveaxis(frequencies, 0, -1), n=x.shape[2])

    return restore(left[:, :, :size]), restore(sigma), restore(right[:, :size])


def t_svd_to_tensor(left: ArrayLike, sigma: ArrayLike, right: ArrayLike) -> np.ndarray:
    """Reconstruct a t-SVD using two t-products."""
    return t_product(t_product(left, sigma), right)
