"""Dense tensor decompositions with matching reconstruction functions."""

from ._cp import cp_als, cp_to_tensor, nonnegative_cp, nonnegative_cp_mu
from ._parafac2 import parafac2, parafac2_to_slices
from ._positive import nonnegative_tucker
from ._power import cp_power, symmetric_cp
from ._recovery import robust_pca, tensor_completion
from ._ring import tensor_ring, tensor_ring_als, tr_to_tensor
from ._structured import (
    HTNode,
    block_term,
    block_term_to_tensor,
    hierarchical_tucker,
    ht_to_tensor,
)
from ._train import (
    tensor_train,
    tensor_train_matrix,
    tt_matrix_to_matrix,
    tt_round,
    tt_to_tensor,
)
from ._train_ops import tt_add, tt_hadamard, tt_inner, tt_matvec
from ._tubal import t_svd, t_svd_to_tensor
from ._tucker import (
    hooi,
    hosvd,
    partial_tucker,
    partial_tucker_to_tensor,
    st_hosvd,
    tucker_to_tensor,
)
from ._variants import constrained_cp, masked_cp, randomized_cp

tucker = hooi

__all__ = [
    "HTNode",
    "block_term",
    "block_term_to_tensor",
    "constrained_cp",
    "cp_als",
    "cp_power",
    "cp_to_tensor",
    "hierarchical_tucker",
    "hooi",
    "hosvd",
    "ht_to_tensor",
    "masked_cp",
    "nonnegative_cp",
    "nonnegative_cp_mu",
    "nonnegative_tucker",
    "parafac2",
    "parafac2_to_slices",
    "partial_tucker",
    "partial_tucker_to_tensor",
    "randomized_cp",
    "robust_pca",
    "st_hosvd",
    "symmetric_cp",
    "t_svd",
    "t_svd_to_tensor",
    "tensor_completion",
    "tensor_ring",
    "tensor_ring_als",
    "tensor_train",
    "tensor_train_matrix",
    "tr_to_tensor",
    "tt_add",
    "tt_hadamard",
    "tt_inner",
    "tt_matrix_to_matrix",
    "tt_matvec",
    "tt_round",
    "tt_to_tensor",
    "tucker",
    "tucker_to_tensor",
]
