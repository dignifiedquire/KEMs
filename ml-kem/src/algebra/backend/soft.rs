//! The portable kernels.

pub(super) use super::montgomery::ntt;
pub(crate) use super::montgomery::{
    matrix_multiply, matrix_transpose_multiply_and_ntt_inverse,
    multiply_accumulate_and_ntt_inverse, prepare,
};

/// Whether the kernels run assembly.
#[cfg(test)]
pub(crate) const IS_ASSEMBLY: bool = false;
