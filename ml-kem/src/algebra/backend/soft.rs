//! The portable kernels.

pub(super) use super::montgomery::ntt;
pub(crate) use super::montgomery::{
    matrix_multiply, matrix_transpose_multiply_and_ntt_inverse,
    multiply_accumulate_and_ntt_inverse, prepare,
};

use super::Elem;

/// Fills `coeffs` from the first XOF blocks and returns the number of coefficients.
pub(super) fn rej_uniform_initial(coeffs: &mut [Elem; 256], bytes: &[u8; 504]) -> usize {
    super::rej_uniform(coeffs, 0, bytes)
}

/// Whether the kernels run assembly.
#[cfg(test)]
pub(crate) const IS_ASSEMBLY: bool = false;
