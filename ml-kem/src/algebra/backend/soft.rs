//! The portable kernels.

pub(super) use super::montgomery::ntt;
pub(crate) use super::montgomery::{
    matrix_multiply, matrix_transpose_multiply_and_ntt_inverse,
    multiply_accumulate_and_ntt_inverse, prepare,
};

use super::{Elem, NttMatrix, Vector};
use crate::{B32, param::CbdSamplingSize};
use array::{Array, ArraySize, typenum::U256};

/// Returns `None`: the portable code has no batched matrix expansion.
pub(super) fn matrix_sample_ntt<K: ArraySize>(
    _rho: &B32,
    _transpose: bool,
) -> Option<NttMatrix<K>> {
    None
}

/// Returns `None`: the portable code has no batched sampling.
pub(super) fn sample_poly_vec_cbd<Eta, K>(_sigma: &B32, _start_n: u8) -> Option<Vector<K>>
where
    Eta: CbdSamplingSize,
    K: ArraySize,
{
    None
}

/// Fills `coeffs` from the first XOF blocks and returns the number of coefficients.
pub(super) fn rej_uniform_initial(coeffs: &mut [Elem; 256], bytes: &[u8; 504]) -> usize {
    super::rej_uniform(coeffs, 0, bytes)
}

/// Returns `None`: `module-lattice` encodes for the portable code.
pub(super) fn byte_encode_12(_coefficients: &Array<Elem, U256>) -> Option<[u8; 384]> {
    None
}

/// Returns `None`: `module-lattice` decodes for the portable code.
pub(super) fn byte_decode_12(_bytes: &[u8; 384]) -> Option<Array<Elem, U256>> {
    None
}

/// Whether the kernels run assembly.
#[cfg(test)]
pub(crate) const IS_ASSEMBLY: bool = false;
