//! The `provasm-ml-kem` routines for aarch64.

use crate::algebra::Elem;
use array::{Array, typenum::U256};
use provasm_ml_kem::{Aligned32, aarch64 as mlkem};

pub(super) type Buffer<const N: usize> = Aligned32<[i16; N]>;

/// Shows that the CPU has what the routines need. The backend is built only with NEON.
#[derive(Clone, Copy)]
pub(crate) struct Cpu;

impl Cpu {
    pub(super) fn detect() -> Option<Self> {
        Some(Self)
    }
}

/// Algorithm 9 for coefficients of at most 8191 in absolute value. Returns at most 23594.
pub(super) fn ntt(a: &mut Buffer<256>, _cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_ntt(&mut a.0);
}

/// Algorithm 10 times `2^16`, for any input. Returns at most 26624 in absolute value.
pub(super) fn ntt_inverse_to_montgomery(a: &mut Buffer<256>, _cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_intt(&mut a.0);
}

/// Reduces any input to `[0, q)`.
pub(super) fn reduce(a: &mut Buffer<256>, _cpu: Cpu) {
    mlkem::mlkem_reduce(&mut a.0);
}

/// Multiplies any input by `2^16`. Returns less than `q` in absolute value.
pub(super) fn to_montgomery(a: &mut Buffer<256>, _cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_tomont(&mut a.0);
}

pub(super) fn mulcache(x: &mut Buffer<128>, a: &Buffer<256>, _cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_mulcache_compute(&mut x.0, &a.0);
}

/// `sum_j a[j] * b[j] / 2^16` for `a` of at most 4096 in absolute value.
pub(super) fn basemul_k2(
    r: &mut Buffer<256>,
    a: &Buffer<512>,
    b: &Buffer<512>,
    cache: &Buffer<256>,
    _cpu: Cpu,
) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_basemul_k2(&mut r.0, &a.0, &b.0, &cache.0);
}

pub(super) fn basemul_k3(
    r: &mut Buffer<256>,
    a: &Buffer<768>,
    b: &Buffer<768>,
    cache: &Buffer<384>,
    _cpu: Cpu,
) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_basemul_k3(&mut r.0, &a.0, &b.0, &cache.0);
}

pub(super) fn basemul_k4(
    r: &mut Buffer<256>,
    a: &Buffer<1024>,
    b: &Buffer<1024>,
    cache: &Buffer<512>,
    _cpu: Cpu,
) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_basemul_k4(&mut r.0, &a.0, &b.0, &cache.0);
}

/// Algorithm 7, steps 3 to 15, from no coefficients. Returns their number, at most 256.
pub(super) fn rej_uniform(r: &mut [i16; 256], bytes: &[u8; 504], _cpu: Cpu) -> usize {
    #[cfg(test)]
    super::record_call();
    let n = mlkem::mlkem_rej_uniform_variable_time(r, bytes);
    usize::try_from(n).map_or(256, |n| n.min(256))
}

/// Algorithm 4 for `d = 12` and coefficients below 4096.
pub(super) fn to_bytes(r: &mut [u8; 384], a: &Buffer<256>, _cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_tobytes(r, &a.0);
}

/// Unpacks 12-bit values in the order of the routines, without reduction.
pub(super) fn from_bytes(bytes: &[u8; 384], _cpu: Cpu) -> Buffer<256> {
    let mut f = Aligned32([0; 256]);
    let (pairs, _) = f.0.as_chunks_mut::<2>();
    let (groups, _) = bytes.as_chunks::<3>();
    for ([d1, d2], [b0, b1, b2]) in pairs.iter_mut().zip(groups) {
        *d1 = i16::from(*b0) | (i16::from(*b1 & 0xf) << 8);
        *d2 = i16::from(*b1 >> 4) | (i16::from(*b2) << 4);
    }
    f
}

/// Reorders `T_q` coefficients from the order of FIPS 203 to the order of the routines.
pub(super) fn to_routine_order(_a: &mut Buffer<256>, _cpu: Cpu) {}

/// Returns `T_q` coefficients in `[0, q)` in the order of FIPS 203.
pub(super) fn to_fips_order(a: &Buffer<256>) -> Array<Elem, U256> {
    let mut out = Array::<Elem, U256>::default();
    for (coefficient, value) in out.iter_mut().zip(a.0) {
        *coefficient = Elem::new(value.cast_unsigned());
    }
    out
}

/// The number of Keccak states permuted together.
pub(super) const LANES: usize = 2;

pub(super) use provasm_keccak::Sha3 as KeccakCpu;

/// Keccak-f[1600] on each state.
pub(super) fn keccak(states: &mut [u64; 25 * LANES], cpu: KeccakCpu) {
    #[cfg(test)]
    super::record_permutation();
    provasm_keccak::aarch64::sha3_keccak2_f1600(states, cpu);
}
