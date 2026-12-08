//! The `provasm-ml-kem` routines for `x86_64`.

use crate::algebra::Elem;
use array::{Array, typenum::U256};
use provasm_ml_kem::{Aligned32, x86_64 as mlkem};

pub(super) use provasm_ml_kem::Avx2 as Cpu;

pub(super) type Buffer<const N: usize> = Aligned32<[i16; N]>;

/// Algorithm 9 for any input, in the order of the routines. Returns at most 23594.
#[allow(unsafe_code)]
pub(super) fn ntt(a: &mut Buffer<256>, cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    // The theorem of `mlkem_ntt_x86` covers coefficients of at most 8191 in absolute value, and
    // no theorem bounds its memory accesses outside that range.
    mlkem::mlkem_reduce(a, cpu);
    // SAFETY: `a` is a `[i16; 256]` aligned to 32 bytes, with coefficients in `[0, 3329)` by
    // the theorem of `mlkem_reduce`. The table is the one the theorem names and is aligned to
    // 32 bytes. `cpu` shows that the CPU has AVX2, BMI2, POPCNT, SSE4.1 and SSSE3.
    unsafe { mlkem::raw::mlkem_ntt_x86(a.0.as_mut_ptr(), mlkem::tables::QDATA_FULL.0.as_ptr()) }
    // The safe routines clear the upper YMM halves themselves, and this call does not.
    cpu.zero_upper();
}

/// Algorithm 10 times `2^16`, for any input in the order of the routines. Returns at most
/// 26631 in absolute value.
pub(super) fn ntt_inverse_to_montgomery(a: &mut Buffer<256>, cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_intt_x86(a, cpu);
}

/// Reduces any input to `[0, q)`.
pub(super) fn reduce(a: &mut Buffer<256>, cpu: Cpu) {
    mlkem::mlkem_reduce(a, cpu);
}

/// Multiplies any input by `2^16`. Returns less than `q` in absolute value.
pub(super) fn to_montgomery(a: &mut Buffer<256>, cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_tomont(a, cpu);
}

pub(super) fn mulcache(x: &mut Buffer<128>, a: &Buffer<256>, cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_mulcache_compute_x86(x, a, cpu);
}

/// `sum_j a[j] * b[j] / 2^16` for `a` of at most 4096 in absolute value.
pub(super) fn basemul_k2(
    r: &mut Buffer<256>,
    a: &Buffer<512>,
    b: &Buffer<512>,
    cache: &Buffer<256>,
    cpu: Cpu,
) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_basemul_k2(r, a, b, cache, cpu);
}

pub(super) fn basemul_k3(
    r: &mut Buffer<256>,
    a: &Buffer<768>,
    b: &Buffer<768>,
    cache: &Buffer<384>,
    cpu: Cpu,
) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_basemul_k3(r, a, b, cache, cpu);
}

pub(super) fn basemul_k4(
    r: &mut Buffer<256>,
    a: &Buffer<1024>,
    b: &Buffer<1024>,
    cache: &Buffer<512>,
    cpu: Cpu,
) {
    #[cfg(test)]
    super::record_call();
    mlkem::mlkem_basemul_k4(r, a, b, cache, cpu);
}

/// Algorithm 7, steps 3 to 15, from no coefficients. Returns their number, at most 256.
pub(super) fn rej_uniform(r: &mut [i16; 256], bytes: &[u8; 504], cpu: Cpu) -> usize {
    #[cfg(test)]
    super::record_call();
    let n = mlkem::mlkem_rej_uniform_variable_time(r, bytes, cpu);
    usize::try_from(n).map_or(256, |n| n.min(256))
}

/// Algorithm 4 for `d = 12`, for any input in the order of the routines.
pub(super) fn to_bytes(r: &mut [u8; 384], a: &Buffer<256>, cpu: Cpu) {
    #[cfg(test)]
    super::record_call();
    // The theorem of `mlkem_tobytes` covers coefficients below `q` only.
    let mut reduced = *a;
    mlkem::mlkem_reduce(&mut reduced, cpu);
    mlkem::mlkem_tobytes(r, &reduced, cpu);
    super::wipe(&mut reduced.0);
}

/// Unpacks 12-bit values in the order of the routines, without reduction.
pub(super) fn from_bytes(bytes: &[u8; 384], cpu: Cpu) -> Buffer<256> {
    #[cfg(test)]
    super::record_call();
    let mut f = Aligned32([0; 256]);
    mlkem::mlkem_frombytes(&mut f, bytes, cpu);
    f
}

/// Reorders `T_q` coefficients from the order of FIPS 203 to the order of the routines.
pub(super) fn to_routine_order(a: &mut Buffer<256>, cpu: Cpu) {
    mlkem::mlkem_unpack(a, cpu);
}

/// Returns `T_q` coefficients in `[0, q)` in the order of FIPS 203.
///
/// Each half of the routine order is an 8 by 16 matrix whose transpose is the FIPS 203 order.
pub(super) fn to_fips_order(a: &Buffer<256>) -> Array<Elem, U256> {
    let mut out = Array::<Elem, U256>::default();
    for (fips, routine) in out.chunks_exact_mut(128).zip(a.0.chunks_exact(128)) {
        for (column, group) in fips.chunks_exact_mut(8).enumerate() {
            let coefficients = routine.iter().skip(column).step_by(16);
            for (slot, coefficient) in group.iter_mut().zip(coefficients) {
                *slot = Elem::new(coefficient.cast_unsigned());
            }
        }
    }
    out
}

/// The number of Keccak states permuted together.
pub(super) const LANES: usize = 4;

pub(super) use provasm_keccak::Avx2 as KeccakCpu;

/// Keccak-f[1600] on each state.
pub(super) fn keccak(states: &mut [u64; 25 * LANES], cpu: KeccakCpu) {
    #[cfg(test)]
    super::record_permutation();
    provasm_keccak::x86_64::sha3_keccak4_f1600_alt(states, cpu);
}
