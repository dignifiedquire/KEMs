//! The kernels on the s2n-bignum routines of `provasm-ml-kem`.

use super::{Elem, NttMatrix, NttPolynomial, NttVector, Polynomial, Vector, montgomery};
use crate::{
    B32,
    crypto::{PRF, PrfOutput, XOF},
    param::CbdSamplingSize,
};
use array::{Array, ArraySize, typenum::U256};
use provasm_ml_kem::Aligned32;
use routines::{Buffer, Cpu, KeccakCpu, LANES};
use sponge::{SHAKE128_RATE, SHAKE256_RATE, Shake};

#[cfg_attr(target_arch = "aarch64", path = "provasm/aarch64.rs")]
#[cfg_attr(target_arch = "x86_64", path = "provasm/x86_64.rs")]
mod routines;
#[path = "provasm/sponge.rs"]
mod sponge;

/// Whether the kernels run assembly.
#[cfg(test)]
pub(crate) const IS_ASSEMBLY: bool = true;

type Basemul<const N: usize, const M: usize> =
    fn(&mut Buffer<256>, &Buffer<N>, &Buffer<N>, &Buffer<M>, Cpu);

/// Algorithm 9: `NTT`.
pub(crate) fn ntt(input: &Array<Elem, U256>) -> NttPolynomial {
    let Some(cpu) = Cpu::detect() else {
        return montgomery::ntt(input);
    };

    // Canonical coefficients are within the bound of 8191 the routine sets.
    let mut f = load(input);
    routines::ntt(&mut f, cpu);
    routines::reduce(&mut f, cpu);
    let output = NttPolynomial::new(routines::to_fips_order(&f));
    wipe(&mut f.0);
    output
}

/// Fills `coeffs` from the first XOF blocks and returns the number of coefficients.
///
/// The time depends on `bytes`, as Algorithm 7 allows for the public matrix.
pub(super) fn rej_uniform_initial(coeffs: &mut [Elem; 256], bytes: &[u8; 504]) -> usize {
    let Some(cpu) = Cpu::detect() else {
        return super::rej_uniform(coeffs, 0, bytes);
    };

    let mut accepted = [0; 256];
    let n = routines::rej_uniform(&mut accepted, bytes, cpu);
    for (coeff, value) in coeffs.iter_mut().zip(accepted).take(n) {
        *coeff = Elem::new(value.cast_unsigned());
    }
    n
}

/// Expands the matrix with Algorithm 7 on `LANES` SHAKE128 instances at once.
///
/// Returns `None` without the CPU extension the Keccak routine needs.
pub(super) fn matrix_sample_ntt<K: ArraySize>(rho: &B32, transpose: bool) -> Option<NttMatrix<K>> {
    let cpu = KeccakCpu::detect()?;
    let mut matrix = NttMatrix::<K>::default();

    let mut entries = matrix.0.iter_mut().zip(0u8..).flat_map(|(row, i)| {
        let indexed = row.0.iter_mut().zip(0u8..);
        indexed.map(move |(entry, j)| (entry, if transpose { [i, j] } else { [j, i] }))
    });
    loop {
        let mut batch: [_; LANES] = core::array::from_fn(|_| entries.next());
        match &mut batch {
            [None, ..] => break,
            [Some((entry, [j, i])), None, ..] => {
                **entry = super::sample_ntt(&mut XOF(rho, *j, *i));
            }
            _ => sample_ntt_batch(rho, &mut batch, cpu),
        }
    }

    Some(matrix)
}

/// Algorithm 7 for up to `LANES` matrix entries.
fn sample_ntt_batch(
    rho: &B32,
    batch: &mut [Option<(&mut NttPolynomial, [u8; 2])>; LANES],
    cpu: KeccakCpu,
) {
    let mut messages = [[0u8; 34]; LANES];
    for (message, lane) in messages.iter_mut().zip(batch.iter()) {
        let indices = lane.as_ref().map_or([0; 2], |(_, indices)| *indices);
        for (byte, value) in message.iter_mut().zip(rho.iter().chain(&indices)) {
            *byte = *value;
        }
    }
    let mut xof = Shake::<SHAKE128_RATE>::new(&messages, cpu);

    let mut bytes = [[0u8; 3 * SHAKE128_RATE]; LANES];
    for index in 0..3 {
        for (bytes, block) in bytes.iter_mut().zip(xof.squeeze_block()) {
            let (chunks, _) = bytes.as_chunks_mut::<SHAKE128_RATE>();
            if let Some(chunk) = chunks.get_mut(index) {
                *chunk = block;
            }
        }
    }

    let mut coeffs = [[Elem::new(0); 256]; LANES];
    let mut counts = [256; LANES];
    let lanes = batch.iter().zip(&mut coeffs).zip(&mut counts).zip(&bytes);
    for (((lane, coeffs), n), bytes) in lanes {
        if lane.is_some() {
            *n = rej_uniform_initial(coeffs, bytes);
        }
    }

    while counts.iter().any(|n| *n < 256) {
        let blocks = xof.squeeze_block();
        for ((coeffs, n), block) in coeffs.iter_mut().zip(&mut counts).zip(&blocks) {
            *n = super::rej_uniform(coeffs, *n, block);
        }
    }

    for (lane, coeffs) in batch.iter_mut().zip(coeffs) {
        if let Some((entry, _)) = lane {
            **entry = NttPolynomial::new(coeffs.into());
        }
    }
}

/// Samples a vector with Algorithm 8 from `LANES` SHAKE256 instances at once.
///
/// Returns `None` without the CPU extension the Keccak routine needs.
pub(super) fn sample_poly_vec_cbd<Eta, K>(sigma: &B32, start_n: u8) -> Option<Vector<K>>
where
    Eta: CbdSamplingSize,
    K: ArraySize,
{
    let cpu = KeccakCpu::detect()?;
    let mut vector = Vector::<K>::default();

    let mut entries = vector.0.iter_mut().zip(start_n..);
    loop {
        let mut batch: [_; LANES] = core::array::from_fn(|_| entries.next());
        match &mut batch {
            [None, ..] => break,
            [Some((entry, n)), None, ..] => {
                **entry = super::sample_poly_cbd::<Eta>(&PRF::<Eta>(sigma, *n));
            }
            _ => sample_poly_cbd_batch::<Eta>(sigma, &mut batch, cpu),
        }
    }

    Some(vector)
}

/// Algorithm 8 for up to `LANES` polynomials.
fn sample_poly_cbd_batch<Eta: CbdSamplingSize>(
    sigma: &B32,
    batch: &mut [Option<(&mut Polynomial, u8)>; LANES],
    cpu: KeccakCpu,
) {
    let mut messages = [[0u8; 33]; LANES];
    for (message, lane) in messages.iter_mut().zip(batch.iter()) {
        let n = lane.as_ref().map_or(0, |(_, n)| *n);
        for (byte, value) in message.iter_mut().zip(sigma.iter().chain(&[n])) {
            *byte = *value;
        }
    }
    let mut prf = Shake::<SHAKE256_RATE>::new(&messages, cpu);
    wipe(messages.as_flattened_mut());

    let mut outputs: [PrfOutput<Eta>; LANES] =
        core::array::from_fn(|_| PrfOutput::<Eta>::default());
    for index in 0..(64 * Eta::USIZE).div_ceil(SHAKE256_RATE) {
        let mut blocks = prf.squeeze_block();
        for (output, block) in outputs.iter_mut().zip(&blocks) {
            if let Some(chunk) = output.chunks_mut(SHAKE256_RATE).nth(index) {
                for (byte, value) in chunk.iter_mut().zip(block) {
                    *byte = *value;
                }
            }
        }
        wipe(blocks.as_flattened_mut());
    }

    for (lane, output) in batch.iter_mut().zip(&mut outputs) {
        if let Some((entry, _)) = lane {
            **entry = super::sample_poly_cbd::<Eta>(output);
        }
        wipe(output.as_mut_slice());
    }
}

/// Algorithm 4 for `d = 12`.
pub(super) fn byte_encode_12(coefficients: &Array<Elem, U256>) -> Option<[u8; 384]> {
    let cpu = Cpu::detect()?;
    let mut f = load_ntt(coefficients, cpu);
    let mut bytes = [0; 384];
    routines::to_bytes(&mut bytes, &f, cpu);
    wipe(&mut f.0);
    Some(bytes)
}

/// Algorithm 5 for `d = 12`.
pub(super) fn byte_decode_12(bytes: &[u8; 384]) -> Option<Array<Elem, U256>> {
    let cpu = Cpu::detect()?;
    let mut f = routines::from_bytes(bytes, cpu);
    routines::reduce(&mut f, cpu);
    let coefficients = routines::to_fips_order(&f);
    wipe(&mut f.0);
    Some(coefficients)
}

/// Right operands of Algorithm 11 with their mulcache, computed once and reused across matrix
/// rows.
#[allow(clippy::large_enum_variant, reason = "a short-lived stack value")]
pub(crate) enum Multiplicand<K: ArraySize> {
    Assembly(Operands, Cpu),
    Portable(Array<montgomery::PreparedNtt, K>),
}

pub(crate) fn prepare<K: ArraySize>(v: &NttVector<K>) -> Multiplicand<K> {
    let polynomials = v.0.iter();
    match (Cpu::detect(), K::USIZE) {
        (Some(cpu), 2) => Multiplicand::Assembly(Operands::K2(Pair::new(polynomials, cpu)), cpu),
        (Some(cpu), 3) => Multiplicand::Assembly(Operands::K3(Pair::new(polynomials, cpu)), cpu),
        (Some(cpu), 4) => Multiplicand::Assembly(Operands::K4(Pair::new(polynomials, cpu)), cpu),
        _ => Multiplicand::Portable(montgomery::prepare(v)),
    }
}

/// `A * v`, for `A` given by rows.
pub(crate) fn matrix_multiply<K: ArraySize>(
    rows: &Array<NttVector<K>, K>,
    v: &Multiplicand<K>,
) -> NttVector<K> {
    match v {
        Multiplicand::Assembly(operands, cpu) => NttVector::new(Array::from_fn(|i| {
            let mut product = operands.multiply_accumulate(rows[i].0.iter(), *cpu);
            routines::to_montgomery(&mut product, *cpu);
            routines::reduce(&mut product, *cpu);
            let output = NttPolynomial::new(routines::to_fips_order(&product));
            wipe(&mut product.0);
            output
        })),
        Multiplicand::Portable(v) => montgomery::matrix_multiply(rows, v),
    }
}

/// `NTT^-1(sum_j a[j] * b[j])`.
pub(crate) fn multiply_accumulate_and_ntt_inverse<K: ArraySize>(
    a: &NttVector<K>,
    b: &Multiplicand<K>,
) -> Polynomial {
    match b {
        Multiplicand::Assembly(operands, cpu) => {
            ntt_inverse(operands.multiply_accumulate(a.0.iter(), *cpu), *cpu)
        }
        Multiplicand::Portable(b) => montgomery::multiply_accumulate_and_ntt_inverse(a, b),
    }
}

/// `NTT^-1` of each entry of `A^T * v`, for `A` given by rows.
pub(crate) fn matrix_transpose_multiply_and_ntt_inverse<K: ArraySize>(
    rows: &Array<NttVector<K>, K>,
    v: &Multiplicand<K>,
) -> Vector<K> {
    match v {
        Multiplicand::Assembly(operands, cpu) => Vector::new(Array::from_fn(|i| {
            let column = rows.iter().map(|row| &row.0[i]);
            ntt_inverse(operands.multiply_accumulate(column, *cpu), *cpu)
        })),
        Multiplicand::Portable(v) => montgomery::matrix_transpose_multiply_and_ntt_inverse(rows, v),
    }
}

/// The operands of the base multiplication routine for each rank.
#[allow(clippy::large_enum_variant, reason = "a short-lived stack value")]
pub(crate) enum Operands {
    K2(Pair<512, 256>),
    K3(Pair<768, 384>),
    K4(Pair<1024, 512>),
}

impl Operands {
    /// Returns `sum_j a[j] * b[j] / 2^16` in the order of the routines, in no particular range.
    fn multiply_accumulate<'a>(
        &self,
        a: impl Iterator<Item = &'a NttPolynomial>,
        cpu: Cpu,
    ) -> Buffer<256> {
        match self {
            Self::K2(b) => b.multiply_accumulate(routines::basemul_k2, a, cpu),
            Self::K3(b) => b.multiply_accumulate(routines::basemul_k3, a, cpu),
            Self::K4(b) => b.multiply_accumulate(routines::basemul_k4, a, cpu),
        }
    }
}

/// `N / 256` polynomials in the order of the routines and their mulcache.
pub(crate) struct Pair<const N: usize, const M: usize> {
    b: Buffer<N>,
    cache: Buffer<M>,
}

impl<const N: usize, const M: usize> Pair<N, M> {
    fn new<'a>(polynomials: impl Iterator<Item = &'a NttPolynomial>, cpu: Cpu) -> Self {
        let mut b = Aligned32([0; N]);
        let mut cache = Aligned32([0; M]);

        let (b_chunks, _) = b.0.as_chunks_mut::<256>();
        let (cache_chunks, _) = cache.0.as_chunks_mut::<128>();
        for ((polynomial, b), cache) in polynomials.zip(b_chunks).zip(cache_chunks) {
            let mut f = load_ntt(&polynomial.0, cpu);
            let mut f_cache = Aligned32([0; 128]);
            routines::mulcache(&mut f_cache, &f, cpu);
            *b = f.0;
            *cache = f_cache.0;
            wipe(&mut f.0);
            wipe(&mut f_cache.0);
        }

        Self { b, cache }
    }

    fn multiply_accumulate<'a>(
        &self,
        basemul: Basemul<N, M>,
        a: impl Iterator<Item = &'a NttPolynomial>,
        cpu: Cpu,
    ) -> Buffer<256> {
        // Canonical coefficients are within the bound of 4096 the routine sets on `a`.
        let mut lhs = Aligned32([0; N]);
        let (chunks, _) = lhs.0.as_chunks_mut::<256>();
        for (polynomial, chunk) in a.zip(chunks) {
            let mut f = load_ntt(&polynomial.0, cpu);
            *chunk = f.0;
            wipe(&mut f.0);
        }

        let mut product = Aligned32([0; 256]);
        basemul(&mut product, &lhs, &self.b, &self.cache, cpu);
        wipe(&mut lhs.0);
        product
    }
}

#[cfg(feature = "zeroize")]
impl<const N: usize, const M: usize> Drop for Pair<N, M> {
    fn drop(&mut self) {
        wipe(&mut self.b.0);
        wipe(&mut self.cache.0);
    }
}

/// Algorithm 10 of a base multiplication result. The routine removes the factor `2^-16`.
fn ntt_inverse(mut product: Buffer<256>, cpu: Cpu) -> Polynomial {
    routines::ntt_inverse_to_montgomery(&mut product, cpu);
    routines::reduce(&mut product, cpu);
    let mut output = Polynomial::default();
    for (coefficient, value) in output.0.iter_mut().zip(product.0) {
        *coefficient = Elem::new(value.cast_unsigned());
    }
    wipe(&mut product.0);
    output
}

fn load(input: &Array<Elem, U256>) -> Buffer<256> {
    let mut f = Aligned32([0; 256]);
    for (value, coefficient) in f.0.iter_mut().zip(input) {
        *value = coefficient.0.cast_signed();
    }
    f
}

/// Loads `T_q` coefficients in the order of the routines.
fn load_ntt(input: &Array<Elem, U256>, cpu: Cpu) -> Buffer<256> {
    let mut f = load(input);
    routines::to_routine_order(&mut f, cpu);
    f
}

/// Zeroizes a buffer of possibly secret values.
#[cfg(feature = "zeroize")]
fn wipe<Z: zeroize::DefaultIsZeroes>(buffer: &mut [Z]) {
    zeroize::Zeroize::zeroize(buffer);
}

#[cfg(not(feature = "zeroize"))]
fn wipe<Z>(_buffer: &mut [Z]) {}

#[cfg(test)]
extern crate std;

#[cfg(test)]
std::thread_local! {
    static CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
std::thread_local! {
    static PERMUTATIONS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Counts a call of the Keccak routine.
#[cfg(test)]
fn record_permutation() {
    PERMUTATIONS.with(|calls| calls.set(calls.get() + 1));
}

/// Counts a call of a transform, multiplication, mulcache, conversion or sampling routine.
#[cfg(test)]
fn record_call() {
    CALLS.with(|calls| calls.set(calls.get() + 1));
}

#[cfg(test)]
#[allow(clippy::integer_division_remainder_used, reason = "test inputs")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;
    use crate::{
        B32, MlKem512, MlKem768, MlKem1024,
        algebra::{BaseField, NttInverse},
        decapsulation_key::DecapsulationKey,
        encapsulation_key::EncapsulationKey,
        param::KemParams,
    };
    use array::typenum::{U1, U2, U3, U4, U12, U32};
    use kem::{Decapsulate, Kem};
    use module_lattice::{Encode, Field};
    use proptest::{collection::vec, prelude::*};

    const MAX: u16 = BaseField::Q - 1;

    fn count_calls(operation: impl FnOnce()) -> usize {
        let before = CALLS.with(core::cell::Cell::get);
        operation();
        CALLS.with(core::cell::Cell::get) - before
    }

    fn coefficients() -> impl Strategy<Value = Array<Elem, U256>> {
        let extreme = prop_oneof![
            Just(0),
            Just(1),
            Just(MAX),
            Just(MAX / 2),
            Just(MAX / 2 + 1)
        ];
        let coefficient = prop_oneof![6 => 0..=MAX, 1 => extreme.clone()];
        prop_oneof![
            1 => extreme.prop_map(|value| [value; 256].to_vec()),
            5 => vec(coefficient, 256),
        ]
        .prop_map(|values| Array::from_fn(|i| Elem::new(values[i])))
    }

    fn ntt_vector<K: ArraySize>() -> impl Strategy<Value = NttVector<K>> {
        vec(coefficients(), K::USIZE).prop_map(|polynomials| {
            NttVector::new(Array::from_fn(|i| NttPolynomial::new(polynomials[i])))
        })
    }

    fn matrix<K: ArraySize>() -> impl Strategy<Value = Array<NttVector<K>, K>> {
        vec(ntt_vector::<K>(), K::USIZE).prop_map(|rows| Array::from_fn(|i| rows[i].clone()))
    }

    fn constant_vector<K: ArraySize>(value: u16) -> NttVector<K> {
        NttVector::new(Array::from_fn(|_| {
            NttPolynomial::new(Array::from_fn(|_| Elem::new(value)))
        }))
    }

    fn check_products<K: module_lattice::ArraySize>(
        rows: &Array<NttVector<K>, K>,
        v: &NttVector<K>,
    ) {
        let assembly = prepare(v);
        let portable = montgomery::prepare(v);
        assert!(matches!(assembly, Multiplicand::Assembly(..)) == Cpu::detect().is_some());

        assert_eq!(
            matrix_multiply(rows, &assembly),
            montgomery::matrix_multiply(rows, &portable)
        );
        assert_eq!(
            matrix_transpose_multiply_and_ntt_inverse(rows, &assembly),
            montgomery::matrix_transpose_multiply_and_ntt_inverse(rows, &portable)
        );
        assert_eq!(
            multiply_accumulate_and_ntt_inverse(&rows[0], &assembly),
            montgomery::multiply_accumulate_and_ntt_inverse(&rows[0], &portable)
        );
    }

    #[test]
    fn ntt_of_every_canonical_value() {
        for offset in 0..BaseField::Q {
            let input = Array::from_fn(|i| {
                let i = u16::try_from(i).unwrap();
                Elem::new((offset + 104 * i) % BaseField::Q)
            });
            assert_eq!(ntt(&input), montgomery::ntt(&input));
        }
    }

    #[test]
    fn byte_decode_12_of_every_12_bit_value() {
        if Cpu::detect().is_none() {
            return;
        }
        for offset in 0..4096u16 {
            let values: [u16; 256] =
                core::array::from_fn(|i| (offset + 17 * u16::try_from(i).unwrap()) % 4096);
            let mut encoded = [0u8; 384];
            for (bytes, pair) in encoded.chunks_mut(3).zip(values.chunks(2)) {
                let packed = u32::from(pair[0]) | (u32::from(pair[1]) << 12);
                bytes.copy_from_slice(&packed.to_le_bytes()[..3]);
            }
            let decoded = byte_decode_12(&encoded).unwrap();
            for (coefficient, value) in decoded.iter().zip(values) {
                assert_eq!(coefficient.0, value % BaseField::Q);
            }
        }
    }

    #[test]
    fn products_of_extreme_operands() {
        fn check<K: module_lattice::ArraySize>() {
            for a in [0, 1, MAX / 2, MAX / 2 + 1, MAX] {
                for b in [0, 1, MAX / 2, MAX / 2 + 1, MAX] {
                    let rows = Array::from_fn(|_| constant_vector::<K>(a));
                    check_products(&rows, &constant_vector::<K>(b));
                }
            }
        }

        check::<U2>();
        check::<U3>();
        check::<U4>();
    }

    #[test]
    fn products_without_a_routine_use_the_portable_code() {
        let v = constant_vector::<U1>(MAX);
        assert!(matches!(prepare(&v), Multiplicand::Portable(_)));
        let rows = Array([constant_vector::<U1>(MAX)]);
        assert_eq!(
            matrix_multiply(&rows, &prepare(&v)),
            montgomery::matrix_multiply(&rows, &montgomery::prepare(&v))
        );
    }

    #[test]
    fn fips_order_inverts_routine_order() {
        let Some(cpu) = Cpu::detect() else { return };
        let input = Array::from_fn(|i| Elem::new(u16::try_from(i).unwrap()));
        let reordered = load_ntt(&input, cpu);
        assert_eq!(routines::to_fips_order(&reordered), input);
    }

    #[test]
    fn kernels_call_the_routines() {
        if Cpu::detect().is_none() {
            return;
        }
        let f = Array::from_fn(|_| Elem::new(MAX));
        assert_eq!(
            count_calls(|| {
                let _ = ntt(&f);
            }),
            1
        );
        assert_eq!(
            count_calls(|| {
                let _ = montgomery::ntt(&f);
            }),
            0
        );

        let v = constant_vector::<U3>(MAX);
        let rows = Array::from_fn(|_| constant_vector::<U3>(MAX));
        let mut prepared = None;
        assert_eq!(count_calls(|| prepared = Some(prepare(&v))), 3);
        let prepared = prepared.unwrap();
        assert_eq!(
            count_calls(|| {
                let _ = matrix_multiply(&rows, &prepared);
            }),
            6
        );
        assert_eq!(
            count_calls(|| {
                let _ = multiply_accumulate_and_ntt_inverse(&v, &prepared);
            }),
            2
        );
    }

    #[test]
    fn sampling_calls_the_keccak_routine() {
        if KeccakCpu::detect().is_none() {
            return;
        }
        let permutations = |operation: &dyn Fn()| {
            let before = PERMUTATIONS.with(core::cell::Cell::get);
            operation();
            PERMUTATIONS.with(core::cell::Cell::get) - before
        };
        let seed = B32::from([5; 32]);
        let batches = 4 / LANES;

        let expand = || {
            let _ = matrix_sample_ntt::<U2>(&seed, false);
        };
        assert!(permutations(&expand) >= 3 * batches);
        let sample_eta2 = || {
            let _ = sample_poly_vec_cbd::<U2, U4>(&seed, 0);
        };
        assert_eq!(permutations(&sample_eta2), batches);
        let sample_eta3 = || {
            let _ = sample_poly_vec_cbd::<U3, U4>(&seed, 0);
        };
        assert_eq!(permutations(&sample_eta3), 2 * batches);
    }

    fn portable_matrix<K: ArraySize>(rho: &B32, transpose: bool) -> NttMatrix<K> {
        NttMatrix::new(Array::from_fn(|i| {
            NttVector::new(Array::from_fn(|j| {
                let (i, j) = if transpose { (j, i) } else { (i, j) };
                let (i, j) = (u8::try_from(i).unwrap(), u8::try_from(j).unwrap());
                crate::algebra::sample_ntt(&mut XOF(rho, j, i))
            }))
        }))
    }

    fn portable_noise<Eta: CbdSamplingSize, K: ArraySize>(sigma: &B32, start_n: u8) -> Vector<K> {
        Vector::new(Array::from_fn(|i| {
            let n = start_n + u8::try_from(i).unwrap();
            crate::algebra::sample_poly_cbd::<Eta>(&PRF::<Eta>(sigma, n))
        }))
    }

    fn check_sampling<K: module_lattice::ArraySize>(seed: &B32, start_n: u8) {
        if KeccakCpu::detect().is_none() {
            return;
        }
        for transpose in [false, true] {
            assert_eq!(
                matrix_sample_ntt::<K>(seed, transpose).unwrap(),
                portable_matrix::<K>(seed, transpose)
            );
        }
        assert_eq!(
            sample_poly_vec_cbd::<U2, K>(seed, start_n).unwrap(),
            portable_noise::<U2, K>(seed, start_n)
        );
        assert_eq!(
            sample_poly_vec_cbd::<U3, K>(seed, start_n).unwrap(),
            portable_noise::<U3, K>(seed, start_n)
        );
    }

    #[test]
    fn matrix_expansion_squeezes_past_three_blocks() {
        if KeccakCpu::detect().is_none() {
            return;
        }
        let mut longest = 0;
        for seed in 0..200u8 {
            let rho = B32::from([seed; 32]);
            let before = PERMUTATIONS.with(core::cell::Cell::get);
            let matrix = matrix_sample_ntt::<U2>(&rho, false).unwrap();
            let squeezed = PERMUTATIONS.with(core::cell::Cell::get) - before;
            assert_eq!(matrix, portable_matrix::<U2>(&rho, false));
            longest = longest.max(squeezed);
        }
        assert!(longest > 3 * 4 / LANES);
    }

    #[test]
    fn key_encapsulation_calls_the_routines() {
        fn check<P>(k: usize)
        where
            P: Kem<EncapsulationKey = EncapsulationKey<P>, SharedKeySize = U32> + KemParams,
        {
            let mut dk = None;
            let generate = || {
                dk = Some(DecapsulationKey::<P>::generate_deterministic(
                    B32::from([1; 32]),
                    B32::from([2; 32]),
                ));
            };
            assert_eq!(count_calls(generate), 6 * k + k * k);
            let dk = dk.unwrap();

            let mut ct = None;
            let encapsulate = || {
                let ek = dk.encapsulation_key();
                ct = Some(ek.encapsulate_deterministic(&B32::from([3; 32])).0);
            };
            let expansion = if cfg!(feature = "alloc") { 0 } else { k * k };
            assert_eq!(count_calls(encapsulate), 4 * k + 2 + expansion);
            let ct = ct.unwrap();

            assert_eq!(
                count_calls(|| {
                    let _ = dk.decapsulate(&ct);
                }),
                6 * k + 4 + expansion
            );
        }

        if Cpu::detect().is_none() {
            return;
        }
        check::<MlKem512>(2);
        check::<MlKem768>(3);
        check::<MlKem1024>(4);
    }

    fn xof_blocks() -> impl Strategy<Value = [u8; 504]> {
        let byte = prop_oneof![4 => any::<u8>(), 1 => Just(0xff), 1 => Just(0x00)];
        prop_oneof![
            1 => Just([0x00; 504]),
            1 => Just([0xff; 504]),
            6 => vec(byte, 504).prop_map(|bytes| core::array::from_fn(|i| bytes[i])),
        ]
    }

    proptest! {
        #[test]
        fn rej_uniform_initial_matches_the_portable_code(bytes in xof_blocks()) {
            let untouched = Elem::new(u16::MAX);
            let mut assembly = [untouched; 256];
            let mut portable = [untouched; 256];
            let n = rej_uniform_initial(&mut assembly, &bytes);
            prop_assert_eq!(n, crate::algebra::rej_uniform(&mut portable, 0, &bytes));
            prop_assert_eq!(assembly, portable);
        }

        #[test]
        fn sampling_matches_the_portable_code(seed in any::<[u8; 32]>(), start_n in 0u8..=8) {
            let seed = B32::from(seed);
            check_sampling::<U2>(&seed, start_n);
            check_sampling::<U3>(&seed, start_n);
            check_sampling::<U4>(&seed, start_n);
        }

        #[test]
        fn byte_encode_12_matches_the_portable_code(input in coefficients()) {
            if Cpu::detect().is_none() {
                return Ok(());
            }
            let portable = <NttPolynomial as Encode<U12>>::encode(&NttPolynomial::new(input));
            let encoded = byte_encode_12(&input).unwrap();
            prop_assert_eq!(&encoded[..], &portable[..]);
            prop_assert_eq!(byte_decode_12(&encoded).unwrap(), input);
        }

        #[test]
        fn byte_decode_12_matches_the_portable_code(bytes in any::<[u8; 32]>(), filler in any::<u8>()) {
            if Cpu::detect().is_none() {
                return Ok(());
            }
            let mut encoded = [filler; 384];
            for (chunk, byte) in encoded.chunks_mut(12).zip(bytes) {
                chunk[usize::from(byte % 12)] = byte;
            }
            let portable = <NttPolynomial as Encode<U12>>::decode(&encoded.into());
            prop_assert_eq!(byte_decode_12(&encoded).unwrap(), portable.0);
        }

        #[test]
        fn ntt_matches_the_portable_code(input in coefficients()) {
            let output = ntt(&input);
            prop_assert_eq!(&output, &montgomery::ntt(&input));
            prop_assert_eq!(output.ntt_inverse(), Polynomial::new(input));
        }

        #[test]
        fn products_match_the_portable_code_for_rank_2(rows in matrix::<U2>(), v in ntt_vector::<U2>()) {
            check_products(&rows, &v);
        }

        #[test]
        fn products_match_the_portable_code_for_rank_3(rows in matrix::<U3>(), v in ntt_vector::<U3>()) {
            check_products(&rows, &v);
        }

        #[test]
        fn products_match_the_portable_code_for_rank_4(rows in matrix::<U4>(), v in ntt_vector::<U4>()) {
            check_products(&rows, &v);
        }
    }
}
