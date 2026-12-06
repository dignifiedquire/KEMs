use crate::B32;
use crate::algebra::{
    Ntt, NttMatrix, NttVector, Polynomial, PreparedNtt, Vector, byte_encode_into, matrix_multiply,
    matrix_sample_ntt, matrix_transpose_multiply_and_ntt_inverse,
    multiply_accumulate_and_ntt_inverse, ntt_vector_add, poly_add, poly_sub, prepare,
    sample_poly_cbd, sample_poly_vec_cbd, vector_add,
};
use crate::compress::Compress;
use crate::crypto::{G, PRF, PrfOutput};
use crate::intermediate::Intermediate;
use crate::param::{EncodedDecryptionKey, EncodedEncryptionKey, PkeParams};
use array::{
    Array,
    typenum::{U1, U32, Unsigned},
};
use core::fmt;
use kem::{Ciphertext, InvalidKey};
use module_lattice::{
    Encode, EncodedPolynomialSize,
    ctutils::{Choice, CtEq},
};

#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

/// A `DecryptionKey` provides the ability to generate a new key pair, and decrypt an
/// encrypted value.
#[derive(Clone, Default)]
pub(crate) struct DecryptionKey<P>
where
    P: PkeParams,
{
    s_hat: NttVector<P::K>,
}

// Don't print the secret vector `s_hat`
impl<P> fmt::Debug for DecryptionKey<P>
where
    P: PkeParams,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecryptionKey").finish_non_exhaustive()
    }
}

impl<P> CtEq for DecryptionKey<P>
where
    P: PkeParams,
{
    fn ct_eq(&self, other: &Self) -> Choice {
        self.s_hat.ct_eq(&other.s_hat)
    }
}

impl<P> Eq for DecryptionKey<P> where P: PkeParams {}
impl<P> PartialEq for DecryptionKey<P>
where
    P: PkeParams,
{
    fn eq(&self, other: &Self) -> bool {
        // Compare decryption keys in constant-time
        self.ct_eq(other).into()
    }
}

#[cfg(feature = "zeroize")]
impl<P> Zeroize for DecryptionKey<P>
where
    P: PkeParams,
{
    fn zeroize(&mut self) {
        self.s_hat.zeroize();
    }
}

impl<P> DecryptionKey<P>
where
    P: PkeParams,
{
    /// Generate a new random decryption key according to the `K-PKE.KeyGen` procedure.
    #[cfg(test)]
    pub(crate) fn generate(d: &B32) -> (Self, EncryptionKey<P>) {
        let mut dk = Self::default();
        let ek = Self::generate_into(d, &mut dk);
        (dk, ek)
    }

    /// Generate a new random decryption key into `dk`, according to the `K-PKE.KeyGen`
    /// procedure.
    // Algorithm 12. K-PKE.KeyGen()
    pub(crate) fn generate_into(d: &B32, dk: &mut Self) -> EncryptionKey<P> {
        // Generate random seeds
        let k = P::K::U8;
        let mut seeds = Intermediate::new(Array::default());
        G(&[&d[..], &[k]], &mut seeds);
        let (rho, sigma) = seeds.split_ref::<U32>();

        // Sample pseudo-random matrix and vectors
        let A_hat: NttMatrix<P::K> = matrix_sample_ntt(rho, false);
        let mut s = Intermediate::new(Vector::<P::K>::default());
        sample_poly_vec_cbd::<P::Eta1, P::K>(sigma, 0, &mut s);
        let mut e = Intermediate::new(Vector::<P::K>::default());
        sample_poly_vec_cbd::<P::Eta1, P::K>(sigma, P::K::U8, &mut e);

        // NTT the vectors
        s.ntt_into(&mut dk.s_hat);
        let mut e_hat = Intermediate::new(NttVector::<P::K>::default());
        e.ntt_into(&mut e_hat);

        // Compute the public value
        let mut multiplicand = Array::<PreparedNtt, P::K>::default();
        prepare(&dk.s_hat, &mut multiplicand);
        let mut product = Intermediate::new(NttVector::<P::K>::default());
        matrix_multiply(&A_hat.0, &multiplicand, &mut product);
        let t_hat = ntt_vector_add(&product, &e_hat);

        EncryptionKey {
            t_hat,
            rho: rho.clone(),
            #[cfg(feature = "alloc")]
            A_hat,
        }
    }

    /// Decrypt ciphertext to obtain the encrypted value, according to the K-PKE.Decrypt procedure.
    // Algorithm 14. kK-PKE.Decrypt(dk_PKE, c)
    pub(crate) fn decrypt(&self, ciphertext: &Ciphertext<P>, message: &mut Intermediate<B32>) {
        let (c1, c2) = P::split_ct(ciphertext);

        let mut u: Vector<P::K> = Encode::<P::Du>::decode(c1);
        u.decompress::<P::Du>();

        let mut v: Polynomial = Encode::<P::Dv>::decode(c2);
        v.decompress::<P::Dv>();

        let mut u_hat = NttVector::<P::K>::default();
        u.ntt_into(&mut u_hat);
        let mut multiplicand = Array::<PreparedNtt, P::K>::default();
        prepare(&u_hat, &mut multiplicand);
        let mut sTu = Intermediate::new(Polynomial::default());
        multiply_accumulate_and_ntt_inverse(&self.s_hat, &multiplicand, &mut sTu);
        let mut w = Intermediate::new(poly_sub(&v, &sTu));
        byte_encode_into::<U1>(w.compress::<U1>(), message.as_mut_slice());
    }

    /// Represent this decryption key as a byte array `(s_hat)`
    pub(crate) fn to_bytes(&self) -> EncodedDecryptionKey<P> {
        P::encode_u12(&self.s_hat)
    }

    /// Parse an decryption key from a byte array `(s_hat)`
    pub(crate) fn from_bytes(enc: &EncodedDecryptionKey<P>) -> Self {
        let s_hat = P::decode_u12(enc);
        Self { s_hat }
    }
}

/// An `EncryptionKey` provides the ability to encrypt a value so that it can only be
/// decrypted by the holder of the corresponding decapsulation key.
///
/// No `Default`: the cached matrix must match `rho`.
#[derive(Clone)]
pub(crate) struct EncryptionKey<P>
where
    P: PkeParams,
{
    t_hat: NttVector<P::K>,
    rho: B32,

    /// Public `A_hat` expanded from `rho`, cached because expanding it dominates `encrypt`.
    #[cfg(feature = "alloc")]
    A_hat: NttMatrix<P::K>,
}

// Leaves out `A_hat`, which follows from `rho`
impl<P> fmt::Debug for EncryptionKey<P>
where
    P: PkeParams,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncryptionKey")
            .field("t_hat", &self.t_hat)
            .field("rho", &self.rho)
            .finish()
    }
}

// Leaves out `A_hat`, which follows from `rho`
impl<P> PartialEq for EncryptionKey<P>
where
    P: PkeParams,
{
    fn eq(&self, other: &Self) -> bool {
        self.t_hat == other.t_hat && self.rho == other.rho
    }
}

impl<P> Eq for EncryptionKey<P> where P: PkeParams {}

impl<P> EncryptionKey<P>
where
    P: PkeParams,
{
    /// Encrypt the specified message for the holder of the corresponding decryption key, using the
    /// provided randomness, according the `K-PKE.Encrypt` procedure.
    pub(crate) fn encrypt(&self, message: &B32, randomness: &B32, ciphertext: &mut Ciphertext<P>) {
        // Algorithm 14 order: the matrix (steps 4-8) before the secrets (steps 9-17).
        #[cfg(feature = "alloc")]
        let A_hat = &self.A_hat;
        #[cfg(not(feature = "alloc"))]
        let A_hat = &matrix_sample_ntt::<P::K>(&self.rho, false);

        let mut r = Intermediate::new(Vector::<P::K>::default());
        sample_poly_vec_cbd::<P::Eta1, P::K>(randomness, 0, &mut r);
        let mut e1 = Intermediate::new(Vector::<P::K>::default());
        sample_poly_vec_cbd::<P::Eta2, P::K>(randomness, P::K::U8, &mut e1);

        let mut prf_output = Intermediate::new(PrfOutput::<P::Eta2>::default());
        PRF::<P::Eta2>(randomness, 2 * P::K::U8, &mut prf_output);
        let mut e2 = Intermediate::new(Polynomial::default());
        sample_poly_cbd::<P::Eta2>(&prf_output, &mut e2);

        let mut r_hat = Intermediate::new(NttVector::<P::K>::default());
        r.ntt_into(&mut r_hat);
        let mut multiplicand = Array::<PreparedNtt, P::K>::default();
        prepare(&r_hat, &mut multiplicand);
        let mut ATr = Intermediate::new(Vector::<P::K>::default());
        matrix_transpose_multiply_and_ntt_inverse(&A_hat.0, &multiplicand, &mut ATr);
        let mut u = Intermediate::new(vector_add(&ATr, &e1));

        let mut mu = Intermediate::<Polynomial>::new(Encode::<U1>::decode(message));
        mu.decompress::<U1>();

        let mut tTr = Intermediate::new(Polynomial::default());
        multiply_accumulate_and_ntt_inverse(&self.t_hat, &multiplicand, &mut tTr);
        let sum = Intermediate::new(poly_add(&tTr, &e2));
        let mut v = Intermediate::new(poly_add(&sum, &mu));

        let (c1, c2) = P::split_ct_mut(ciphertext);
        u.compress::<P::Du>();
        let polynomials = c1.chunks_exact_mut(EncodedPolynomialSize::<P::Du>::USIZE);
        for (polynomial, encoded) in u.0.iter().zip(polynomials) {
            byte_encode_into::<P::Du>(polynomial, encoded);
        }
        byte_encode_into::<P::Dv>(v.compress::<P::Dv>(), c2);
    }

    /// Represent this encryption key as a byte array `(t_hat || rho)`
    pub(crate) fn to_bytes(&self) -> EncodedEncryptionKey<P> {
        let t_hat = P::encode_u12(&self.t_hat);
        P::concat_ek(t_hat, self.rho.clone())
    }

    /// Parse an encryption key from a byte array `(t_hat || rho)`.
    ///
    /// # Errors
    /// Returns [`InvalidKey`] in the event that the key fails the encapsulation key checks
    /// specified in FIPS 203 §7.2.
    pub(crate) fn from_bytes(enc: &EncodedEncryptionKey<P>) -> Result<Self, InvalidKey> {
        let (t_hat_enc, rho) = P::split_ek(enc);
        let t_hat = P::decode_u12(t_hat_enc);

        // Check the candidate encapsulation key is valid using the method specified in FIPS 203
        // §7.2 ML-KEM Encapsulation:
        //
        // > Encapsulation key check. To check a candidate encapsulation key `ek`, perform the
        // > following:
        // >
        // > 1. (Type check) If `ek` is not an array of bytes of length 384𝑘+32 for the value of 𝑘
        // >    specified by the relevant parameter set, then input checking failed.
        // > 2. (Modulus check) Perform the computation:
        // >
        // >    test ← ByteEncode₁₂(ByteDecode₁₂(ek[0:384𝑘]))
        // >
        // >    (see Section 4.2.1). If `test ≠ ek[0∶384𝑘]`, then input checking failed. This
        // >    check ensures that the integers encoded in the public key are in the valid range
        // >    `[0,q-1]`.
        // >
        // > If both checks pass, then `ML-KEM.Encaps` can be run with input `ek`. It is important
        // > to note that this checking process does not guarantee that ek is a properly produced
        // > output of `ML-KEM.KeyGen`.
        // >
        // > `ML-KEM.Encaps` shall not be run with an encapsulation key that has not been checked as
        // > above.
        //
        // #1 is performed by the `EncodedEncryptionKey` type, and the following check vicariously
        // performs #2 by encoding the integer-mod-q array using our implementation of ByteEncode₁₂
        // and comparing the resulting serialization to see if it round-trips. It runs before
        // expanding `A_hat`, so invalid keys are rejected cheaply.
        if P::encode_u12(&t_hat) != *t_hat_enc {
            return Err(InvalidKey);
        }

        Ok(Self {
            t_hat,
            rho: rho.clone(),
            #[cfg(feature = "alloc")]
            A_hat: matrix_sample_ntt(rho, false),
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{MlKem512, MlKem768, MlKem1024};
    use ::kem::Generate;
    use getrandom::{SysRng, rand_core::UnwrapErr};

    fn round_trip_test<P>()
    where
        P: PkeParams,
    {
        let mut rng = UnwrapErr(SysRng);
        let d = B32::generate_from_rng(&mut rng);
        let original = B32::default();
        let randomness = B32::default();

        let (dk, ek) = DecryptionKey::<P>::generate(&d);
        let mut encrypted = Ciphertext::<P>::default();
        ek.encrypt(&original, &randomness, &mut encrypted);
        let mut decrypted = Intermediate::new(B32::default());
        dk.decrypt(&encrypted, &mut decrypted);
        assert_eq!(original, *decrypted);
    }

    #[test]
    fn round_trip() {
        round_trip_test::<MlKem512>();
        round_trip_test::<MlKem768>();
        round_trip_test::<MlKem1024>();
    }

    fn codec_test<P>()
    where
        P: PkeParams,
    {
        let mut rng = UnwrapErr(SysRng);
        let d = B32::generate_from_rng(&mut rng);
        let (dk_original, ek_original) = DecryptionKey::<P>::generate(&d);

        let dk_encoded = dk_original.to_bytes();
        let dk_decoded = DecryptionKey::from_bytes(&dk_encoded);
        assert_eq!(dk_original, dk_decoded);

        let ek_encoded = ek_original.to_bytes();
        let ek_decoded = EncryptionKey::from_bytes(&ek_encoded).unwrap();
        assert_eq!(ek_original, ek_decoded);
    }

    #[test]
    fn codec() {
        codec_test::<MlKem512>();
        codec_test::<MlKem768>();
        codec_test::<MlKem1024>();
    }

    #[test]
    fn reject_invalid_encryption_keys() {
        // Create an invalid key: all bytes set to 0xFF
        // When decoded as 12-bit coefficients, this produces values of 0xFFF = 4095 > 3329
        let invalid_key = [0xFF; 1184];
        assert!(EncryptionKey::<MlKem768>::from_bytes(&invalid_key.into()).is_err());
    }

    fn key_inequality_test<P>()
    where
        P: PkeParams,
    {
        let mut rng = UnwrapErr(SysRng);
        let d1 = B32::generate_from_rng(&mut rng);
        let d2 = B32::generate_from_rng(&mut rng);

        let (dk1, _) = DecryptionKey::<P>::generate(&d1);
        let (dk2, _) = DecryptionKey::<P>::generate(&d2);

        // Verify inequality (catches PartialEq mutation that returns true unconditionally)
        assert_ne!(dk1, dk2);
    }

    #[test]
    fn key_inequality() {
        key_inequality_test::<MlKem512>();
        key_inequality_test::<MlKem768>();
        key_inequality_test::<MlKem1024>();
    }

    /// `PartialEq` compares `t_hat` and `rho`.
    #[test]
    fn encryption_key_equality() {
        let (_, ek) = DecryptionKey::<MlKem768>::generate(&B32::from([1; 32]));
        assert_eq!(ek, ek.clone());

        let mut other_rho = ek.clone();
        other_rho.rho[0] ^= 1;
        assert_ne!(ek, other_rho);

        let mut other_t_hat = ek.clone();
        other_t_hat.t_hat.0[0].0[0].0 ^= 1;
        assert_ne!(ek, other_t_hat);
    }

    /// `Debug` matches the former derived output and omits the cache.
    #[test]
    fn encryption_key_debug() {
        extern crate alloc;
        use alloc::format;

        let (_, ek) = DecryptionKey::<MlKem768>::generate(&B32::from([1; 32]));
        let expected = format!(
            "EncryptionKey {{ t_hat: {:?}, rho: {:?} }}",
            ek.t_hat, ek.rho
        );
        assert_eq!(format!("{ek:?}"), expected);
    }
}
