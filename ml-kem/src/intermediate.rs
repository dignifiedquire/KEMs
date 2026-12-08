#[cfg(feature = "zeroize")]
use crate::algebra::{Elem, NttPolynomial, NttVector, Polynomial, Vector};
#[cfg(feature = "zeroize")]
use array::{Array, ArraySize};
use core::ops::{Deref, DerefMut};

/// A value whose every byte can be set to zero.
#[cfg(feature = "zeroize")]
pub(crate) trait Wipe {
    /// Sets the value to zero. The compiler may remove these stores unless a barrier follows.
    fn wipe(&mut self);
}

/// Stands in for `Wipe` without the `zeroize` feature.
#[cfg(not(feature = "zeroize"))]
pub(crate) trait Wipe {}

#[cfg(not(feature = "zeroize"))]
impl<T: ?Sized> Wipe for T {}

#[cfg(feature = "zeroize")]
macro_rules! impl_wipe_for_integers {
    ($($integer:ty),*) => {$(
        impl Wipe for $integer {
            fn wipe(&mut self) {
                *self = 0;
            }
        }
    )*};
}

#[cfg(feature = "zeroize")]
impl_wipe_for_integers!(u8, i16, i32, u64);

#[cfg(feature = "zeroize")]
impl<T: Wipe, const N: usize> Wipe for [T; N] {
    fn wipe(&mut self) {
        for value in self {
            value.wipe();
        }
    }
}

#[cfg(feature = "zeroize")]
impl<T: Wipe, U: ArraySize> Wipe for Array<T, U> {
    fn wipe(&mut self) {
        for value in self.iter_mut() {
            value.wipe();
        }
    }
}

#[cfg(feature = "zeroize")]
impl Wipe for Elem {
    fn wipe(&mut self) {
        self.0 = 0;
    }
}

#[cfg(feature = "zeroize")]
impl Wipe for Polynomial {
    fn wipe(&mut self) {
        self.0.wipe();
    }
}

#[cfg(feature = "zeroize")]
impl Wipe for NttPolynomial {
    fn wipe(&mut self) {
        self.0.wipe();
    }
}

#[cfg(feature = "zeroize")]
impl<K: ArraySize> Wipe for Vector<K> {
    fn wipe(&mut self) {
        self.0.wipe();
    }
}

#[cfg(feature = "zeroize")]
impl<K: ArraySize> Wipe for NttVector<K> {
    fn wipe(&mut self) {
        self.0.wipe();
    }
}

/// A temporary of key generation, encapsulation or decapsulation.
///
/// With the `zeroize` feature a drop zeroizes the value where it then is. A copy the compiler
/// left elsewhere, in a register or behind a move, stays.
#[derive(Clone)]
pub(crate) struct Intermediate<T: Wipe> {
    value: T,
}

impl<T: Wipe> Intermediate<T> {
    pub(crate) fn new(value: T) -> Self {
        Self { value }
    }
}

impl<T: Wipe> Deref for Intermediate<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T: Wipe> DerefMut for Intermediate<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

#[cfg(feature = "zeroize")]
impl<T: Wipe> Drop for Intermediate<T> {
    fn drop(&mut self) {
        self.value.wipe();
        // The value is not read again, so without the barrier the compiler removes the stores.
        zeroize::optimization_barrier(&self.value);
    }
}

#[cfg(feature = "zeroize")]
impl<T: Wipe> zeroize::ZeroizeOnDrop for Intermediate<T> {}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "zeroize"))]
    use super::Intermediate;

    #[cfg(feature = "zeroize")]
    mod with_zeroize {
        use super::super::*;

        struct Slot<'a>(&'a mut [u8; 32]);

        impl Wipe for Slot<'_> {
            fn wipe(&mut self) {
                self.0.wipe();
            }
        }

        fn return_early(bytes: &mut [u8; 32]) -> Result<(), ()> {
            let _held = Intermediate::new(Slot(bytes));
            Err(())?;
            Ok(())
        }

        #[test]
        fn drop_zeroizes_the_value() {
            let mut bytes = [0xa5; 32];
            drop(Intermediate::new(Slot(&mut bytes)));
            assert_eq!(bytes, [0; 32]);
        }

        #[test]
        fn early_return_zeroizes_the_value() {
            let mut bytes = [0xa5; 32];
            assert!(return_early(&mut bytes).is_err());
            assert_eq!(bytes, [0; 32]);
        }

        #[test]
        fn clone_is_zeroized_separately() {
            let bytes = [0xa5; 32];
            let original = Intermediate::new(bytes);
            drop(original.clone());
            assert_eq!(*original, bytes);
        }

        #[test]
        fn intermediate_assert_zeroized_on_drop() {
            fn assert_zeroized_on_drop<T: zeroize::ZeroizeOnDrop>() {}
            assert_zeroized_on_drop::<Intermediate<[u8; 32]>>();
            const { assert!(core::mem::needs_drop::<Intermediate<[u8; 32]>>()) };
        }
    }

    #[cfg(not(feature = "zeroize"))]
    #[test]
    fn intermediate_is_the_bare_value_without_zeroize() {
        const { assert!(!core::mem::needs_drop::<Intermediate<[u8; 32]>>()) };
        const { assert!(size_of::<Intermediate<[u8; 32]>>() == 32) };
        assert_eq!(*Intermediate::new([7u8; 32]), [7; 32]);
    }
}
