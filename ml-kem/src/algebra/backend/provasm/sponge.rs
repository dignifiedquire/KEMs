//! SHAKE on several Keccak states at once.

use super::{
    routines::{self, KeccakCpu, LANES},
    wipe,
};

/// SHAKE128 rate in bytes.
pub(super) const SHAKE128_RATE: usize = 168;

/// SHAKE256 rate in bytes.
pub(super) const SHAKE256_RATE: usize = 136;

/// `LANES` SHAKE instances of `RATE` bytes after their input.
pub(super) struct Shake<const RATE: usize> {
    states: [u64; 25 * LANES],
    cpu: KeccakCpu,
}

impl<const RATE: usize> Shake<RATE> {
    /// Absorbs a single message of less than `RATE` bytes into each state.
    pub(super) fn new<const N: usize>(messages: &[[u8; N]; LANES], cpu: KeccakCpu) -> Self {
        const { assert!(N < RATE && RATE <= 200 && RATE.is_multiple_of(8)) };

        let mut states = [0; 25 * LANES];
        let (lanes, _) = states.as_chunks_mut::<25>();
        for (state, message) in lanes.iter_mut().zip(messages) {
            let mut block = [0u8; 200];
            let padded = message.iter().copied().chain([0x1f]);
            for (byte, value) in block.iter_mut().zip(padded) {
                *byte = value;
            }
            if let Some(last) = block.get_mut(RATE - 1) {
                *last ^= 0x80;
            }

            let (words, _) = block.as_chunks::<8>();
            for (lane, word) in state.iter_mut().zip(words) {
                *lane = u64::from_le_bytes(*word);
            }
            wipe(&mut block);
        }

        Self { states, cpu }
    }

    /// Returns the next `RATE` bytes of each instance.
    pub(super) fn squeeze_block(&mut self) -> [[u8; RATE]; LANES] {
        routines::keccak(&mut self.states, self.cpu);

        let mut blocks = [[0; RATE]; LANES];
        let (lanes, _) = self.states.as_chunks::<25>();
        for (block, state) in blocks.iter_mut().zip(lanes) {
            let (words, _) = block.as_chunks_mut::<8>();
            for (word, lane) in words.iter_mut().zip(state) {
                *word = lane.to_le_bytes();
            }
        }
        blocks
    }
}

#[cfg(feature = "zeroize")]
impl<const RATE: usize> Drop for Shake<RATE> {
    fn drop(&mut self) {
        wipe(&mut self.states);
    }
}
