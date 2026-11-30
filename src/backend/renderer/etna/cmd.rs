//! Command buffer: 2D-pipe words, BO relocations and op boundaries. Pure Rust, no FFI.
//!
//! Task 1 holds only the raw helpers; the register file and op emitters come later.

use std::sync::Arc;

use super::device::Bo;

/// `GL_FLUSH_CACHE` (state.xml.h `VIVS_GL_FLUSH_CACHE`).
pub const GL_FLUSH_CACHE: u32 = 0x380C;
/// `GL_FLUSH_CACHE.PE2D` (state.xml.h `VIVS_GL_FLUSH_CACHE_PE2D`).
pub const GL_FLUSH_CACHE_PE2D: u32 = 0x8;

/// `VIV_FE_LOAD_STATE_HEADER_OP_LOAD_STATE`.
const LOAD_STATE_OP: u32 = 0x0800_0000;
/// Largest `VIV_FE_LOAD_STATE_HEADER_COUNT` (10-bit field).
const LOAD_STATE_MAX: usize = 0x3ff;

/// Index into [`CmdBuf::bos`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoId(pub(crate) usize);

/// A word of the stream that the kernel patches with a BO's GPU address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reloc {
    /// Index of the placeholder word in [`CmdBuf::words`].
    pub(crate) word: usize,
    pub(crate) bo: BoId,
    pub(crate) offset: u32,
    pub(crate) write: bool,
}

/// A 2D-pipe command buffer, copied into an `etna_cmd_stream` by `Device::submit`.
#[derive(Debug, Default)]
pub struct CmdBuf {
    pub(crate) words: Vec<u32>,
    /// Sorted by `word`.
    pub(crate) relocs: Vec<Reloc>,
    /// Word index just past each op; a submit may split only here.
    pub(crate) op_ends: Vec<usize>,
    pub(crate) bos: Vec<Arc<Bo>>,
}

impl CmdBuf {
    /// Append a raw word.
    pub fn push(&mut self, word: u32) {
        self.words.push(word);
    }

    /// LOAD_STATE of `values` to consecutive registers starting at byte address `addr`,
    /// padded to 64 bits.
    pub fn load_state(&mut self, addr: u32, values: &[u32]) {
        assert!(!values.is_empty() && values.len() <= LOAD_STATE_MAX);
        debug_assert!(self.words.len().is_multiple_of(2), "LOAD_STATE must start 64-bit aligned");
        self.push(LOAD_STATE_OP | ((values.len() as u32) << 16) | ((addr >> 2) & 0xffff));
        self.words.extend_from_slice(values);
        if values.len().is_multiple_of(2) {
            self.push(0);
        }
    }

    /// Mark the end of an op.
    pub fn end_op(&mut self) {
        self.op_ends.push(self.words.len());
    }

    /// Number of words.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Whether no word was pushed.
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_state_one_value_is_header_plus_value() {
        let mut c = CmdBuf::default();
        c.load_state(GL_FLUSH_CACHE, &[GL_FLUSH_CACHE_PE2D]);
        c.end_op();
        assert_eq!(c.words, vec![0x0801_0e03, 0x8]);
        assert_eq!(c.op_ends, vec![2]);
    }

    #[test]
    fn load_state_pads_to_64_bits() {
        let mut c = CmdBuf::default();
        c.load_state(0x1200, &[1, 2]);
        assert_eq!(c.words, vec![0x0802_0480, 1, 2, 0]);
    }
}
