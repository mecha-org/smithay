//! Renderer for the Vivante 2D core (GC320/GC520L) through mainline etnaviv.
//!
//! libdrm_etnaviv is loaded at runtime; a system without it, or without an
//! etnaviv node exposing a 2D-only core, simply cannot create an [`EtnaRenderer`].

use std::os::fd::OwnedFd;

use drm_fourcc::DrmFourcc;

use crate::backend::{SwapBuffersError, drm::DrmNode};

mod cmd;
mod device;
mod fence;
mod ffi;
mod regs;

pub use device::find_2d_device;
pub use fence::SyncFileFence;

use device::Device;

/// Error returned by the etnaviv 2D renderer
#[derive(Debug, thiserror::Error)]
pub enum EtnaError {
    /// libdrm_etnaviv could not be loaded
    #[error("libdrm_etnaviv: {0}")]
    Library(String),
    /// The device has no 2D-only core
    #[error("no etnaviv 2D core")]
    NoCore,
    /// A libdrm_etnaviv call failed
    #[error("etnaviv device call failed: {0}")]
    Device(&'static str),
    /// Unsupported pixel format
    #[error("unsupported pixel format: {0:?}")]
    UnsupportedFormat(DrmFourcc),
    /// Unsupported modifier
    #[error("unsupported modifier: {0:#x}")]
    UnsupportedModifier(u64),
    /// Unsupported buffer layout (stride, offset, planes)
    #[error("unsupported buffer layout: {0}")]
    BadLayout(&'static str),
    /// Buffer or command stream larger than the hardware supports
    #[error("too large")]
    TooLarge,
    /// Unsupported operation
    #[error("unsupported: {0}")]
    Unsupported(&'static str),
    /// The kernel rejected a submit
    #[error("submit failed ({0})")]
    Submit(i32),
    /// An object from another renderer or device was passed in
    #[error("object belongs to another renderer")]
    Mismatch,
}

impl From<EtnaError> for SwapBuffersError {
    fn from(err: EtnaError) -> Self {
        match err {
            x @ EtnaError::Submit(_) => SwapBuffersError::TemporaryFailure(Box::new(x)),
            x => SwapBuffersError::ContextLost(Box::new(x)),
        }
    }
}

/// Renderer driving the etnaviv 2D core.
#[derive(Debug)]
pub struct EtnaRenderer {
    #[allow(dead_code)] // drawn on from the frame (later tasks)
    device: Device,
    node: Option<DrmNode>,
}

impl EtnaRenderer {
    /// Create a renderer on the first 2D-only core of the etnaviv render node `fd`
    /// (see [`find_2d_device`]).
    pub fn new(fd: OwnedFd) -> Result<Self, EtnaError> {
        let node = DrmNode::from_file(&fd).ok();
        let device = Device::new(fd)?;
        Ok(EtnaRenderer { device, node })
    }

    /// The DRM node the renderer was created on.
    pub fn drm_node(&self) -> Option<DrmNode> {
        self.node
    }
}

/// Internals re-exported for the device tests in `tests/etna_pixels.rs`. Not a stable API.
#[doc(hidden)]
pub mod test_support {
    pub use super::cmd::{CmdBuf, GL_FLUSH_CACHE, GL_FLUSH_CACHE_PE2D};
    pub use super::device::{Bo, Device, PREP_READ, PREP_WRITE, find_2d_device};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_error_is_temporary_everything_else_context_lost() {
        assert!(matches!(
            SwapBuffersError::from(EtnaError::Submit(-1)),
            SwapBuffersError::TemporaryFailure(_)
        ));
        assert!(matches!(
            SwapBuffersError::from(EtnaError::NoCore),
            SwapBuffersError::ContextLost(_)
        ));
    }
}
