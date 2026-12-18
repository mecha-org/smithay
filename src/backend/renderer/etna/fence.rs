//! `sync_file` out-fence of an etnaviv submit.

use std::os::fd::{AsFd, OwnedFd};

use rustix::{
    event::{PollFd, PollFlags, poll},
    io::Errno,
    time::Timespec,
};

use crate::backend::renderer::sync::{Fence, Interrupted};

/// A `sync_file` fd that signals when the GPU job it was exported from completes.
#[derive(Debug)]
pub struct SyncFileFence {
    fd: OwnedFd,
    /// Identifies the [`Device`](super::device::Device) pipe that submitted the job.
    ring: u64,
}

impl SyncFileFence {
    pub(crate) fn new(fd: OwnedFd, ring: u64) -> Self {
        Self { fd, ring }
    }

    pub(crate) fn ring(&self) -> u64 {
        self.ring
    }

    /// Poll for readability; `None` blocks until signalled.
    fn poll(&self, timeout: Option<&Timespec>) -> Result<bool, Errno> {
        let mut fds = [PollFd::new(&self.fd, PollFlags::IN)];
        poll(&mut fds, timeout).map(|n| n > 0)
    }
}

impl Fence for SyncFileFence {
    fn is_signaled(&self) -> bool {
        matches!(
            self.poll(Some(&Timespec {
                tv_sec: 0,
                tv_nsec: 0
            })),
            Ok(true)
        )
    }

    fn wait(&self) -> Result<(), Interrupted> {
        loop {
            match self.poll(None) {
                Ok(true) => return Ok(()),
                Ok(false) | Err(Errno::INTR) | Err(Errno::AGAIN) => continue,
                Err(_) => return Err(Interrupted),
            }
        }
    }

    fn is_exportable(&self) -> bool {
        true
    }

    fn export(&self) -> Option<OwnedFd> {
        self.fd.as_fd().try_clone_to_owned().ok()
    }
}
