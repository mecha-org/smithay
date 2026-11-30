//! Helpers for the etnaviv 2D device tests. On a machine without a 2D core
//! (or without libdrm_etnaviv) every helper returns `None` and the tests skip.
#![allow(dead_code)]

use smithay::backend::renderer::etna::{
    EtnaRenderer,
    test_support::{Device, find_2d_device},
};

/// Print the skip notice. Tests `return skip()` when there is no 2D core.
#[allow(clippy::disallowed_macros)] // the device runner greps for SKIP on stderr
pub fn skip() {
    eprintln!("SKIP: no 2D core");
}

/// A renderer on the first 2D core, or `None` when there is none.
pub fn renderer() -> Option<EtnaRenderer> {
    let (fd, _) = find_2d_device().expect("probe failed")?;
    Some(EtnaRenderer::new(fd).expect("EtnaRenderer::new"))
}

/// A raw device on the first 2D core, or `None` when there is none.
pub fn device() -> Option<Device> {
    let (fd, _) = find_2d_device().expect("probe failed")?;
    Some(Device::new(fd).expect("Device::new"))
}
