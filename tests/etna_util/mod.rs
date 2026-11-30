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

#[cfg(feature = "backend_gbm")]
/// A GBM buffer of `fourcc` (linear) on the etnaviv render node, exported as a dmabuf.
/// The GBM bo itself is dropped; the dmabuf's fds keep the memory alive.
pub fn gbm_dmabuf(
    fourcc: smithay::backend::allocator::Fourcc,
    width: u32,
    height: u32,
) -> Result<smithay::backend::allocator::dmabuf::Dmabuf, String> {
    use smithay::backend::allocator::{
        Buffer, Modifier,
        dmabuf::{AsDmabuf, Dmabuf, DmabufFlags},
        gbm::{GbmAllocator, GbmBufferFlags, GbmDevice},
    };
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/dri/renderD128")
        .map_err(|e| e.to_string())?;
    let mut alloc = GbmAllocator::new(
        GbmDevice::new(file).map_err(|e| e.to_string())?,
        GbmBufferFlags::RENDERING,
    );
    let bo = alloc
        .create_buffer_with_flags(
            width,
            height,
            fourcc,
            &[Modifier::Linear],
            GbmBufferFlags::RENDERING | GbmBufferFlags::LINEAR,
        )
        .map_err(|e| e.to_string())?;
    let dmabuf = bo.export().map_err(|e| e.to_string())?;
    if dmabuf.format().modifier != Modifier::Invalid {
        return Ok(dmabuf);
    }
    // Without gbm_bo_create_with_modifiers2 the LINEAR-flag allocation reports an implicit
    // modifier; it is linear, so describe it as such.
    let mut b = Dmabuf::builder(dmabuf.size(), fourcc, Modifier::Linear, DmabufFlags::empty());
    for ((fd, offset), stride) in dmabuf.handles().zip(dmabuf.offsets()).zip(dmabuf.strides()) {
        b.add_plane(
            fd.try_clone_to_owned().map_err(|e| e.to_string())?,
            offset,
            stride,
        );
    }
    b.build().ok_or_else(|| "no planes".to_string())
}
