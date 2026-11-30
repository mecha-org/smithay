//! Renderer for the Vivante 2D core (GC320/GC520L) through mainline etnaviv.
//!
//! libdrm_etnaviv is loaded at runtime; a system without it, or without an
//! etnaviv node exposing a 2D-only core, simply cannot create an [`EtnaRenderer`].

use std::{collections::HashMap, marker::PhantomData, os::fd::OwnedFd, sync::Arc};

use drm_fourcc::DrmFourcc;

#[cfg(feature = "wayland_frontend")]
use wayland_server::protocol::wl_buffer;

#[cfg(feature = "wayland_frontend")]
use crate::backend::renderer::{ImportDmaWl, ImportMemWl};
use crate::{
    backend::{
        SwapBuffersError,
        allocator::{
            Buffer, Fourcc,
            dmabuf::{Dmabuf, WeakDmabuf},
            format::FormatSet,
        },
        drm::DrmNode,
        renderer::{
            Bind, Color32F, ContextId, DebugFlags, Frame, ImportDma, ImportMem, Renderer, RendererSuper,
            Texture, TextureFilter, sync::SyncPoint,
        },
    },
    utils::{Buffer as BufferCoord, Physical, Rectangle, Size, Transform},
};

mod cmd;
mod device;
mod fence;
mod ffi;
mod regs;
mod surface;

pub use device::find_2d_device;
pub use fence::SyncFileFence;

use cmd::Tiling;
use device::{Bo, Device};
use surface::{MEM_STRIDE_ALIGN, PixFormat, Surface, check_size, validate_dmabuf};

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
    /// Waiting for a fence was interrupted
    #[error("interrupted while waiting for a fence")]
    Interrupted,
}

impl From<EtnaError> for SwapBuffersError {
    fn from(err: EtnaError) -> Self {
        match err {
            x @ (EtnaError::Submit(_) | EtnaError::Interrupted) => {
                SwapBuffersError::TemporaryFailure(Box::new(x))
            }
            x => SwapBuffersError::ContextLost(Box::new(x)),
        }
    }
}

/// A texture of the etnaviv 2D renderer: an imported dmabuf or an uploaded memory buffer.
#[derive(Debug, Clone)]
pub struct EtnaTexture(Arc<Surface>);

impl Texture for EtnaTexture {
    fn width(&self) -> u32 {
        self.0.width()
    }
    fn height(&self) -> u32 {
        self.0.height()
    }
    fn format(&self) -> Option<Fourcc> {
        Some(self.0.fourcc())
    }
}

/// A framebuffer of the etnaviv 2D renderer: a bound linear dmabuf.
#[derive(Debug)]
pub struct EtnaTarget<'a> {
    #[allow(dead_code)] // drawn into by the frame from the next task on
    surface: Arc<Surface>,
    _dmabuf: PhantomData<&'a mut Dmabuf>,
}

impl Texture for EtnaTarget<'_> {
    fn width(&self) -> u32 {
        self.surface.width()
    }
    fn height(&self) -> u32 {
        self.surface.height()
    }
    fn format(&self) -> Option<Fourcc> {
        Some(self.surface.fourcc())
    }
}

/// A frame of the etnaviv 2D renderer.
#[derive(Debug)]
pub struct EtnaFrame<'frame, 'buffer> {
    context_id: ContextId<EtnaTexture>,
    output_size: Size<i32, Physical>,
    transform: Transform,
    _target: PhantomData<&'frame mut EtnaTarget<'buffer>>,
}

impl Frame for EtnaFrame<'_, '_> {
    type Error = EtnaError;
    type TextureId = EtnaTexture;

    fn context_id(&self) -> ContextId<EtnaTexture> {
        self.context_id.clone()
    }

    fn clear(&mut self, _color: Color32F, _at: &[Rectangle<i32, Physical>]) -> Result<(), EtnaError> {
        Err(EtnaError::Unsupported("frame"))
    }

    fn draw_solid(
        &mut self,
        _dst: Rectangle<i32, Physical>,
        _damage: &[Rectangle<i32, Physical>],
        _color: Color32F,
    ) -> Result<(), EtnaError> {
        Err(EtnaError::Unsupported("frame"))
    }

    fn render_texture_from_to(
        &mut self,
        _texture: &EtnaTexture,
        _src: Rectangle<f64, BufferCoord>,
        _dst: Rectangle<i32, Physical>,
        _damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        _src_transform: Transform,
        _alpha: f32,
    ) -> Result<(), EtnaError> {
        Err(EtnaError::Unsupported("frame"))
    }

    fn transformation(&self) -> Transform {
        self.transform
    }

    fn output_size(&self) -> Size<i32, Physical> {
        self.output_size
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), EtnaError> {
        sync.wait().map_err(|_| EtnaError::Interrupted)
    }

    fn finish(self) -> Result<SyncPoint, EtnaError> {
        Err(EtnaError::Unsupported("frame"))
    }
}

/// Renderer driving the etnaviv 2D core.
#[derive(Debug)]
pub struct EtnaRenderer {
    device: Device,
    node: Option<DrmNode>,
    context_id: ContextId<EtnaTexture>,
    /// Imported dmabufs, dropped once the dmabuf is gone.
    dmabuf_cache: HashMap<WeakDmabuf, EtnaTexture>,
    /// Bound render targets, dropped once the dmabuf is gone.
    target_cache: HashMap<WeakDmabuf, Arc<Surface>>,
    upscale_filter: TextureFilter,
    downscale_filter: TextureFilter,
    debug_flags: DebugFlags,
}

impl EtnaRenderer {
    /// Create a renderer on the first 2D-only core of the etnaviv render node `fd`
    /// (see [`find_2d_device`]).
    pub fn new(fd: OwnedFd) -> Result<Self, EtnaError> {
        let node = DrmNode::from_file(&fd).ok();
        let device = Device::new(fd)?;
        Ok(EtnaRenderer {
            device,
            node,
            context_id: ContextId::new(),
            dmabuf_cache: HashMap::new(),
            target_cache: HashMap::new(),
            upscale_filter: TextureFilter::Linear,
            downscale_filter: TextureFilter::Linear,
            debug_flags: DebugFlags::empty(),
        })
    }

    /// The DRM node the renderer was created on.
    pub fn drm_node(&self) -> Option<DrmNode> {
        self.node
    }

    /// Formats this renderer can render into: ARGB8888 and XRGB8888, linear.
    pub fn render_formats(&self) -> FormatSet {
        surface::target_formats()
    }

    /// Drop cache entries whose dmabuf no longer exists.
    fn cleanup(&mut self) {
        self.dmabuf_cache.retain(|weak, _| !weak.is_gone());
        self.target_cache.retain(|weak, _| !weak.is_gone());
    }

    /// Import a validated dmabuf's single plane as a [`Surface`].
    fn import_surface(
        &self,
        dmabuf: &Dmabuf,
        format: PixFormat,
        tiling: Tiling,
    ) -> Result<Surface, EtnaError> {
        let fd = dmabuf.handles().next().ok_or(EtnaError::BadLayout("no plane"))?;
        let offset = dmabuf.offsets().next().unwrap_or(0);
        let stride = dmabuf.strides().next().unwrap_or(0);
        let size = dmabuf.size();
        let bo = Arc::new(Bo::from_dmabuf(&self.device, fd)?);
        Surface::new(
            bo,
            format,
            tiling,
            size.w as u32,
            size.h as u32,
            offset,
            stride,
            false,
        )
    }

    /// A new linear, CPU-writable surface of `size`.
    fn new_mem_surface(&self, format: PixFormat, width: u32, height: u32) -> Result<Surface, EtnaError> {
        let stride = (width * 4).next_multiple_of(MEM_STRIDE_ALIGN);
        let bo = Arc::new(Bo::new(&self.device, stride * height)?);
        Surface::new(bo, format, Tiling::Linear, width, height, 0, stride, true)
    }
}

impl RendererSuper for EtnaRenderer {
    type Error = EtnaError;
    type TextureId = EtnaTexture;
    type Framebuffer<'buffer> = EtnaTarget<'buffer>;
    type Frame<'frame, 'buffer>
        = EtnaFrame<'frame, 'buffer>
    where
        'buffer: 'frame,
        Self: 'frame;
}

impl Renderer for EtnaRenderer {
    fn context_id(&self) -> ContextId<EtnaTexture> {
        self.context_id.clone()
    }

    fn downscale_filter(&mut self, filter: TextureFilter) -> Result<(), EtnaError> {
        self.downscale_filter = filter;
        Ok(())
    }

    fn upscale_filter(&mut self, filter: TextureFilter) -> Result<(), EtnaError> {
        self.upscale_filter = filter;
        Ok(())
    }

    fn set_debug_flags(&mut self, flags: DebugFlags) {
        self.debug_flags = flags;
    }

    fn debug_flags(&self) -> DebugFlags {
        self.debug_flags
    }

    fn render<'frame, 'buffer>(
        &'frame mut self,
        _framebuffer: &'frame mut EtnaTarget<'buffer>,
        _output_size: Size<i32, Physical>,
        _dst_transform: Transform,
    ) -> Result<EtnaFrame<'frame, 'buffer>, EtnaError>
    where
        'buffer: 'frame,
    {
        Err(EtnaError::Unsupported("render"))
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), EtnaError> {
        sync.wait().map_err(|_| EtnaError::Interrupted)
    }

    fn cleanup_texture_cache(&mut self) -> Result<(), EtnaError> {
        self.cleanup();
        Ok(())
    }

    fn invalidate_caches(&mut self) -> Result<(), EtnaError> {
        self.dmabuf_cache.clear();
        self.target_cache.clear();
        Ok(())
    }
}

impl ImportDma for EtnaRenderer {
    fn dmabuf_formats(&self) -> FormatSet {
        surface::sampling_formats()
    }

    fn import_dmabuf(
        &mut self,
        dmabuf: &Dmabuf,
        _damage: Option<&[Rectangle<i32, BufferCoord>]>,
    ) -> Result<EtnaTexture, EtnaError> {
        if let Some(tex) = self.dmabuf_cache.get(&dmabuf.weak()) {
            return Ok(tex.clone());
        }
        let (format, tiling) = validate_dmabuf(dmabuf)?;
        let tex = EtnaTexture(Arc::new(self.import_surface(dmabuf, format, tiling)?));
        self.dmabuf_cache.insert(dmabuf.weak(), tex.clone());
        Ok(tex)
    }
}

#[cfg(feature = "wayland_frontend")]
impl ImportDmaWl for EtnaRenderer {}

impl ImportMem for EtnaRenderer {
    fn import_memory(
        &mut self,
        data: &[u8],
        format: Fourcc,
        size: Size<i32, BufferCoord>,
        flipped: bool,
    ) -> Result<EtnaTexture, EtnaError> {
        if flipped {
            return Err(EtnaError::Unsupported("flipped memory import"));
        }
        let pix = PixFormat::from_fourcc(format).ok_or(EtnaError::UnsupportedFormat(format))?;
        let (w, h) = check_size(size.w, size.h)?;
        let surface = self.new_mem_surface(pix, w, h)?;
        // SAFETY: `data` is a live slice of `data.len()` bytes.
        unsafe {
            surface.write_rects(
                data.as_ptr(),
                data.len(),
                w as usize * 4,
                &[Rectangle::from_size(size)],
            )?
        };
        Ok(EtnaTexture(Arc::new(surface)))
    }

    fn update_memory(
        &mut self,
        texture: &EtnaTexture,
        data: &[u8],
        region: Rectangle<i32, BufferCoord>,
    ) -> Result<(), EtnaError> {
        let surface = &texture.0;
        let bounds = Rectangle::<i32, BufferCoord>::from_size(
            (surface.width() as i32, surface.height() as i32).into(),
        );
        if !bounds.contains_rect(region) {
            return Err(EtnaError::BadLayout("region outside the texture"));
        }
        // SAFETY: `data` is a live slice of `data.len()` bytes.
        unsafe { surface.write_rects(data.as_ptr(), data.len(), surface.width() as usize * 4, &[region]) }
    }

    fn mem_formats(&self) -> Box<dyn Iterator<Item = Fourcc>> {
        Box::new(PixFormat::ALL.into_iter().map(PixFormat::fourcc))
    }
}

/// Per-surface shm texture cache in the surface's `data_map`, one texture per renderer.
/// A private type, so it cannot collide with anything the compositor stores there.
#[cfg(feature = "wayland_frontend")]
struct ShmCache(std::sync::Mutex<HashMap<ContextId<EtnaTexture>, Arc<Surface>>>);

#[cfg(feature = "wayland_frontend")]
impl ImportMemWl for EtnaRenderer {
    fn import_shm_buffer(
        &mut self,
        buffer: &wl_buffer::WlBuffer,
        surface: Option<&crate::wayland::compositor::SurfaceData>,
        damage: &[Rectangle<i32, BufferCoord>],
    ) -> Result<EtnaTexture, EtnaError> {
        use crate::wayland::shm::{shm_format_to_fourcc, with_buffer_contents};

        let mut cache = surface.map(|data| {
            data.data_map
                .get_or_insert_threadsafe(|| ShmCache(std::sync::Mutex::new(HashMap::new())))
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        let id = self.context_id.clone();

        with_buffer_contents(buffer, |ptr, len, data| {
            let fourcc = shm_format_to_fourcc(data.format).ok_or(EtnaError::Unsupported("shm format"))?;
            let pix = PixFormat::from_fourcc(fourcc).ok_or(EtnaError::UnsupportedFormat(fourcc))?;
            let (w, h) = check_size(data.width, data.height)?;
            if data.offset < 0 || data.stride < 0 || data.offset as usize > len {
                return Err(EtnaError::BadLayout("shm offset or stride"));
            }
            let reuse = cache
                .as_ref()
                .and_then(|c| c.get(&id).cloned())
                .filter(|s| (s.width(), s.height(), s.fourcc()) == (w, h, fourcc));
            let full = [Rectangle::from_size((w as i32, h as i32).into())];
            let (surface, rects) = match reuse {
                Some(s) if !damage.is_empty() => (s, damage),
                Some(s) => (s, &full[..]),
                None => {
                    let s = Arc::new(self.new_mem_surface(pix, w, h)?);
                    if let Some(c) = cache.as_mut() {
                        c.insert(id.clone(), s.clone());
                    }
                    (s, &full[..])
                }
            };
            let offset = data.offset as usize;
            // SAFETY: smithay's shm handler keeps `ptr..ptr + len` mapped for the closure.
            unsafe { surface.write_rects(ptr.add(offset), len - offset, data.stride as usize, rects)? };
            Ok(EtnaTexture(surface))
        })
        .map_err(|_| EtnaError::Unsupported("shm buffer not accessible"))?
    }
}

impl Bind<Dmabuf> for EtnaRenderer {
    fn bind<'a>(&mut self, dmabuf: &'a mut Dmabuf) -> Result<EtnaTarget<'a>, EtnaError> {
        self.cleanup();
        let surface = match self.target_cache.get(&dmabuf.weak()) {
            Some(s) => s.clone(),
            None => {
                let (format, tiling) = validate_dmabuf(dmabuf)?;
                if tiling != Tiling::Linear {
                    return Err(EtnaError::UnsupportedModifier(dmabuf.format().modifier.into()));
                }
                let s = Arc::new(self.import_surface(dmabuf, format, tiling)?);
                self.target_cache.insert(dmabuf.weak(), s.clone());
                s
            }
        };
        Ok(EtnaTarget {
            surface,
            _dmabuf: PhantomData,
        })
    }

    fn supported_formats(&self) -> Option<FormatSet> {
        Some(surface::target_formats())
    }
}

/// Internals re-exported for the device tests in `tests/etna_pixels.rs`. Not a stable API.
#[doc(hidden)]
pub mod test_support {
    pub use super::cmd::{CmdBuf, GL_FLUSH_CACHE, GL_FLUSH_CACHE_PE2D};
    pub use super::device::{Bo, Device, PREP_READ, PREP_WRITE, find_2d_device};

    /// Number of live entries in the renderer's bind-target cache.
    pub fn target_cache_len(r: &super::EtnaRenderer) -> usize {
        r.target_cache.len()
    }

    /// The pixels of a linear texture, row by row, after waiting for the GPU.
    pub fn read_texture(tex: &super::EtnaTexture) -> Result<Vec<u32>, super::EtnaError> {
        tex.0.read_linear()
    }

    /// Number of live entries in the renderer's dmabuf import cache.
    pub fn dmabuf_cache_len(r: &super::EtnaRenderer) -> usize {
        r.dmabuf_cache.len()
    }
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
            SwapBuffersError::from(EtnaError::Interrupted),
            SwapBuffersError::TemporaryFailure(_)
        ));
        assert!(matches!(
            SwapBuffersError::from(EtnaError::NoCore),
            SwapBuffersError::ContextLost(_)
        ));
    }

    #[test]
    fn texture_is_send_sync_static() {
        fn check<T: Clone + Send + Sync + 'static>() {}
        check::<EtnaTexture>();
    }
}
