//! Renderer for the Vivante 2D core through mainline etnaviv.
//!
//! libdrm_etnaviv is loaded at runtime; a system without it, or without an
//! etnaviv node exposing a 2D-only core, simply cannot create an [`EtnaRenderer`].
//!
//! Validated on the GC520L (i.MX8MP, model 0x520, revision 0x5341) only; other 2D cores are
//! untested. [`find_2d_device`] and [`EtnaRenderer::new`] accept any 2D-only core, so callers
//! that want to restrict it can check [`Core2d::model`].

use std::{
    collections::{HashMap, VecDeque},
    marker::PhantomData,
    os::fd::OwnedFd,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use drm_fourcc::DrmFourcc;
use tracing::warn;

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
            Bind, Blit, Color32F, ContextId, DebugFlags, ExportMem, Frame, ImportDma, ImportMem, Offscreen,
            Renderer, RendererSuper, Texture, TextureFilter, TextureMapping, sync::SyncPoint,
        },
    },
    utils::{Buffer as BufferCoord, Physical, Rectangle, Size, Transform},
};

mod cmd;
mod device;
mod fence;
mod ffi;
mod filter;
mod geom;
mod regs;
mod scratch;
mod surface;

pub use device::{Core2d, find_2d_device};
pub use fence::SyncFileFence;

use cmd::{Blend, CmdBuf, Rect, Tiling};
use device::{Bo, Device, STREAM_WORDS};
use geom::{
    DrawPlan, detile_region, effective_transform, filter_chain, output_rect, plan_texture_draw, pre_image,
    rect_inverse,
};
use scratch::ScratchPool;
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
pub struct EtnaTexture {
    surface: Arc<Surface>,
}

impl EtnaTexture {
    fn new(surface: Surface) -> Self {
        Self::from_arc(Arc::new(surface))
    }

    fn from_arc(surface: Arc<Surface>) -> Self {
        EtnaTexture { surface }
    }
}

impl Texture for EtnaTexture {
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

/// A framebuffer of the etnaviv 2D renderer: a bound linear dmabuf.
#[derive(Debug)]
pub struct EtnaTarget<'a> {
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

/// Colour `c` (premultiplied) as an `A8R8G8B8` word.
fn color_argb(c: Color32F) -> u32 {
    let ch = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    ch(c.a()) << 24 | ch(c.r()) << 16 | ch(c.g()) << 8 | ch(c.b())
}

fn to_rect(r: Rectangle<i32, Physical>) -> Rect {
    Rect::new(r.loc.x, r.loc.y, r.size.w, r.size.h)
}

/// `rects` relative to `origin`, in target coordinates, clipped to `bounds`; empty ones dropped.
fn absolute(
    rects: &[Rectangle<i32, Physical>],
    origin: Rectangle<i32, Physical>,
    bounds: Rectangle<i32, Physical>,
) -> Vec<Rectangle<i32, Physical>> {
    rects
        .iter()
        .filter(|r| r.size.w > 0 && r.size.h > 0)
        .filter_map(|r| Rectangle::new(r.loc + origin.loc, r.size).intersection(bounds))
        .filter(|r| r.size.w > 0 && r.size.h > 0)
        .collect()
}

/// Warn, once per process, that a filtered draw outside what the 2D core can do was skipped.
/// `(DE_FORMAT_*, has_alpha)` the 32-bit ARGB scratch reads as when it holds a texture with
/// (or without) a meaningful alpha channel: its own layout, never the texture's format.
fn scratch_source_format(has_alpha: bool) -> (u32, bool) {
    let pix = if has_alpha {
        PixFormat::Argb8888
    } else {
        PixFormat::Xrgb8888
    };
    (pix.de_format(), has_alpha)
}

fn warn_skipped_draw(src: (f64, f64, f64, f64), dst: Rect) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        warn!(
            ?src,
            ?dst,
            "etna: scaled draw outside the filter's measured scales or sizes, skipping it"
        );
    }
}

/// A frame of the etnaviv 2D renderer. Ops are recorded into one command buffer and submitted
/// by [`Frame::finish`] (or on drop).
#[derive(Debug)]
pub struct EtnaFrame<'frame, 'buffer> {
    renderer: &'frame mut EtnaRenderer,
    target: Arc<Surface>,
    cmd: CmdBuf,
    context_id: ContextId<EtnaTexture>,
    /// The logical size: `transform.transform_size(mode size)`. Frame rects arrive in it.
    output_size: Size<i32, Physical>,
    /// The output transform: logical rects map to the framebuffer through it ([`output_rect`]).
    transform: Transform,
    finished: bool,
    _target: PhantomData<&'frame mut EtnaTarget<'buffer>>,
}

impl EtnaFrame<'_, '_> {
    /// The logical output rect, for clipping logical rects before they are mapped.
    fn bounds(&self) -> Rectangle<i32, Physical> {
        Rectangle::from_size(self.output_size)
    }

    /// Logical rect `r` in framebuffer coordinates.
    fn to_fb(&self, r: Rectangle<i32, Physical>) -> Rectangle<i32, Physical> {
        output_rect(r, self.transform, self.output_size)
    }

    /// The LINEAR surface a filter blit of `src` from `surface` reads, `src` in its coordinates
    /// and the clamp bounds: the texture itself if LINEAR; otherwise the part of it the filter
    /// reads (see [`detile_region`]), copied into a scratch surface this frame. The copy runs
    /// every frame, so a client redrawing into the same buffer is picked up.
    fn filter_source(
        &mut self,
        surface: &Arc<Surface>,
        src: (f64, f64, f64, f64),
    ) -> Result<(Arc<Surface>, (f64, f64, f64, f64), Rect), EtnaError> {
        let (tw, th) = (surface.width() as i32, surface.height() as i32);
        if surface.tiling() == Tiling::Linear {
            return Ok((surface.clone(), src, Rect::new(0, 0, tw, th)));
        }
        let region = detile_region(src, (tw, th).into());
        let renderer = &mut *self.renderer;
        let scratch = renderer
            .scratch
            .acquire(&renderer.device, region.w as u32, region.h as u32)?;
        let local = Rect::new(0, 0, region.w, region.h);
        let dst = scratch.desc(&mut self.cmd);
        let from = surface.desc(&mut self.cmd);
        self.cmd.blit(&dst, &from, Blend::Copy, &[(region, local)]);
        // The VR reads what the blit wrote: a full stall barrier between them.
        self.cmd.barrier();
        let src = (src.0 - region.x as f64, src.1 - region.y as f64, src.2, src.3);
        Ok((scratch, src, local))
    }

    /// [`Self::filter_source`], then the intermediate passes of `chain` (see [`filter_chain`]):
    /// each a whole scratch surface filtered from the previous one, each pass in range. Returns
    /// the surface, source rect and clamp bounds the final pass reads.
    /// [`EtnaError::TooLarge`] when a scratch surface would exceed the core's size limit.
    fn chained_source(
        &mut self,
        surface: &Arc<Surface>,
        src: (f64, f64, f64, f64),
        chain: &[(i32, i32)],
    ) -> Result<(Arc<Surface>, (f64, f64, f64, f64), Rect), EtnaError> {
        let (mut source, mut src, mut bounds) = self.filter_source(surface, src)?;
        for &(w, h) in chain {
            let renderer = &mut *self.renderer;
            let next = renderer.scratch.acquire(&renderer.device, w as u32, h as u32)?;
            let whole = Rect::new(0, 0, w, h);
            let to = next.desc(&mut self.cmd);
            let from = source.desc(&mut self.cmd);
            self.cmd
                .filter(&to, &from, Blend::Copy, src, whole, bounds, &[whole]);
            (source, src, bounds) = (next, (0.0, 0.0, w as f64, h as f64), whole);
        }
        Ok((source, src, bounds))
    }

    /// A filtered draw with effective transform `t != Normal`: filter `src` of `source` (LINEAR,
    /// clamped to `bounds`) in buffer orientation into a scratch surface holding just the
    /// pre-images of the windows (their bounding box), then blit it 1:1 with `t` onto each
    /// framebuffer window, copied or blended. `dst` and the windows are framebuffer rects;
    /// `format` is the texture's `(DE format, has_alpha)`, so an XRGB texture's scratch reads as
    /// opaque. [`EtnaError::TooLarge`] when the scratch would exceed the core's size limit.
    #[allow(clippy::too_many_arguments)]
    fn filter_transformed(
        &mut self,
        source: &Arc<Surface>,
        src: (f64, f64, f64, f64),
        bounds: Rect,
        dst: Rect,
        t: Transform,
        copy_windows: &[Rect],
        blend_windows: &[Rect],
        alpha: u8,
        has_alpha: bool,
    ) -> Result<(), EtnaError> {
        let pairs = |windows: &[Rect]| -> Vec<(Rect, Rect)> {
            windows.iter().map(|&w| (pre_image(w, dst, t), w)).collect()
        };
        let (mut copy, mut blend) = (pairs(copy_windows), pairs(blend_windows));
        let Some(bbox) = copy.iter().chain(&blend).map(|(p, _)| *p).reduce(|a, b| {
            let (x, y) = (a.x.min(b.x), a.y.min(b.y));
            let (r, b) = ((a.x + a.w).max(b.x + b.w), (a.y + a.h).max(b.y + b.h));
            Rect::new(x, y, r - x, b - y)
        }) else {
            return Ok(());
        };
        let renderer = &mut *self.renderer;
        let scratch = renderer
            .scratch
            .acquire(&renderer.device, bbox.w as u32, bbox.h as u32)?;
        for (p, _) in copy.iter_mut().chain(blend.iter_mut()) {
            *p = Rect::new(p.x - bbox.x, p.y - bbox.y, p.w, p.h);
        }
        let pre = rect_inverse(t).transform_size(Size::<i32, Physical>::from((dst.w, dst.h)));
        let into = Rect::new(-bbox.x, -bbox.y, pre.w, pre.h);
        let windows: Vec<Rect> = copy.iter().chain(&blend).map(|(p, _)| *p).collect();
        let to = scratch.desc(&mut self.cmd);
        let from = source.desc(&mut self.cmd);
        self.cmd
            .filter(&to, &from, Blend::Copy, src, into, bounds, &windows);
        // The rotated blit reads what the filter wrote.
        self.cmd.barrier();
        let target = self.target.desc(&mut self.cmd);
        let mut from = scratch.desc(&mut self.cmd);
        (from.format, from.has_alpha) = scratch_source_format(has_alpha);
        if !copy.is_empty() {
            self.cmd.blit_transformed(&target, &from, Blend::Copy, t, &copy);
        }
        if !blend.is_empty() {
            self.cmd
                .blit_transformed(&target, &from, Blend::Over { global_alpha: alpha }, t, &blend);
        }
        Ok(())
    }

    /// Submit everything recorded, split at op boundaries into streams that fit; the last
    /// fence covers all of them (one pipe, in order).
    /// Scratch surfaces this frame used are tagged with the result's fence.
    fn submit(&mut self) -> Result<SyncPoint, EtnaError> {
        self.finished = true;
        let cmd = std::mem::take(&mut self.cmd);
        let sync = Self::submit_cmd(&mut self.renderer.device, cmd);
        match &sync {
            Ok(fence) => self.renderer.scratch.end_frame(fence),
            Err(_) => self.renderer.scratch.abandon_frame(),
        }
        sync
    }

    fn submit_cmd(device: &mut Device, cmd: CmdBuf) -> Result<SyncPoint, EtnaError> {
        if cmd.is_empty() {
            return Ok(SyncPoint::signaled());
        }
        let mut last = None;
        for range in cmd.split_ops(STREAM_WORDS as usize - 64) {
            last = Some(device.submit(&cmd.slice(range))?);
        }
        Ok(last.map(SyncPoint::from).unwrap_or_default())
    }
}

impl Frame for EtnaFrame<'_, '_> {
    type Error = EtnaError;
    type TextureId = EtnaTexture;

    fn context_id(&self) -> ContextId<EtnaTexture> {
        self.context_id.clone()
    }

    fn clear(&mut self, color: Color32F, at: &[Rectangle<i32, Physical>]) -> Result<(), EtnaError> {
        let rects: Vec<Rect> = at.iter().map(|r| to_rect(self.to_fb(*r))).collect();
        if rects.is_empty() {
            return Ok(());
        }
        let dst = self.target.desc(&mut self.cmd);
        self.cmd.clear(&dst, color_argb(color), &rects);
        Ok(())
    }

    fn draw_solid(
        &mut self,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        color: Color32F,
    ) -> Result<(), EtnaError> {
        let Some(area) = dst.intersection(self.bounds()) else {
            return Ok(());
        };
        let rects: Vec<Rect> = absolute(damage, dst, area)
            .into_iter()
            .map(|r| to_rect(self.to_fb(r)))
            .collect();
        let argb = color_argb(color);
        if rects.is_empty() || argb == 0 {
            return Ok(());
        }
        let target = self.target.desc(&mut self.cmd);
        if argb >> 24 == 0xff {
            self.cmd.clear(&target, argb, &rects);
            return Ok(());
        }
        let solid = self.renderer.solid_surface(argb)?;
        let src = solid.desc(&mut self.cmd);
        self.cmd.stretch(
            &target,
            &src,
            Blend::Over { global_alpha: 255 },
            Rect::new(0, 0, 1, 1),
            to_rect(self.to_fb(dst)),
            &rects,
        );
        Ok(())
    }

    fn render_texture_from_to(
        &mut self,
        texture: &EtnaTexture,
        src: Rectangle<f64, BufferCoord>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        src_transform: Transform,
        alpha: f32,
    ) -> Result<(), EtnaError> {
        let surface = texture.surface.clone();
        // Logical damage and opaque regions, then everything in framebuffer coordinates.
        let damage: Vec<_> = absolute(damage, dst, self.bounds())
            .into_iter()
            .map(|r| self.to_fb(r))
            .collect();
        let opaque: Vec<_> = opaque_regions
            .iter()
            .map(|r| self.to_fb(Rectangle::new(r.loc + dst.loc, r.size)))
            .collect();
        let dst = self.to_fb(dst);
        let e = effective_transform(src_transform, self.transform);
        let tex_size = (surface.width() as i32, surface.height() as i32).into();
        match plan_texture_draw(
            src,
            tex_size,
            dst,
            &damage,
            &opaque,
            alpha,
            surface.has_alpha(),
            e,
            // YUV is readable only by the filter blit: never planned as a plain blit.
            surface.is_yuv(),
        ) {
            DrawPlan::Nothing => {}
            DrawPlan::Unscaled {
                copy,
                blend,
                alpha,
                transform,
            } => {
                let target = self.target.desc(&mut self.cmd);
                let src = surface.desc(&mut self.cmd);
                if !copy.is_empty() {
                    self.cmd
                        .blit_transformed(&target, &src, Blend::Copy, transform, &copy);
                }
                if !blend.is_empty() {
                    self.cmd.blit_transformed(
                        &target,
                        &src,
                        Blend::Over { global_alpha: alpha },
                        transform,
                        &blend,
                    );
                }
            }
            DrawPlan::Filtered {
                src,
                dst: dst_rect,
                copy_windows,
                blend_windows,
                alpha,
                transform,
            } => {
                // The filter runs in buffer orientation: onto `dst_rect`'s pre-image.
                let pre = rect_inverse(transform)
                    .transform_size(Size::<i32, Physical>::from((dst_rect.w, dst_rect.h)));
                // Not drawable within the filter's measured scales and sizes: skip the draw,
                // never fail the frame (the destination is client-controlled).
                let Some(chain) = filter_chain(src.2, src.3, pre.w, pre.h) else {
                    warn_skipped_draw(src, dst_rect);
                    return Ok(());
                };
                let (source, src, bounds) = match self.chained_source(&surface, src, &chain) {
                    Err(EtnaError::TooLarge) => {
                        warn_skipped_draw(src, dst_rect);
                        return Ok(());
                    }
                    r => r?,
                };
                if transform == Transform::Normal {
                    let target = self.target.desc(&mut self.cmd);
                    let from = source.desc(&mut self.cmd);
                    if !copy_windows.is_empty() {
                        self.cmd
                            .filter(&target, &from, Blend::Copy, src, dst_rect, bounds, &copy_windows);
                    }
                    if !blend_windows.is_empty() {
                        self.cmd.filter(
                            &target,
                            &from,
                            Blend::Over { global_alpha: alpha },
                            src,
                            dst_rect,
                            bounds,
                            &blend_windows,
                        );
                    }
                    return Ok(());
                }
                match self.filter_transformed(
                    &source,
                    src,
                    bounds,
                    dst_rect,
                    transform,
                    &copy_windows,
                    &blend_windows,
                    alpha,
                    surface.has_alpha(),
                ) {
                    Err(EtnaError::TooLarge) => warn_skipped_draw(src, dst_rect),
                    r => r?,
                }
            }
        }
        Ok(())
    }

    fn transformation(&self) -> Transform {
        self.transform
    }

    fn output_size(&self) -> Size<i32, Physical> {
        self.output_size
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), EtnaError> {
        self.renderer.wait(sync)
    }

    fn finish(mut self) -> Result<SyncPoint, EtnaError> {
        self.submit()
    }
}

/// Whether `sync` was produced by the 2D pipe identified by `ring`.
fn is_own_fence(sync: &SyncPoint, ring: u64) -> bool {
    sync.get::<SyncFileFence>().is_some_and(|f| f.ring() == ring)
}

/// Jobs on one 2D pipe run strictly in submission order (with a kernel PE2D flush and FE/PE stall
/// between submits), so a fence from this renderer's own pipe needs no wait. Any other fence
/// blocks on the CPU: libdrm's `etna_cmd_stream_flush2` pairs `ETNA_SUBMIT_FENCE_FD_IN` with
/// `ETNA_SUBMIT_NO_IMPLICIT`, which would disable implicit sync for the whole submit.
fn wait_for_ring(sync: &SyncPoint, ring: u64) -> Result<(), EtnaError> {
    if is_own_fence(sync, ring) {
        return Ok(());
    }
    sync.wait().map_err(|_| EtnaError::Interrupted)
}

impl Drop for EtnaFrame<'_, '_> {
    fn drop(&mut self) {
        if !self.finished {
            if let Err(err) = self.submit() {
                warn!(?err, "etna: submitting a dropped frame failed");
            }
        }
    }
}

/// Renderer driving the etnaviv 2D core.
///
/// Scaled draws are always bilinear: `upscale_filter` and `downscale_filter`
/// store the [`TextureFilter`] but `Nearest` has no effect. [`DebugFlags`] are stored and
/// reported back but not implemented.
#[derive(Debug)]
pub struct EtnaRenderer {
    device: Device,
    node: Option<DrmNode>,
    context_id: ContextId<EtnaTexture>,
    /// Imported dmabufs, dropped once the dmabuf is gone.
    dmabuf_cache: HashMap<WeakDmabuf, EtnaTexture>,
    /// Bound render targets, dropped once the dmabuf is gone.
    target_cache: HashMap<WeakDmabuf, Arc<Surface>>,
    /// 1×1 ARGB surfaces of translucent solid colours, most recently used first.
    solid_cache: VecDeque<(u32, Arc<Surface>)>,
    /// De-tile targets for filter blits from tiled textures.
    scratch: ScratchPool,
    upscale_filter: TextureFilter,
    downscale_filter: TextureFilter,
    debug_flags: DebugFlags,
}

/// Entries kept in [`EtnaRenderer::solid_cache`].
const SOLID_CACHE_LEN: usize = 16;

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
            solid_cache: VecDeque::new(),
            scratch: ScratchPool::default(),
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

    /// A 1×1 ARGB surface holding the premultiplied colour `argb`, from an LRU cache. A
    /// surface is never rewritten, so frames still reading an evicted one stay correct.
    fn solid_surface(&mut self, argb: u32) -> Result<Arc<Surface>, EtnaError> {
        if let Some(i) = self.solid_cache.iter().position(|(c, _)| *c == argb) {
            let entry = self.solid_cache.remove(i).expect("index from position");
            let s = entry.1.clone();
            self.solid_cache.push_front(entry);
            return Ok(s);
        }
        let s = self.new_mem_surface(PixFormat::Argb8888, 1, 1)?;
        let px = argb.to_le_bytes();
        // SAFETY: `px` is a live 4-byte array.
        unsafe { s.write_rects(px.as_ptr(), px.len(), 4, &[Rectangle::from_size((1, 1).into())])? };
        let s = Arc::new(s);
        self.solid_cache.push_front((argb, s.clone()));
        self.solid_cache.truncate(SOLID_CACHE_LEN);
        Ok(s)
    }

    /// Drop cache entries whose dmabuf no longer exists.
    fn cleanup(&mut self) {
        self.dmabuf_cache.retain(|weak, _| !weak.is_gone());
        self.target_cache.retain(|weak, _| !weak.is_gone());
    }

    /// Import a validated dmabuf's planes as a [`Surface`]. Planes whose fds refer to the same
    /// file (equal `st_dev`/`st_ino`) as an earlier plane share its BO; every other fd is
    /// imported once.
    fn import_surface(
        &self,
        dmabuf: &Dmabuf,
        format: PixFormat,
        tiling: Tiling,
    ) -> Result<Surface, EtnaError> {
        let mut imported: Vec<(_, Arc<Bo>)> = Vec::new();
        let mut planes = Vec::with_capacity(dmabuf.num_planes());
        for ((fd, offset), stride) in dmabuf.handles().zip(dmabuf.offsets()).zip(dmabuf.strides()) {
            let st = rustix::fs::fstat(fd).map_err(|_| EtnaError::BadLayout("fstat on a dmabuf plane"))?;
            let file = (st.st_dev, st.st_ino);
            let bo = match imported.iter().find(|(f, _)| *f == file) {
                Some((_, bo)) => bo.clone(),
                None => {
                    let bo = Arc::new(Bo::from_dmabuf(&self.device, fd)?);
                    imported.push((file, bo.clone()));
                    bo
                }
            };
            planes.push((bo, offset, stride));
        }
        let size = dmabuf.size();
        Surface::from_planes(format, tiling, size.w as u32, size.h as u32, planes)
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

    /// Stored only: scaled draws are always bilinear.
    fn downscale_filter(&mut self, filter: TextureFilter) -> Result<(), EtnaError> {
        self.downscale_filter = filter;
        Ok(())
    }

    /// Stored only: scaled draws are always bilinear.
    fn upscale_filter(&mut self, filter: TextureFilter) -> Result<(), EtnaError> {
        self.upscale_filter = filter;
        Ok(())
    }

    /// Stored only: debug flags are not implemented.
    fn set_debug_flags(&mut self, flags: DebugFlags) {
        self.debug_flags = flags;
    }

    fn debug_flags(&self) -> DebugFlags {
        self.debug_flags
    }

    fn render<'frame, 'buffer>(
        &'frame mut self,
        framebuffer: &'frame mut EtnaTarget<'buffer>,
        output_size: Size<i32, Physical>,
        dst_transform: Transform,
    ) -> Result<EtnaFrame<'frame, 'buffer>, EtnaError>
    where
        'buffer: 'frame,
    {
        Ok(EtnaFrame {
            context_id: self.context_id.clone(),
            target: framebuffer.surface.clone(),
            cmd: CmdBuf::default(),
            output_size: dst_transform.transform_size(output_size),
            transform: dst_transform,
            finished: false,
            renderer: self,
            _target: PhantomData,
        })
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), EtnaError> {
        wait_for_ring(sync, self.device.ring())
    }

    fn cleanup_texture_cache(&mut self) -> Result<(), EtnaError> {
        self.cleanup();
        self.scratch.trim();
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
        let tex = EtnaTexture::new(self.import_surface(dmabuf, format, tiling)?);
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
        Ok(EtnaTexture::new(surface))
    }

    fn update_memory(
        &mut self,
        texture: &EtnaTexture,
        data: &[u8],
        region: Rectangle<i32, BufferCoord>,
    ) -> Result<(), EtnaError> {
        let surface = &texture.surface;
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
            Ok(EtnaTexture::from_arc(surface))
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
                if format.is_yuv() {
                    return Err(EtnaError::UnsupportedFormat(format.fourcc()));
                }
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

/// An offscreen render buffer of the etnaviv 2D renderer: an owned LINEAR BO, rows aligned to
/// 64 bytes. Clones share the buffer.
#[derive(Debug, Clone)]
pub struct EtnaBuffer(Arc<Surface>);

impl Texture for EtnaBuffer {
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

/// Pixels copied out of a framebuffer or texture.
#[derive(Debug)]
pub struct EtnaMapping {
    /// The surface the pixels came from; held so the mapping keeps its buffer alive.
    #[allow(dead_code)]
    surface: Arc<Surface>,
    region: Rectangle<i32, BufferCoord>,
    format: DrmFourcc,
    data: Vec<u8>,
}

impl Texture for EtnaMapping {
    fn width(&self) -> u32 {
        self.region.size.w as u32
    }
    fn height(&self) -> u32 {
        self.region.size.h as u32
    }
    fn format(&self) -> Option<Fourcc> {
        Some(self.format)
    }
}

impl TextureMapping for EtnaMapping {
    fn flipped(&self) -> bool {
        false
    }
}

impl Offscreen<EtnaBuffer> for EtnaRenderer {
    /// A LINEAR ARGB8888 or XRGB8888 buffer, rows aligned to 64 bytes. Contents are undefined.
    fn create_buffer(
        &mut self,
        format: Fourcc,
        size: Size<i32, BufferCoord>,
    ) -> Result<EtnaBuffer, EtnaError> {
        let pix = PixFormat::from_fourcc(format).ok_or(EtnaError::UnsupportedFormat(format))?;
        let (w, h) = check_size(size.w, size.h)?;
        Ok(EtnaBuffer(Arc::new(self.new_mem_surface(pix, w, h)?)))
    }
}

impl Bind<EtnaBuffer> for EtnaRenderer {
    fn bind<'a>(&mut self, buffer: &'a mut EtnaBuffer) -> Result<EtnaTarget<'a>, EtnaError> {
        Ok(EtnaTarget {
            surface: buffer.0.clone(),
            _dmabuf: PhantomData,
        })
    }

    fn supported_formats(&self) -> Option<FormatSet> {
        Some(surface::target_formats())
    }
}

/// `region` of the LINEAR `surface` in its own format, after the GPU's last write to it.
fn export(
    surface: &Arc<Surface>,
    region: Rectangle<i32, BufferCoord>,
    format: Fourcc,
) -> Result<EtnaMapping, EtnaError> {
    if format != surface.fourcc() {
        return Err(EtnaError::UnsupportedFormat(format));
    }
    let data = surface.read_region(region)?;
    Ok(EtnaMapping {
        surface: surface.clone(),
        region,
        format,
        data,
    })
}

impl ExportMem for EtnaRenderer {
    type TextureMapping = EtnaMapping;

    /// Copies `region` out on the CPU; `format` must be the framebuffer's own format.
    fn copy_framebuffer(
        &mut self,
        target: &EtnaTarget<'_>,
        region: Rectangle<i32, BufferCoord>,
        format: Fourcc,
    ) -> Result<EtnaMapping, EtnaError> {
        export(&target.surface, region, format)
    }

    /// Copies `region` out on the CPU; LINEAR RGB textures only, in their own format.
    fn copy_texture(
        &mut self,
        texture: &EtnaTexture,
        region: Rectangle<i32, BufferCoord>,
        format: Fourcc,
    ) -> Result<EtnaMapping, EtnaError> {
        if texture.surface.tiling() != Tiling::Linear {
            return Err(EtnaError::Unsupported("reading a tiled texture"));
        }
        if texture.surface.is_yuv() {
            return Err(EtnaError::Unsupported("reading a YUV texture"));
        }
        export(&texture.surface, region, format)
    }

    fn can_read_texture(&mut self, texture: &EtnaTexture) -> Result<bool, EtnaError> {
        Ok(texture.surface.tiling() == Tiling::Linear && !texture.surface.is_yuv())
    }

    fn map_texture<'a>(&mut self, mapping: &'a EtnaMapping) -> Result<&'a [u8], EtnaError> {
        Ok(&mapping.data)
    }
}

impl Blit for EtnaRenderer {
    /// A 1:1 copy, submitted at once; `src` and `dst` are clipped to their framebuffers.
    /// Scaling (`src.size != dst.size`) is not supported, so `filter` is unused.
    fn blit(
        &mut self,
        from: &EtnaTarget<'_>,
        to: &mut EtnaTarget<'_>,
        src: Rectangle<i32, Physical>,
        dst: Rectangle<i32, Physical>,
        _filter: TextureFilter,
    ) -> Result<SyncPoint, EtnaError> {
        if src.size != dst.size {
            return Err(EtnaError::Unsupported("scaled blit"));
        }
        if Arc::ptr_eq(&from.surface, &to.surface) {
            return Err(EtnaError::Unsupported("blit within one framebuffer"));
        }
        if src.size.w <= 0 || src.size.h <= 0 {
            return Ok(SyncPoint::signaled());
        }
        let mut cmd = CmdBuf::default();
        let d = to.surface.desc(&mut cmd);
        let s = from.surface.desc(&mut cmd);
        cmd.blit(&d, &s, Blend::Copy, &[(to_rect(src), to_rect(dst))]);
        if cmd.is_empty() {
            return Ok(SyncPoint::signaled());
        }
        Ok(SyncPoint::from(self.device.submit(&cmd)?))
    }
}

/// Internals re-exported for the device tests in `tests/etna_pixels.rs`. Not a stable API: it can
/// submit arbitrary command streams, so it exists only with the `renderer_test` feature.
#[cfg(feature = "renderer_test")]
#[doc(hidden)]
pub mod test_support {
    pub use super::cmd::{CmdBuf, GL_FLUSH_CACHE, GL_FLUSH_CACHE_PE2D};
    pub use super::device::{Bo, Device, PREP_READ, PREP_WRITE, find_2d_device};

    /// Most words one `Device::submit` takes.
    pub const MAX_SUBMIT_WORDS: usize = super::device::MAX_SUBMIT_WORDS;

    /// The intermediate sizes a filtered draw of a `src_w`×`src_h` source onto `dst_w`×`dst_h`
    /// chains through (empty for one pass), or `None` when it cannot be planned.
    pub fn filter_chain(src_w: f64, src_h: f64, dst_w: i32, dst_h: i32) -> Option<Vec<(i32, i32)>> {
        super::filter_chain(src_w, src_h, dst_w, dst_h)
    }

    /// Number of live entries in the renderer's bind-target cache.
    pub fn target_cache_len(r: &super::EtnaRenderer) -> usize {
        r.target_cache.len()
    }

    /// The pixels of a linear texture, row by row, after waiting for the GPU.
    pub fn read_texture(tex: &super::EtnaTexture) -> Result<Vec<u32>, super::EtnaError> {
        tex.surface.read_linear()
    }

    /// Number of scratch surfaces the renderer's de-tile pool holds.
    pub fn scratch_len(r: &super::EtnaRenderer) -> usize {
        r.scratch.len()
    }

    /// The largest width and height (each over all entries) of the renderer's scratch pool.
    pub fn scratch_max_size(r: &super::EtnaRenderer) -> (u32, u32) {
        r.scratch.max_size()
    }

    /// Number of live entries in the renderer's dmabuf import cache.
    pub fn dmabuf_cache_len(r: &super::EtnaRenderer) -> usize {
        r.dmabuf_cache.len()
    }

    /// A LINEAR ARGB8888 surface for raw [`CmdBuf`] device tests.
    #[derive(Debug, Clone, Copy)]
    pub struct TestSurf(super::cmd::SurfDesc);

    /// `bo` as a `w`×`h` LINEAR ARGB8888 surface, stride `w * 4`, at offset 0.
    pub fn linear_argb(cmd: &mut CmdBuf, bo: &std::sync::Arc<Bo>, w: u32, h: u32) -> TestSurf {
        TestSurf(super::cmd::SurfDesc {
            bo: cmd.add_bo(bo),
            offset: 0,
            stride: w * 4,
            width: w,
            height: h,
            format: super::regs::DE_FORMAT_A8R8G8B8,
            tiling: super::cmd::Tiling::Linear,
            has_alpha: true,
            u: None,
            v: None,
        })
    }

    fn blend(global_alpha: Option<u8>) -> super::cmd::Blend {
        match global_alpha {
            None => super::cmd::Blend::Copy,
            Some(global_alpha) => super::cmd::Blend::Over { global_alpha },
        }
    }

    fn rect((x, y, w, h): (i32, i32, i32, i32)) -> super::cmd::Rect {
        super::cmd::Rect::new(x, y, w, h)
    }

    /// `CmdBuf::filter` with the whole source as clamp bounds; `None` copies, `Some(a)` blends
    /// with global alpha `a`.
    pub fn filter(
        cmd: &mut CmdBuf,
        dst: &TestSurf,
        src: &TestSurf,
        global_alpha: Option<u8>,
        src_rect: (f64, f64, f64, f64),
        dst_rect: (i32, i32, i32, i32),
        windows: &[(i32, i32, i32, i32)],
    ) {
        let bounds = super::cmd::Rect::new(0, 0, src.0.width as i32, src.0.height as i32);
        let windows: Vec<_> = windows.iter().copied().map(rect).collect();
        cmd.filter(
            &dst.0,
            &src.0,
            blend(global_alpha),
            src_rect,
            rect(dst_rect),
            bounds,
            &windows,
        );
    }

    /// The renderer's own device, to submit raw [`CmdBuf`]s that use its textures' BOs.
    pub fn renderer_device(r: &mut super::EtnaRenderer) -> &mut Device {
        &mut r.device
    }

    /// `tex` (any layout) as a source surface of a raw [`CmdBuf`].
    pub fn texture_surf(cmd: &mut CmdBuf, tex: &super::EtnaTexture) -> TestSurf {
        TestSurf(tex.surface.desc(cmd))
    }

    /// A `((x, y, w, h) in the source, (x, y, w, h) in the target)` pair.
    pub type RectPair = ((i32, i32, i32, i32), (i32, i32, i32, i32));

    /// `CmdBuf::blit_transformed` of `(src rect, dst rect)` pairs with transform `t`.
    pub fn blit_transformed(
        cmd: &mut CmdBuf,
        dst: &TestSurf,
        src: &TestSurf,
        global_alpha: Option<u8>,
        t: crate::utils::Transform,
        pairs: &[RectPair],
    ) {
        let pairs: Vec<_> = pairs.iter().map(|&(s, d)| (rect(s), rect(d))).collect();
        cmd.blit_transformed(&dst.0, &src.0, blend(global_alpha), t, &pairs);
    }

    /// `CmdBuf::blit` of one `(src rect, dst rect)` pair.
    pub fn blit(
        cmd: &mut CmdBuf,
        dst: &TestSurf,
        src: &TestSurf,
        global_alpha: Option<u8>,
        src_rect: (i32, i32, i32, i32),
        dst_rect: (i32, i32, i32, i32),
    ) {
        cmd.blit(
            &dst.0,
            &src.0,
            blend(global_alpha),
            &[(rect(src_rect), rect(dst_rect))],
        );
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
    fn scratch_source_format_is_32_bit_argb_or_xrgb() {
        assert_eq!(
            scratch_source_format(true),
            (super::regs::DE_FORMAT_A8R8G8B8, true)
        );
        assert_eq!(
            scratch_source_format(false),
            (super::regs::DE_FORMAT_X8R8G8B8, false)
        );
    }

    #[test]
    fn texture_is_send_sync_static() {
        fn check<T: Clone + Send + Sync + 'static>() {}
        check::<EtnaTexture>();
    }

    #[test]
    fn only_own_ring_fence_skips_wait() {
        use crate::backend::renderer::sync::{Fence, Interrupted};

        #[derive(Debug)]
        struct RecordingFence(Arc<AtomicBool>);

        impl Fence for RecordingFence {
            fn is_signaled(&self) -> bool {
                false
            }
            fn wait(&self) -> Result<(), Interrupted> {
                self.0.store(true, Ordering::Relaxed);
                Ok(())
            }
            fn is_exportable(&self) -> bool {
                false
            }
            fn export(&self) -> Option<OwnedFd> {
                None
            }
        }

        // Unsignalled pipe read end: calling `sync.wait()` on it would block forever.
        let (read_fd, _write_fd) = rustix::pipe::pipe().unwrap();
        let own = SyncPoint::from(SyncFileFence::new(read_fd, 7));
        assert!(is_own_fence(&own, 7));
        assert!(!is_own_fence(&own, 8));
        assert!(!is_own_fence(&SyncPoint::signaled(), 7));
        assert!(!own.is_reached());
        assert!(wait_for_ring(&own, 7).is_ok());

        let waited = Arc::new(AtomicBool::new(false));
        let foreign = SyncPoint::from(RecordingFence(waited.clone()));
        assert!(!is_own_fence(&foreign, 7));
        assert!(wait_for_ring(&foreign, 7).is_ok());
        assert!(waited.load(Ordering::Relaxed));
    }
}
